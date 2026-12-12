"""Offline integration tests on synthetic volumes and a small substitute encoder."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ascites_ct.cli import main
from ascites_ct.io import VIEWS, image_path

IMAGING = all(find_spec(name) for name in ("torch", "torchvision", "nibabel", "monai", "PIL"))
if IMAGING:
    import nibabel as nib
    import torch
    from torch import nn

    from ascites_ct.engine import Selection
    from ascites_ct.gradcam import activation_maps
    from ascites_ct.images import Bags, isotropic, preprocess
    from ascites_ct.model import MultiViewClassifier, ViewAttention, load_model

    class TinyEncoder(nn.Module):
        def __init__(self, name, pretrained):
            super().__init__()
            if pretrained:
                raise RuntimeError("Tests run offline.")
            self.conv = nn.Conv2d(3, 2, 1, stride=16)
            self.fc = nn.Linear(2, 512)

        def forward(self, x):
            return self.fc(self.conv(x).mean(dim=(2, 3)))

        def cam_layer(self):
            return self.conv


@unittest.skipUnless(IMAGING, "Install the imaging extra for image tests")
class ImageTests(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(2)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        torch.manual_seed(21)

    def volumes(self, ids, depth=18):
        rng = np.random.default_rng(7)
        for view in VIEWS:
            for pid in ids:
                path = image_path(self.root, view, pid)
                path.parent.mkdir(exist_ok=True)
                volume = rng.standard_normal((23, 19, depth)).astype(np.float32)
                nib.save(nib.Nifti1Image(volume, np.eye(4)), path)

    def test_eval_bags(self):
        self.volumes(["demo"])
        data = Bags(self.root, {"demo": 2}, "m2", VIEWS, 31)
        _, x, _, indices = data[0]
        self.assertEqual(x.shape, (48, 3, 384, 384))
        self.assertTrue(torch.equal(indices, data[0][3]))
        self.assertTrue(torch.equal(x[:, 0], x[:, 1]))
        torch.testing.assert_close(x.mean((2, 3)), torch.zeros((48, 3)), atol=1e-5, rtol=0)
        torch.testing.assert_close(x.std((2, 3), correction=0), torch.ones((48, 3)))
        only = Bags(self.root, {"demo": 0}, "m1", ("sagittal",), 31)[0]
        full = Bags(self.root, {"demo": 0}, "m1", VIEWS, 31)[0]
        self.assertTrue(torch.equal(full[3][-6:], only[3]))
        self.assertTrue(torch.equal(full[1][-6:], only[1]))
        for block in indices.reshape(3, 16):
            self.assertEqual(len(set(block.tolist())), 16)
        self.volumes(["short"], depth=15)
        with self.assertRaises(ValueError):
            Bags(self.root, {"short": 0}, "m2", VIEWS, 31)[0]

    def test_spacing(self):
        array = np.ones((6, 5, 4), dtype=np.float32)
        volume = nib.Nifti1Image(array, np.diag([2., 1., 3., 1.]))
        self.assertEqual(isotropic(volume).shape, (11, 5, 10))
        volume.header.set_xyzt_units("meter")
        with self.assertRaises(ValueError):
            isotropic(volume)

    def test_augmentation_is_training_only(self):
        from random import Random
        from ascites_ct.io import TRAINING

        data = torch.randn(3, 15, 13)
        expected = preprocess(data)
        with patch("ascites_ct.images.augment", side_effect=AssertionError):
            torch.testing.assert_close(expected, preprocess(data))
        for name in TRAINING["augmentation"]:
            settings = {k: dict(v, probability=float(k == name))
                        for k, v in TRAINING["augmentation"].items()}
            with patch.dict(TRAINING, augmentation=settings):
                torch.manual_seed(127)
                x = preprocess(data, training=True, rng=Random(21))
                self.assertTrue(torch.equal(x[:, 0], x[:, 1]))
                self.assertFalse(torch.equal(expected, x), name)
                torch.manual_seed(127)
                self.assertTrue(torch.equal(x, preprocess(data, training=True, rng=Random(21))))

    def test_attention_scale(self):
        fusion = ViewAttention().eval()
        x = torch.ones(2, 3, 512)
        torch.testing.assert_close(fusion(x), x[:, 0])
        x = torch.randn(2, 3, 512)
        weights = fusion.attention_weights(x).softmax(1)
        torch.testing.assert_close(fusion(x), (weights * x).sum(1))

    def test_schedule(self):
        from ascites_ct.io import TRAINING

        self.assertEqual(TRAINING["epochs"], 100)
        opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=TRAINING["learning_rate"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **TRAINING["scheduler"])
        for _ in range(5):
            scheduler.step(0.71)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.00005)

    def test_selection(self):
        selector = Selection(10)
        self.assertTrue(selector.update(1, 0.65))
        self.assertTrue(selector.update(2, 0.7))
        self.assertFalse(selector.update(3, 0.7))
        self.assertFalse(selector.stop(11))
        self.assertTrue(selector.stop(12))
        with self.assertRaises(ValueError):
            selector.update(5, None)

    @patch("ascites_ct.model.SliceEncoder", TinyEncoder)
    def test_class_specific_cam(self):
        model = MultiViewClassifier("m2", VIEWS).eval().requires_grad_(False)
        # Check opposite gradients on the native grid, before any spatial smoothing.
        model.feature_extractor.conv.stride = (1, 1)
        model.classifier.weight[1].copy_(-model.classifier.weight[0])
        x = torch.randn(48, 3, 64, 64)
        _, _, left = activation_maps(model, x, 2, 0)
        _, _, right = activation_maps(model, x, 2, 1)
        self.assertEqual(len(left), 3)
        self.assertTrue(any(np.any(a != b) for a, b in zip(left, right)))
        for a, b in zip(left, right):
            self.assertEqual(float((a * b).max()), 0.0)

    @patch("ascites_ct.model.SliceEncoder", TinyEncoder)
    def test_training_without_test_data(self):
        d = self.root
        self.volumes("abcd")
        (d / "splits.json").write_text(json.dumps(dict(
            TRAIN=["a", "b"], VALID=["c", "d"], TEST0=["unused"], TEST1=["heldout"])))
        (d / "labels.csv").write_text("ptid,label\na,0\nb,1\nc,0\nd,1\n")
        opts = ["--task", "m1", "--images", str(d), "--labels", str(d / "labels.csv"),
                "--splits", str(d / "splits.json")]
        main(["train", *opts, "--random-init", "--epochs", "1",
              "--out", str(d / "training")])
        checkpoint = d / "training" / "best.pth"
        self.assertTrue(checkpoint.is_file())
        predict = [*opts, "--weights", str(checkpoint), "--cohort", "VALID"]
        main(["predict", *predict, "--out", str(d / "valid")])
        main(["score", "--task", "m1", "--cohort", "VALID", "--threshold", "youden",
              "--predictions", str(d / "valid" / "predictions.csv"), "--out", str(d / "score")])
        metrics = json.loads((d / "score" / "metrics.json").read_text())
        self.assertEqual(metrics["n"], 2)
        main(["cam", *predict, "--target", "1", "--row", "0", "--out", str(d / "cam")])
        self.assertEqual(len(list((d / "cam").glob("*.png"))), 9)
        record = json.loads((d / "training" / "run.json").read_text())
        self.assertEqual(record["batch_size"], 8)
        self.assertEqual(record["patience"], 10)
        self.assertAlmostEqual(record["learning_rate"], 0.0001)
        self.assertEqual(record["schedule"], "ReduceLROnPlateau")
        raw = d / "unversioned.pth"
        torch.save(torch.load(checkpoint, weights_only=True)["state_dict"], raw)
        with self.assertRaises(ValueError):
            load_model(raw, "m1", VIEWS, "densenet161", "cpu")
        with self.assertRaises(ValueError):
            main(["predict", *predict, "--views", "axial", "--out", str(d / "mismatch")])
