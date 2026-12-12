"""Synthetic checks for split integrity and patient-level metrics."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ascites_ct.cli import main
from ascites_ct.io import create_split, labels_for, splits_from
from ascites_ct.metrics import evaluate, read_predictions


class CoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_fixed_partitions(self):
        file = self.root / "groups.json"
        plan = dict(TRAIN=["A"], VALID=["B"], TEST0=["C"], TEST1=["D"])
        file.write_text(json.dumps(plan))
        run = self.root / "check"
        args = ["check-splits", "--splits", str(file), "--out", str(run)]
        main(args)
        self.assertEqual(json.loads((run / "counts.json").read_text()), dict.fromkeys(plan, 1))
        with self.assertRaises(FileExistsError):
            main(args)
        plan["TEST1"] = ["a"]
        file.write_text(json.dumps(plan))
        with self.assertRaises(ValueError):
            splits_from(file)
        file.write_text('{"TRAIN":["A"],"VALID":["B"],"TEST0":["C"],"TEST0":["D"]}')
        with self.assertRaises(ValueError):
            splits_from(file)

    def test_subsets_preserve_patient_roles(self):
        parent = self.root / "parent.json"
        parent.write_text(json.dumps(dict(TRAIN=["a", "b"], VALID=["c"], TEST0=["d"])))
        sub = self.root / "subset.json"
        args = ["check-splits", "--parent", str(parent), "--splits", str(sub)]
        sub.write_text(json.dumps(dict(TRAIN=["b"], VALID=["c"], TEST0=["d"])))
        main([*args, "--out", str(self.root / "correct")])
        sub.write_text(json.dumps(dict(TRAIN=["c"], VALID=["b"], TEST0=["d"])))
        with self.assertRaises(ValueError):
            main([*args, "--out", str(self.root / "wrong")])

    def test_new_partitions(self):
        for task, classes in [("m1", 2), ("m2", 4)]:
            labels = {f"demo{i}": i % classes for i in range(240)}
            plan = create_split(labels, task)
            self.assertEqual(plan, create_split(labels, task))
            self.assertCountEqual(sum(plan.values(), []), list(labels))
            for ids in plan.values():
                self.assertEqual({labels[i] for i in ids}, set(range(classes)))
            if task == "m2":
                for key in ("VALID", "TEST0"):
                    self.assertEqual(sum(labels[i] == 3 for i in plan[key]), 1)

    def test_invalid_labels(self):
        for ids, labels in [(["A", "A"], [0, 1]), (["A", "B"], [0, 0.5]),
                            (["../A", "B"], [0, 1]), (["A", "B"], [0, 2])]:
            with self.assertRaises(ValueError):
                labels_for(pd.DataFrame({"ptid": ids, "label": labels}), "m1")

    def test_selector_and_prediction_rule(self):
        file = self.root / "pred.csv"
        run = self.root / "scores"
        args = ["score", "--task", "m1", "--predictions", str(file), "--out", str(run)]
        for split in ("TEST0", "TEST1", "TRAIN"):
            file.write_text(f"ptid,cohort,label,p1\nA,{split},0,0.01\nB,{split},1,0.12\n")
            with self.assertRaises(ValueError):
                main(args + ["--cohort", split, "--threshold", "youden"])
        with self.assertRaises(ValueError):
            main(args + ["--cohort", "VALID", "--threshold", "youden"])
        main(args + ["--cohort", "TRAIN", "--threshold", "reported"])
        metrics = json.loads((run / "metrics.json").read_text())
        self.assertEqual(metrics["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertEqual(metrics["selective"]["n_retained"], 1)
        self.assertIsNone(metrics["selective"]["auc"])

    def test_model_specific_thresholds(self):
        file = self.root / "pred.csv"
        args = ["score", "--task", "m1", "--predictions", str(file)]
        rule = self.root / "validation"
        table = pd.DataFrame(dict(model_id=["a" * 64] * 2, task=["m1"] * 2, cohort=["VALID"] * 2,
                                  ptid=["a", "b"], label=[0, 1], p1=[0.05, 0.42]))
        table.to_csv(file, index=False)
        main([*args, "--cohort", "VALID", "--threshold", "youden", "--out", str(rule)])
        table["ptid"] = ["x", "y"]
        table["cohort"] = "TEST0"
        table.to_csv(file, index=False)
        test = [*args, "--cohort", "TEST0", "--threshold"]
        for value in ("reported", "0.01"):
            with self.assertRaises(ValueError):
                main([*test, value, "--out", str(self.root / "wrong")])
        main([*test, str(rule / "metrics.json"), "--out", str(self.root / "pass")])
        table["model_id"] = "b" * 64
        table.to_csv(file, index=False)
        with self.assertRaises(ValueError):
            main([*test, str(rule / "metrics.json"), "--out", str(self.root / "other")])

    def test_single_cohort_exports(self):
        file = self.root / "valid.xlsx"
        pd.DataFrame(dict(Valid_ptids=["a", "b"], Valid_true=[0, 1],
                          Valid_probs=[0.11, 0.31])).to_excel(file, index=False)
        run = self.root / "rule"
        main(["score", "--predictions", str(file), "--task", "m1", "--cohort", "VALID",
              "--threshold", "youden", "--out", str(run)])
        self.assertAlmostEqual(json.loads((run / "metrics.json").read_text())["threshold"], 0.31)
        external = self.root / "external.csv"
        external.write_text("ptid,cohort,label,p1\nx,TEST1,0,0.39\ny,TEST1,1,0.81\n")
        args = ["score", "--task", "m1", "--predictions", str(external), "--cohort", "TEST1"]
        main(args + ["--threshold", str(run / "metrics.json"), "--out", str(self.root / "out")])
        metrics = self.root / "out" / "metrics.json"
        self.assertEqual(json.loads(metrics.read_text())["accuracy"], 0.5)
        with self.assertRaises(ValueError):
            main(args + ["--threshold", str(metrics), "--out", str(self.root / "wrong")])
        file = self.root / "test.csv"
        file.write_text("Test1_ptids,Test1_true,Test1_probs_0,Test1_probs_1,"
                        "Test1_probs_2,Test1_probs_3\na,2,0.1,0.1,0.7,0.1\n")
        y, p = read_predictions(file, "m2", "TEST1")
        self.assertEqual(evaluate(y, p)["top_k"]["1"], 1.0)

    def test_binary_entropy_and_threshold(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([[1, 0], [.98, .02], [.49, .51], [0, 1]])
        result = evaluate(y, p, 0.02)
        self.assertEqual(result["accuracy"], .75)
        self.assertEqual(result["selective"]["n_retained"], 3)
        self.assertEqual(result["selective"]["accuracy"], 1)
        self.assertAlmostEqual(result["brier"], (.98**2 + .51**2) / 4)

    def test_weighted_ovr(self):
        y = np.array([0, 1, 2, 3, 0, 0])
        p = np.array([[.1, .6, .2, .1], [.2, .3, .4, .1], [.1, .2, .6, .1],
                      [.1, .2, .3, .4], [.7, .1, .1, .1], [.55, .15, .2, .1]])
        result = evaluate(y, p)
        self.assertAlmostEqual(result["weighted_ovr_auc"],
                               roc_auc_score(y, p, average="weighted", multi_class="ovr"))
        self.assertAlmostEqual(result["weighted_specificity"], (3 + .8 + .8 + 1) / 6)
        self.assertAlmostEqual(result["weighted_sensitivity"], 4 / 6)
        self.assertAlmostEqual(result["weighted_precision"], (3 + 0 + .5 + 1) / 6)
        self.assertAlmostEqual(result["weighted_f1"], (3 * .8 + 2 / 3 + 1) / 6)
        self.assertEqual(result["top_k"], {"1": 4/6, "2": 5/6, "3": 1.0})
        self.assertIsNone(evaluate(y[:3], p[:3])["class_auc"][3])
        with self.assertRaises(ValueError):
            evaluate(y, p, 0.5)

    def test_invalid_probabilities(self):
        for row in ([.5, .6], [-.1, 1.1], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                evaluate(np.array([1]), np.array([row]), 0.5)
