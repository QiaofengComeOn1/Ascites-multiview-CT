"""NIfTI resampling, patient-level slice selection and online augmentation."""

import random

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .io import PROFILES, TRAINING, image_path, require_images


def isotropic(volume):
    """Return a 3D volume on a 1 mm grid in the given anatomical view."""
    if len(volume.shape) != 3:
        raise ValueError("Each view must be a 3D NIfTI volume.")
    units = volume.header.get_xyzt_units()[0]
    if units not in ("mm", "unknown"):
        raise ValueError("Convert spatial coordinates to millimetres.")
    affine = volume.affine
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError("Invalid image affine.")
    array = volume.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite CT intensities.")
    x = torch.from_numpy(array)
    if np.allclose(nib.affines.voxel_sizes(affine), 1, rtol=0, atol=1e-5):
        return x

    from monai.data import MetaTensor
    from monai.transforms import Spacing

    transform = Spacing(pixdim=(1.0, 1.0, 1.0), diagonal=False, mode="bilinear",
                        padding_mode="border", align_corners=False, dtype=np.float32)
    resampled = transform(MetaTensor(x[None], affine=affine))
    if not np.allclose(resampled.pixdim.cpu().numpy(), 1, rtol=0, atol=1e-5):
        raise ValueError("Unable to obtain the requested 1 mm spacing.")
    return resampled.as_tensor()[0]


def augment(x, rng):
    """Apply the same spatial transform to all selected slices of one view."""
    params = TRAINING["augmentation"]

    def enabled(name):
        return rng.random() < params[name]["probability"]

    if enabled("flip"):
        x = x.flip(-1)
    if enabled("crop"):
        fraction = rng.uniform(params["crop"]["min_side_fraction"], 1.0)
        h, w = x.shape[-2:]
        height, width = round(h * fraction), round(w * fraction)
        x = TF.resized_crop(x, rng.randint(0, h - height), rng.randint(0, w - width),
                            height, width, [h, w], interpolation=InterpolationMode.BILINEAR,
                            antialias=True)
    degrees = params["rotation"]["degrees"]
    angle = rng.uniform(-degrees, degrees) if enabled("rotation") else 0.0
    scale = rng.uniform(*params["scale"]["range"]) if enabled("scale") else 1.0
    if angle != 0.0 or scale != 1.0:
        x = TF.affine(x, angle, [0, 0], scale, [0.0, 0.0],
                      interpolation=InterpolationMode.BILINEAR)
    if enabled("intensity"):
        shift = params["intensity"]["max_shift"]
        x = x * rng.uniform(*params["intensity"]["gain"]) + rng.uniform(-shift, shift)
    if enabled("noise"):
        x = x + torch.randn_like(x) * params["noise"]["std"]
    return x


def preprocess(slices, training=False, rng=random):
    x = F.interpolate(slices[:, None], size=(384, 384), mode="bilinear",
                      align_corners=False)[:, 0]
    std, mean = torch.std_mean(x, dim=(-2, -1), correction=0, keepdim=True)
    x = (x - mean) / std.clamp_min(1e-8)
    if training:
        x = augment(x, rng)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite processed slice.")
    return x[:, None].repeat(1, 3, 1, 1)


class Bags(Dataset):
    def __init__(self, root, labels, task, views, seed, training=False):
        self.root = root
        self.labels = labels
        self.ids = list(labels)
        self.views = views
        self.k = PROFILES[task]["slices"]
        self.seed = seed
        self.training = training
        require_images(root, views, self.ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        pid = self.ids[index]
        images, indices = [], []
        for view in self.views:
            # The same patient and view use the same evaluation slices across ablations.
            rng = random if self.training else random.Random(f"{self.seed}/{pid}/{view}")
            data = isotropic(nib.load(image_path(self.root, view, pid)))
            if data.shape[2] < self.k:
                raise ValueError(f"Expected at least {self.k} slices after resampling {view}.")
            selected = rng.sample(range(data.shape[2]), self.k)
            indices.extend(selected)
            images.append(preprocess(data[:, :, selected].movedim(-1, 0), self.training, rng))
            del data
        return pid, torch.cat(images), self.labels[pid], torch.tensor(indices)
