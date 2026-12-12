"""Class-specific Grad-CAM for a sampled slice in each input view."""

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate

from .engine import seed_all, select, settings
from .io import new_run, splits_from, write_json
from .model import load_model


def activation_maps(model, bag, slot, target=None):
    """Differentiate one patient logit through pooling and view attention."""
    if not 0 <= slot < model.k:
        raise ValueError("Slice slot out of range.")
    model.eval()
    activations = []
    calls = 0

    def capture(module, inputs, output):
        nonlocal calls
        # The encoder runs once per slice. Retain only the requested positions.
        if calls % model.k == slot:
            activations.append(output.requires_grad_(True))
        calls += 1

    hook = model.feature_extractor.cam_layer().register_forward_hook(capture)
    try:
        logits = model(bag[None])[0]
    finally:
        hook.remove()
    if target is None:
        target = int(logits.argmax())
    if not 0 <= target < len(logits):
        raise ValueError("Target class out of range.")
    if calls != len(bag) or len(activations) != len(model.views):
        raise RuntimeError("Unexpected feature extraction order.")
    gradients = torch.autograd.grad(logits[target], activations)
    maps = []
    for features, grad in zip(activations, gradients):
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * features.detach()).sum(1, keepdim=True).relu()
        cam = interpolate(cam, size=bag.shape[-2:], mode="bilinear", align_corners=False)
        if not torch.isfinite(cam).all():
            raise ValueError("Nonfinite activation map.")
        maps.append((cam / cam.max().clamp_min(1e-12))[0, 0].cpu().numpy())
    return target, logits.detach().softmax(0).cpu().tolist(), maps


def explain(args):
    seed_all(args.seed)
    data = select(args, splits_from(args.splits), args.cohort)
    if not 0 <= args.row < len(data):
        raise ValueError("Row outside the requested partition.")
    _, bag, _, indices = data[args.row]
    model = load_model(args.weights, args.task, args.views, args.backbone, args.device)
    model.requires_grad_(False)
    slot = model.k // 2 if args.slot is None else args.slot
    target, probs, maps = activation_maps(model, bag.to(args.device), slot, args.target)
    run = new_run(args.out)
    positions = {}
    for i, (view, cam) in enumerate(zip(model.views, maps)):
        index = i * model.k + slot
        positions[view] = int(indices[index])
        grey = ((bag[index, 0].numpy() + 3) / 6).clip(0, 1)
        Image.fromarray(np.rint(grey * 255).astype("uint8")).save(run / f"{view}_ct.png")
        alpha = 0.65 * cam[:, :, None]
        overlay = grey[:, :, None] * (1 - alpha) + alpha * np.array([1, 0.12, 0])
        Image.fromarray(np.rint(overlay * 255).astype("uint8")).save(run / f"{view}.png")
        Image.fromarray(np.rint(cam * 255).astype("uint8")).save(run / f"{view}_map.png")
    write_json(run / "run.json", {**settings(args), "cohort": args.cohort,
               "row": args.row, "target": target, "probabilities": probs,
               "slot": slot, "displayed_indices": positions, "bag_indices": indices.tolist()})
