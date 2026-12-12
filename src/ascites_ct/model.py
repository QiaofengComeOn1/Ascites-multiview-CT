"""Shared slice encoder and attention pooling over anatomical views."""

from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision import models

from .io import CHECKPOINT_FORMAT, PROFILES, TRAINING

BACKBONES = ("densenet161", "densenet201", "resnet101", "resnet152",
             "inceptionv3", "vit", "swin_t")


class SliceEncoder(nn.Module):
    def __init__(self, name, pretrained):
        super().__init__()
        self.name = name
        if name not in BACKBONES:
            raise ValueError("Unknown backbone.")
        if name == "vit":
            import timm
            self.vit = timm.create_model("vit_base_patch16_384", pretrained=pretrained,
                                         num_classes=0)
            self.fc = nn.Linear(self.vit.num_features, 512)
        elif name == "swin_t":
            weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
            self.swin = models.swin_t(weights=weights)
            self.swin.head = nn.Linear(self.swin.head.in_features, 512)
        elif name == "inceptionv3":
            weights = models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.inception_v3(weights=weights, aux_logits=True, init_weights=False)
            net.aux_logits = False
            net.AuxLogits = None
            net.transform_input = False
            net.dropout = nn.Identity()
            net.fc = nn.Linear(net.fc.in_features, 512)
            self.inception = net
        else:
            constructor = getattr(models, name)
            weights = models.get_model_weights(constructor).IMAGENET1K_V1 if pretrained else None
            network = constructor(weights=weights)
            self.features = nn.Sequential(*list(network.children())[:-1])
            if name.startswith("resnet"):
                self.fc = nn.Linear(network.fc.in_features, 512)
            else:
                self.classifier = nn.Linear(network.classifier.in_features * 12 * 12, 512)

    def forward(self, x):
        if self.name == "vit":
            return self.fc(self.vit(x))
        if self.name == "swin_t":
            return self.swin(x)
        if self.name == "inceptionv3":
            return self.inception(x)
        x = self.features(x).flatten(1)
        return self.fc(x) if self.name.startswith("resnet") else self.classifier(x)

    def cam_layer(self):
        if self.name.startswith("resnet"):
            return self.features[-2]
        if self.name.startswith("densenet"):
            return self.features[0].norm5
        raise ValueError("Grad-CAM supports the ResNet and DenseNet encoders.")


class ViewAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_weights = nn.Linear(512, 1)

    def forward(self, features):
        weights = self.attention_weights(features).softmax(dim=1)
        return (features * weights).sum(dim=1)


@contextmanager
def preserve_running_stats(module):
    """Keep each batch normalisation update once during gradient recomputation."""
    buffers = [(b, b.detach().clone()) for m in module.modules()
               if isinstance(m, nn.BatchNorm2d) for b in m.buffers(recurse=False)]
    try:
        yield
    finally:
        with torch.no_grad():
            for buffer, state in buffers:
                buffer.copy_(state)


class MultiViewClassifier(nn.Module):
    def __init__(self, task, views, backbone=None, pretrained=False):
        super().__init__()
        profile = PROFILES[task]
        self.views = tuple(views)
        self.k = profile["slices"]
        self.backbone = backbone or profile["backbone"]
        self.feature_extractor = SliceEncoder(self.backbone, pretrained)
        self.attention_fusion = ViewAttention() if len(views) > 1 else nn.Identity()
        self.classifier = nn.Linear(512, len(profile["classes"]))
        self.dropout = nn.Dropout(TRAINING["dropout"])

    def _encode(self, x):
        # Recompute encoder activations on the backward pass to bound GPU memory.
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.feature_extractor, x, use_reentrant=False,
                              context_fn=lambda: (nullcontext(),
                                                  preserve_running_stats(self.feature_extractor)))
        return self.feature_extractor(x)

    def forward(self, images):
        if images.ndim != 5 or images.shape[1] != self.k * len(self.views):
            raise ValueError("Unexpected number of slices in this image bag.")
        pooled = []
        for bag in images.split(self.k, dim=1):
            embeddings = [self._encode(x) for x in bag.unbind(dim=1)]
            pooled.append(torch.stack(embeddings, dim=1).mean(dim=1))
        fused = pooled[0] if len(pooled) == 1 else self.attention_fusion(torch.stack(pooled, 1))
        return self.classifier(self.dropout(fused))


def load_model(path, task, views, backbone, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Expected a versioned {CHECKPOINT_FORMAT} checkpoint.")
    expected = (task, list(views), backbone, PROFILES[task]["slices"], PROFILES[task]["classes"])
    actual = tuple(data.get(k) for k in ("task", "views", "backbone", "slices", "classes"))
    if actual != expected:
        raise ValueError("Checkpoint and requested model configuration differ.")
    model = MultiViewClassifier(task, views, backbone)
    model.load_state_dict(data["state_dict"], strict=True)
    return model.to(device).eval()
