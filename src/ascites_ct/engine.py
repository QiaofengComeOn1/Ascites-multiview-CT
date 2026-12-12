"""Training and inference on separate patient partitions."""

import hashlib
import platform
import random
from dataclasses import asdict, dataclass
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .images import Bags
from .io import (CHECKPOINT_FORMAT, PROFILES, TRAINING, input_hashes, new_run,
                 read_table, splits_from, subset_labels, write_json)
from .metrics import check_probabilities, discrimination
from .model import MultiViewClassifier, load_model


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def select(args, splits, partition):
    if partition not in splits:
        raise ValueError(f"Missing partition {partition}.")
    ids = splits[partition]
    labels = subset_labels(read_table(args.labels), args.task, ids)
    return Bags(args.images, labels, args.task, args.views, args.seed,
                training=args.command == "train" and partition == "TRAIN")


def settings(args):
    packages = ["torchvision", "monai", "nibabel", "numpy", "pandas", "scikit-learn"]
    if args.backbone == "vit":
        packages.append("timm")
    return dict(format=CHECKPOINT_FORMAT, task=args.task, classes=PROFILES[args.task]["classes"],
                backbone=args.backbone, views=list(args.views),
                slices=PROFILES[args.task]["slices"], seed=args.seed, device=args.device,
                python=platform.python_version(), libraries={p: version(p) for p in packages},
                gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                cuda=torch.version.cuda if args.device == "cuda" else None,
                torch=str(torch.__version__), batch_size=args.batch_size,
                input_sha256=input_hashes(args))


@torch.inference_mode()
def infer(model, loader, device):
    model.eval()
    records = []
    for ids, x, labels, indices in loader:
        p = model(x.to(device)).softmax(1).cpu().numpy()
        check_probabilities(p)
        for pid, label, row, slices in zip(ids, labels.tolist(), p, indices.tolist()):
            record = dict(ptid=pid, label=label, slice_indices=" ".join(map(str, slices)))
            record.update({f"p{i}": float(value) for i, value in enumerate(row)})
            if len(row) > 2:
                record["argmax"] = int(row.argmax())
            records.append(record)
    return pd.DataFrame(records)


def predict(args):
    seed_all(args.seed)
    data = select(args, splits_from(args.splits), args.cohort)
    config = settings(args)
    model = load_model(args.weights, args.task, args.views, args.backbone, args.device)
    run = new_run(args.out)
    frame = infer(model, DataLoader(data, batch_size=args.batch_size), args.device)
    frame.insert(0, "cohort", args.cohort)
    frame.insert(0, "task", args.task)
    signature = f"{CHECKPOINT_FORMAT}/{config['input_sha256']['weights']}/{args.seed}"
    config["model_id"] = hashlib.sha256(signature.encode()).hexdigest()
    frame["model_id"] = config["model_id"]
    frame.to_csv(run / "predictions.csv", index=False)
    write_json(run / "run.json", {**config, "cohort": args.cohort, "n": len(frame)})


@dataclass
class Selection:
    patience: int
    best: float = -1.0
    epoch: int = 0

    def update(self, epoch, score):
        if score is None or not np.isfinite(score):
            raise ValueError("Validation AUC cannot be estimated.")
        if score > self.best:
            self.best, self.epoch = score, epoch
            return True
        return False

    def stop(self, epoch):
        return self.patience > 0 and self.epoch > 0 and epoch - self.epoch >= self.patience


def train(args):
    seed_all(args.seed)
    parts = splits_from(args.splits)
    train_data = select(args, parts, "TRAIN")
    valid_data = select(args, parts, "VALID")
    required = set(range(len(PROFILES[args.task]["classes"])))
    if any(set(ds.labels.values()) != required for ds in (train_data, valid_data)):
        raise ValueError("Training and validation must each contain all classes.")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size)
    model = MultiViewClassifier(args.task, args.views, args.backbone,
                                pretrained=not args.random_init).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=TRAINING["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **TRAINING["scheduler"])
    criterion = nn.CrossEntropyLoss()
    selection = Selection(args.patience)
    run = new_run(args.out)
    config = {**TRAINING, **settings(args), "learning_rate": args.lr, "epochs": args.epochs,
              "patience": args.patience, "pretrained": not args.random_init,
              "schedule": "ReduceLROnPlateau", "criterion": "CrossEntropyLoss",
              "monitor": "validation_auc" if args.task == "m1" else "validation_weighted_ovr_auc",
              "n_train": len(train_data), "n_valid": len(valid_data)}
    write_json(run / "run.json", config)
    columns = [f"p{i}" for i in range(len(required))]
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for _, x, y, _ in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(args.device)), y.to(args.device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        frame = infer(model, valid_loader, args.device)
        score = discrimination(frame.label.to_numpy(), frame[columns].to_numpy())
        if selection.update(epoch, score):
            pending = run / "checkpoint.tmp"
            torch.save({**config, "epoch": epoch, "validation_auc": score,
                        "state_dict": model.state_dict()}, pending)
            pending.replace(run / "best.pth")
        history.append(dict(epoch=epoch, training_loss=total / len(train_data),
                            validation_auc=score, learning_rate=opt.param_groups[0]["lr"]))
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        scheduler.step(score)
        if selection.stop(epoch):
            break
    write_json(run / "selection.json", asdict(selection))
