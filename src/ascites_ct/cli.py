"""Command-line interface. Import imaging dependencies only when needed."""

import argparse
import json
import math
from pathlib import Path

from .io import (PARTITIONS, PROFILES, TRAINING, VIEWS, create_split, input_hashes, labels_for,
                 new_run, read_table, splits_from, write_json)


def parser():
    root = argparse.ArgumentParser(prog="ascites-ct")
    commands = root.add_subparsers(dest="command", required=True)
    actions = {
        "check-splits": "Check the frozen patient assignments and report counts",
        "split": "Create a new development and internal testing allocation",
        "train": "Fit a reference model and select a checkpoint on validation",
        "predict": "Export probabilities for one partition",
        "score": "Calculate patient-level metrics from probabilities",
        "cam": "Map a patient-level class logit to sampled slices",
    }
    for name, description in actions.items():
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("--out", type=Path, required=True, help="New output directory")
        if name != "check-splits":
            cmd.add_argument("--task", choices=PROFILES, required=True)
        if name not in ("score", "split"):
            cmd.add_argument("--splits", type=Path, required=True)
        if name == "check-splits":
            cmd.add_argument("--parent", type=Path, help="Full allocation for checking subsets")
        if name in ("split", "train", "predict", "cam"):
            cmd.add_argument("--labels", type=Path, required=True)
        if name in ("predict", "cam", "score"):
            cmd.add_argument("--cohort", choices=PARTITIONS, required=True)
        if name in ("train", "predict", "cam"):
            cmd.add_argument("--images", type=Path, required=True)
            cmd.add_argument("--backbone", help="Default from the task profile")
            cmd.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
            cmd.add_argument("--seed", type=int, default=TRAINING["seed"])
            cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
            if name != "cam":
                cmd.add_argument("--batch-size", type=int, default=TRAINING["batch_size"] if name == "train" else 1)
            else:
                cmd.set_defaults(batch_size=1)
            if name != "train":
                cmd.add_argument("--weights", type=Path, required=True)
        if name == "train":
            cmd.add_argument("--epochs", type=int, default=TRAINING["epochs"])
            cmd.add_argument("--lr", type=float, default=TRAINING["learning_rate"])
            cmd.add_argument("--patience", type=int, default=TRAINING["patience"])
            cmd.add_argument("--random-init", action="store_true",
                             help="Use random initialization instead of ImageNet weights")
        if name == "score":
            cmd.add_argument("--predictions", type=Path, required=True)
            cmd.add_argument("--threshold", help="M1: number, reported, youden (VALID) or validation metrics.json")
        if name == "cam":
            cmd.add_argument("--row", type=int, required=True, help="Zero-based partition index")
            cmd.add_argument("--slot", type=int, help="Zero-based sampling slot within each view")
            cmd.add_argument("--target", type=int, help="Class index, defaults to argmax")
    return root


def score(args):
    from .metrics import evaluate, read_predictions, youden

    y, p, model_id = read_predictions(args.predictions, args.task, args.cohort,
                                       include_model=True)
    threshold = None
    rule = "argmax"
    if args.task == "m1":
        rule = args.threshold
        if args.threshold == "youden":
            if args.cohort != "VALID":
                raise ValueError("Threshold selection is restricted to VALID.")
            threshold = youden(y, p)
        elif args.threshold == "reported":
            if model_id:
                raise ValueError("Use the matching validation result for newly fitted models.")
            threshold = PROFILES["m1"]["reported_threshold"]
        elif args.threshold and args.threshold.lower().endswith(".json"):
            prior = json.loads(Path(args.threshold).read_text(encoding="utf-8"))
            if (prior.get("task"), prior.get("cohort"), prior.get("rule")) != ("m1", "VALID", "youden"):
                raise ValueError("Expected an M1 validation Youden result.")
            if prior.get("model_id") != model_id:
                raise ValueError("Validation and evaluation models or sampling seeds differ.")
            threshold = float(prior["threshold"])
            rule = "frozen_validation"
        elif args.threshold is not None:
            if model_id:
                raise ValueError("Use the validation metrics.json file for this model.")
            threshold = float(args.threshold)
            rule = "fixed"
        else:
            raise ValueError("M1 requires --threshold.")
    elif args.threshold is not None:
        raise ValueError("M2 uses argmax and does not accept a threshold.")
    result = evaluate(y, p, threshold)
    result.update(task=args.task, cohort=args.cohort, rule=rule, input_sha256=input_hashes(args))
    if model_id is not None:
        result["model_id"] = model_id
    write_json(new_run(args.out) / "metrics.json", result)


def configure(args):
    from .model import BACKBONES

    args.backbone = args.backbone or PROFILES[args.task]["backbone"]
    if args.backbone not in BACKBONES:
        raise ValueError("Supported backbones: " + ", ".join(BACKBONES))
    args.views = tuple(args.views)
    if args.views != tuple(v for v in VIEWS if v in args.views):
        raise ValueError("Use unique views in axial, coronal, sagittal order.")
    if args.task == "m2" and args.views != VIEWS:
        raise ValueError("View ablation is defined for M1 only.")
    if args.batch_size < 1 or not 0 <= args.seed < 2**32:
        raise ValueError("Use a positive batch size and an unsigned 32-bit seed.")
    if args.command == "train":
        if not 1 <= args.epochs <= TRAINING["epochs"] or args.patience < 1:
            raise ValueError("Use 1 to 100 epochs and positive patience.")
        if not math.isfinite(args.lr) or args.lr <= 0:
            raise ValueError("Expected a positive finite learning rate.")


def main(argv=None):
    args = parser().parse_args(argv)
    if args.out.exists():
        raise FileExistsError("Choose a new output directory.")
    if args.command in ("split", "check-splits"):
        if args.command == "split":
            labels = labels_for(read_table(args.labels), args.task)
            parts = create_split(labels, args.task)
        else:
            parts = splits_from(args.splits)
            if args.parent:
                parent = splits_from(args.parent)
                for key, ids in parts.items():
                    if not set(ids).issubset(parent.get(key, [])):
                        raise ValueError(f"Subset does not preserve the parent {key} allocation.")
        run = new_run(args.out)
        write_json(run / "counts.json", {k: len(v) for k, v in parts.items()})
        if args.command == "split":
            write_json(run / "splits.json", parts)
    elif args.command == "score":
        score(args)
    else:
        configure(args)
        from .engine import predict, train
        if args.command == "cam":
            from .gradcam import explain
            explain(args)
        elif args.command == "train":
            train(args)
        else:
            predict(args)
