"""Private inputs and immutable run directories."""

import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd


PROFILES = json.loads(files(__package__).joinpath("profiles.json").read_text("utf-8"))
TRAINING = json.loads(files(__package__).joinpath("training.json").read_text("utf-8"))
CHECKPOINT_FORMAT = "ascites-ct/0.2.0"
VIEWS = ("axial", "coronal", "sagittal")
PARTITIONS = ("TRAIN", "VALID", "TEST0", "TEST1")


def input_hashes(args):
    """Record private input versions without path names."""
    result = {}
    for key in ("labels", "splits", "weights", "predictions"):
        if path := getattr(args, key, None):
            with Path(path).open("rb") as stream:
                result[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def new_run(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_table(path):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        table = pd.read_excel(path, dtype=str, keep_default_na=False)
    elif path.suffix.lower() == ".csv":
        table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    else:
        raise ValueError("Use a CSV or XLSX table.")
    if table.empty:
        raise ValueError("Empty input table.")
    return table


def check_ids(ids):
    if not ids or any(not isinstance(x, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", x) or x.endswith(".") for x in ids):
        raise ValueError("Expected nonempty pseudonyms without path separators.")
    if len(ids) != len({x.casefold() for x in ids}):
        raise ValueError("Duplicate or overlapping patient identifiers.")


def labels_for(table, task):
    if not {"ptid", "label"}.issubset(table):
        raise ValueError("Required columns are ptid and label.")
    ids = table.ptid.tolist()
    check_ids(ids)
    y = pd.to_numeric(table.label, errors="coerce").to_numpy()
    if not np.isin(y, np.arange(len(PROFILES[task]["classes"]))).all():
        raise ValueError("Out-of-range or missing reference label.")
    return dict(zip(ids, y.astype(int).tolist()))


def splits_from(path):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError("Duplicate split key.")
        return result

    data = json.loads(Path(path).read_text("utf-8-sig"), object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or not set(PARTITIONS[:3]) <= set(data) <= set(PARTITIONS):
        raise ValueError("Use TRAIN, VALID, TEST0 and optionally TEST1.")
    if any(not isinstance(ids, list) or not ids for ids in data.values()):
        raise ValueError("Each partition must be a nonempty list.")
    check_ids([i for ids in data.values() for i in ids])
    return data


def subset_labels(table, task, ids):
    if "ptid" not in table:
        raise ValueError("Missing ptid column.")
    labels = labels_for(table.loc[table.ptid.isin(ids)], task)
    if set(ids) - labels.keys():
        raise ValueError("Missing labels for one or more allocated patients.")
    return {i: labels[i] for i in ids}


def image_path(root, view, pid):
    return Path(root) / f"images_AP_{view}_normalization" / f"{pid}.nii.gz"


def require_images(root, views, ids):
    missing = sum(not image_path(root, view, pid).is_file() for pid in ids for view in views)
    if missing:
        raise FileNotFoundError(f"{missing} required view files are missing.")


def create_split(labels, task):
    """Create new allocations. Use frozen split files for existing study cohorts."""
    from random import Random
    from sklearn.model_selection import train_test_split

    ids = list(labels)
    if task == "m1":
        ids.sort()
        Random(999999).shuffle(ids)
        ndev = int(0.9 * len(ids))
        ntrain = int(0.8 * ndev)
        train, valid, internal = ids[:ntrain], ids[ntrain:ndev], ids[ndev:]
    else:
        rare = [i for i in ids if labels[i] == 3]
        rest = [i for i in ids if labels[i] != 3]
        if len(rare) < 3:
            raise ValueError("M2 split requires at least three class 3 records.")
        train_3, other = train_test_split(rare, test_size=2, random_state=99)
        val_3, test_3 = train_test_split(other, test_size=1, random_state=99)

        def stratified(group, fraction):
            return train_test_split(group, stratify=[labels[i] for i in group],
                                    test_size=fraction, random_state=99)

        dev, internal = stratified(rest, 0.1)
        train, valid = stratified(dev, 0.2)
        train, valid, internal = train + train_3, valid + val_3, internal + test_3
    result = dict(zip(PARTITIONS, (train, valid, internal)))
    expected = set(range(len(PROFILES[task]["classes"])))
    if any({labels[i] for i in part} != expected for part in result.values()):
        raise ValueError("A new split lacks one or more classes. Supply an audited allocation.")
    return result
