"""Patient-level classification metrics for prespecified cohorts."""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

from .io import PROFILES, labels_for, read_table


def read_predictions(path, task, cohort, *, include_model=False):
    table = read_table(path)
    model_id = None
    if "model_id" in table:
        if table.model_id.nunique() != 1 or not table.model_id.str.fullmatch("[a-f0-9]{64}").all():
            raise ValueError("Expected predictions for a single model and sampling seed.")
        model_id = table.model_id.iloc[0]
    prefix = cohort.capitalize()
    n = len(PROFILES[task]["classes"])
    if "ptid" not in table:
        mapping = {f"{prefix}_ptids": "ptid", f"{prefix}_true": "label"}
        if task == "m1":
            mapping[f"{prefix}_probs"] = "p1"
        else:
            mapping.update({f"{prefix}_probs_{i}": f"p{i}" for i in range(n)})
        if not set(mapping).issubset(table):
            raise ValueError("Input columns do not match the task and cohort.")
        table = table.rename(columns=mapping)
    elif "cohort" not in table or not table.cohort.eq(cohort).all():
        raise ValueError("Expected a single matching cohort.")
    if "task" in table and not table.task.eq(task).all():
        raise ValueError("Prediction task mismatch.")
    y = np.array(list(labels_for(table, task).values()))
    if task == "m1" and "p0" not in table and "p1" in table:
        table["p0"] = 1 - table.p1.astype(float)
    columns = [f"p{i}" for i in range(n)]
    if {k for k in table if k.startswith("p") and k[1:].isdigit()} != set(columns):
        raise ValueError("Expected one probability per class.")
    p = table[columns].to_numpy(dtype=float)
    check_probabilities(p)
    return (y, p, model_id) if include_model else (y, p)


def check_probabilities(p):
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-5)):
        raise ValueError("Invalid class probabilities. Check the original predictions.")


def auc(y, scores):
    if np.unique(y).size < 2:
        return None
    return float(roc_auc_score(y, scores))


def discrimination(y, p):
    if p.shape[1] == 2:
        return auc(y, p[:, 1])
    scores = [auc(y == i, col) for i, col in enumerate(p.T)]
    pairs = [(a, int((y == i).sum())) for i, a in enumerate(scores) if a is not None]
    if not pairs:
        return None
    return sum(a * n for a, n in pairs) / sum(n for _, n in pairs)


def youden(y, p):
    if set(y) != {0, 1}:
        raise ValueError("Youden selection requires both validation classes.")
    fpr, tpr, thresholds = roc_curve(y, p[:, 1], drop_intermediate=False)
    valid = np.isfinite(thresholds)
    return float(thresholds[valid][np.argmax((tpr - fpr)[valid])])


def ratio(a, b):
    return float(a / b) if b else None


def evaluate(y, p, threshold=None):
    check_probabilities(p)
    n, classes = p.shape
    if len(y) != n or not n or classes not in (2, 4) or not np.isin(y, range(classes)).all():
        raise ValueError("Check reference labels and class count.")
    binary = classes == 2
    if binary:
        if threshold is None or not 0 <= threshold <= 1:
            raise ValueError("M1 requires a fixed threshold between 0 and 1.")
        pred = (p[:, 1] >= threshold).astype(int)
    else:
        if threshold is not None:
            raise ValueError("M2 uses the highest-probability class.")
        pred = p.argmax(1)
    matrix = confusion_matrix(y, pred, labels=range(classes))
    correct = y == pred
    stats = {
        "n": n, "accuracy": float(correct.mean()), "confusion_matrix": matrix.tolist(),
        "f1": float(f1_score(y, pred, average="binary" if binary else "weighted", zero_division=0)),
    }
    if binary:
        tn, fp, fn, tp = matrix.ravel()
        score = p[:, 1]
        terms = np.zeros_like(p, dtype=float)
        np.log2(p, where=p > 0, out=terms)
        entropy = -(p * terms).sum(axis=1)
        cutoff = PROFILES["m1"]["entropy_cutoff"]
        keep = entropy <= cutoff
        stats.update(
            auc=discrimination(y, p), threshold=threshold, sensitivity=ratio(tp, tp + fn),
            specificity=ratio(tn, tn + fp), precision=ratio(tp, tp + fp),
            brier=float(np.mean((score - y) ** 2)),
            selective={"entropy_cutoff": cutoff, "n_retained": int(keep.sum()),
                       "coverage": float(keep.mean()), "n_review": int((~keep).sum()),
                       "accuracy": ratio(correct[keep].sum(), keep.sum()),
                       "auc": auc(y[keep], score[keep])},
        )
    else:
        order = np.argsort(-p, axis=1, kind="stable")
        support = matrix.sum(axis=1)
        true_pos = np.diag(matrix)
        false_pos = matrix.sum(axis=0) - true_pos
        true_neg = n - support - false_pos
        specificity = np.divide(true_neg, n - support, out=np.zeros(classes),
                                where=(n - support) > 0)
        precision = np.divide(true_pos, matrix.sum(0), out=np.zeros(classes),
                              where=matrix.sum(0) > 0)
        stats.update(
            weighted_ovr_auc=discrimination(y, p),
            weighted_sensitivity=float(true_pos.sum() / n),
            weighted_specificity=float(specificity @ support / n) if max(support) < n else None,
            weighted_precision=float(precision @ support / n),
            weighted_f1=stats.pop("f1"),
            class_auc=[auc(y == i, col) for i, col in enumerate(p.T)],
            support=support.tolist(),
            class_averaged_brier=float(np.mean((p - np.eye(classes)[y]) ** 2)),
            top_k={str(k): float((order[:, :k] == y[:, None]).any(1).mean())
                   for k in (1, 2, 3)},
        )
    return stats
