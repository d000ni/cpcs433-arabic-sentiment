"""Shared evaluation, prediction logging, and results table utilities for CPCS 433."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


CLASSES = ("Negative", "Neutral", "Positive")
LEVELS = ("L0", "L1", "L2", "L3")
SPLITS = ("train", "validation", "test")
MODELS = ("SVM", "BiLSTM")
PAIRS = ("Pair A", "Pair B")

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_ROOT = _REPOSITORY_ROOT / "results"
_DEFAULT_RESULTS_TABLE = _RESULTS_ROOT / "results_table.csv"

RESULTS_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "model",
    "pair",
    "level",
    "split",
    "macro_f1",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "f1_negative",
    "f1_neutral",
    "f1_positive",
    "precision_negative",
    "precision_neutral",
    "precision_positive",
    "recall_negative",
    "recall_neutral",
    "recall_positive",
    "notes",
]


def _validate_and_normalize_labels(
    y_true: Sequence[Union[str, int]],
    y_pred: Sequence[Union[str, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate label arrays and normalize integer or string labels to canonical class names."""
    true_arr = np.asarray(y_true)
    pred_arr = np.asarray(y_pred)

    if true_arr.ndim != 1 or pred_arr.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-dimensional sequences.")
    if len(true_arr) == 0 or len(true_arr) != len(pred_arr):
        raise ValueError(
            f"Length mismatch or empty labels: len(y_true)={len(true_arr)}, len(y_pred)={len(pred_arr)}."
        )

    if np.issubdtype(true_arr.dtype, np.integer) and np.issubdtype(pred_arr.dtype, np.integer):
        valid_indices = set(range(len(CLASSES)))
        if not set(true_arr.tolist()).issubset(valid_indices) or not set(pred_arr.tolist()).issubset(valid_indices):
            raise ValueError(f"Integer labels must be in {sorted(valid_indices)} matching {CLASSES}.")
        true_str = np.array([CLASSES[int(idx)] for idx in true_arr], dtype=object)
        pred_str = np.array([CLASSES[int(idx)] for idx in pred_arr], dtype=object)
    else:
        true_str = np.array([str(val).strip() for val in true_arr], dtype=object)
        pred_str = np.array([str(val).strip() for val in pred_arr], dtype=object)

    allowed = set(CLASSES)
    unknown_true = set(true_str) - allowed
    unknown_pred = set(pred_str) - allowed
    if unknown_true or unknown_pred:
        raise ValueError(
            f"Unexpected sentiment labels: unknown_true={sorted(unknown_true)}, "
            f"unknown_pred={sorted(unknown_pred)}; expected {CLASSES}."
        )

    return true_str, pred_str


def _validate_metadata(model: str, level: str, split: str, pair: str) -> tuple[str, str, str, str]:
    """Validate and normalize experiment metadata fields."""
    if not isinstance(model, str) or model.strip() not in MODELS:
        raise ValueError(f"Unsupported model {model!r}; expected one of {MODELS}.")
    if not isinstance(level, str) or level.strip().upper() not in LEVELS:
        raise ValueError(f"Unsupported preprocessing level {level!r}; expected one of {LEVELS}.")
    if not isinstance(split, str) or split.strip().lower() not in SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {SPLITS}.")

    norm_model = model.strip()
    norm_level = level.strip().upper()
    norm_split = split.strip().lower()

    inferred_pair = "Pair A" if norm_model == "SVM" else "Pair B"
    norm_pair = pair.strip() if isinstance(pair, str) and pair.strip() else inferred_pair
    if norm_pair not in PAIRS:
        raise ValueError(f"Unsupported pair {pair!r}; expected one of {PAIRS}.")

    return norm_model, norm_level, norm_split, norm_pair


def evaluate_predictions(
    y_true: Sequence[Union[str, int]],
    y_pred: Sequence[Union[str, int]],
    model: str,
    level: str,
    split: str = "test",
    pair: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Evaluate predictions using Macro-F1 (primary) and supporting metrics."""
    norm_model, norm_level, norm_split, norm_pair = _validate_metadata(model, level, split, pair)
    true_str, pred_str = _validate_and_normalize_labels(y_true, y_pred)

    labels_list = list(CLASSES)
    macro_f1 = float(f1_score(true_str, pred_str, labels=labels_list, average="macro", zero_division=0))
    accuracy = float(accuracy_score(true_str, pred_str))
    macro_precision = float(precision_score(true_str, pred_str, labels=labels_list, average="macro", zero_division=0))
    macro_recall = float(recall_score(true_str, pred_str, labels=labels_list, average="macro", zero_division=0))

    per_f1 = f1_score(true_str, pred_str, labels=labels_list, average=None, zero_division=0)
    per_prec = precision_score(true_str, pred_str, labels=labels_list, average=None, zero_division=0)
    per_rec = recall_score(true_str, pred_str, labels=labels_list, average=None, zero_division=0)

    cm = confusion_matrix(true_str, pred_str, labels=labels_list)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{cls_name}" for cls_name in labels_list],
        columns=[f"pred_{cls_name}" for cls_name in labels_list],
    )

    per_class = {
        cls_name.lower(): {
            "precision": round(float(per_prec[idx]), 6),
            "recall": round(float(per_rec[idx]), 6),
            "f1": round(float(per_f1[idx]), 6),
            "support": int(np.sum(true_str == cls_name)),
        }
        for idx, cls_name in enumerate(labels_list)
    }

    return {
        "model": norm_model,
        "pair": norm_pair,
        "level": norm_level,
        "split": norm_split,
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(accuracy, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "per_class": per_class,
        "confusion_matrix": cm_df,
        "y_true_normalized": true_str,
        "y_pred_normalized": pred_str,
        "notes": str(notes).strip(),
    }


def create_blank_results_table(
    output_path: Path = _DEFAULT_RESULTS_TABLE,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Create the blank shared results table with pre-populated experiment slots."""
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.is_file() and not overwrite:
        return pd.read_csv(target_path, encoding="utf-8-sig")

    rows = []
    for model_name, pair_name in (("SVM", "Pair A"), ("BiLSTM", "Pair B")):
        for level_name in LEVELS:
            for split_name in ("validation", "test"):
                rows.append(
                    {
                        "run_id": f"{model_name}_{level_name}_{split_name}",
                        "timestamp_utc": "",
                        "model": model_name,
                        "pair": pair_name,
                        "level": level_name,
                        "split": split_name,
                        "macro_f1": "",
                        "accuracy": "",
                        "macro_precision": "",
                        "macro_recall": "",
                        "f1_negative": "",
                        "f1_neutral": "",
                        "f1_positive": "",
                        "precision_negative": "",
                        "precision_neutral": "",
                        "precision_positive": "",
                        "recall_negative": "",
                        "recall_neutral": "",
                        "recall_positive": "",
                        "notes": "",
                    }
                )

    blank_df = pd.DataFrame(rows, columns=RESULTS_COLUMNS)
    blank_df.to_csv(target_path, index=False, encoding="utf-8-sig")
    return blank_df


def save_run_results(
    metrics: dict[str, Any],
    tweet_ids: Optional[Sequence[str]] = None,
    results_root: Path = _RESULTS_ROOT,
) -> pd.DataFrame:
    """Save level-specific artifacts under results/<model>/<level>/ and update results_table.csv.

    Saves inside results/<model_lower>/<level>/:
      - <split>_metrics.json
      - <split>_confusion_matrix.csv
      - <split>_predictions.csv (if tweet_ids is provided)
    """
    root = Path(results_root)
    model_dir = metrics["model"].lower()  # "svm" or "bilstm"
    level_dir = metrics["level"]          # "L0", "L1", "L2", or "L3"
    split_name = metrics["split"]         # "train", "validation", or "test"

    run_dir = root / model_dir / level_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save metrics JSON
    json_payload = {
        k: v
        for k, v in metrics.items()
        if k not in {"confusion_matrix", "y_true_normalized", "y_pred_normalized"}
    }
    with open(run_dir / f"{split_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2, ensure_ascii=False)

    # 2. Save confusion matrix CSV
    metrics["confusion_matrix"].to_csv(
        run_dir / f"{split_name}_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    # 3. Save predictions with #Tweet_ID, true labels, and predicted labels
    if tweet_ids is not None:
        ids_series = pd.Series(list(tweet_ids), dtype="string")
        y_t = metrics["y_true_normalized"]
        y_p = metrics["y_pred_normalized"]
        if len(ids_series) != len(y_t):
            raise ValueError(
                f"Length mismatch: len(tweet_ids)={len(ids_series)} != len(y_true)={len(y_t)}."
            )
        preds_df = pd.DataFrame(
            {
                "#Tweet_ID": ids_series,
                "Sentiment_label": y_t,
                "predicted_label": y_p,
                "correct": (y_t == y_p),
            }
        )
        preds_df.to_csv(
            run_dir / f"{split_name}_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # 4. Update the master comparison table at results/results_table.csv
    table_path = root / "results_table.csv"
    if not table_path.is_file():
        df = create_blank_results_table(table_path, overwrite=False)
    else:
        df = pd.read_csv(table_path, encoding="utf-8-sig", dtype=object)

    run_id = f"{metrics['model']}_{metrics['level']}_{split_name}"
    per_class = metrics["per_class"]

    updated_row = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model": metrics["model"],
        "pair": metrics["pair"],
        "level": metrics["level"],
        "split": split_name,
        "macro_f1": metrics["macro_f1"],
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "f1_negative": per_class["negative"]["f1"],
        "f1_neutral": per_class["neutral"]["f1"],
        "f1_positive": per_class["positive"]["f1"],
        "precision_negative": per_class["negative"]["precision"],
        "precision_neutral": per_class["neutral"]["precision"],
        "precision_positive": per_class["positive"]["precision"],
        "recall_negative": per_class["negative"]["recall"],
        "recall_neutral": per_class["neutral"]["recall"],
        "recall_positive": per_class["positive"]["recall"],
        "notes": metrics.get("notes", ""),
    }

    if (df["run_id"] == run_id).any():
        for col, val in updated_row.items():
            df.loc[df["run_id"] == run_id, col] = val
    else:
        df = pd.concat([df, pd.DataFrame([updated_row])], ignore_index=True)

    df.to_csv(table_path, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    table = create_blank_results_table(overwrite=True)
    print(f"Created blank results table at {_DEFAULT_RESULTS_TABLE} with {len(table)} planned slots.")
