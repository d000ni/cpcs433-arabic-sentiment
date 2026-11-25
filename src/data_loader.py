"""Shared loader for the prepared ArSAS datasets."""

from pathlib import Path

import pandas as pd


ID_COLUMN = "#Tweet_ID"
TEXT_COLUMN = "Tweet_text"
LABEL_COLUMN = "Sentiment_label"
SPLIT_COLUMN = "split"

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_CURATED_PATH = _REPOSITORY_ROOT / "data" / "cleaned" / "arsas_clean.csv"
_MANIFEST_PATH = _REPOSITORY_ROOT / "data" / "splits" / "split_manifest.csv"
_LEVEL_PATHS = {
    "L1": _REPOSITORY_ROOT / "data" / "preprocessed" / "L1.csv",
    "L2": _REPOSITORY_ROOT / "data" / "preprocessed" / "L2.csv",
    "L3": _REPOSITORY_ROOT / "data" / "preprocessed" / "L3.csv",
}
_SPLITS = ("train", "validation", "test")
_OUTPUT_COLUMNS = [ID_COLUMN, TEXT_COLUMN, LABEL_COLUMN]


def _read_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file not found: {path}")

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype="string",
        keep_default_na=False,
    )
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    for column in sorted(required_columns):
        invalid_values = frame[column].isna() | frame[column].str.strip().eq("")
        if invalid_values.any():
            raise ValueError(
                f"{path.name} contains missing, empty, or whitespace-only "
                f"{column} values."
            )
    if not frame[ID_COLUMN].is_unique:
        raise ValueError(f"{path.name} contains duplicate {ID_COLUMN} values.")
    return frame


def load_dataset(level: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load one preprocessing level using the shared split manifest.

    Args:
        level: Preprocessing level: ``L0``, ``L1``, ``L2``, or ``L3``.

    Returns:
        Train, validation, and test data frames in manifest order. Each contains
        ``#Tweet_ID``, ``Tweet_text``, and ``Sentiment_label`` only.
    """
    if not isinstance(level, str):
        raise TypeError("level must be a string: L0, L1, L2, or L3.")

    normalized_level = level.strip().upper()
    supported_levels = {"L0", *_LEVEL_PATHS}
    if normalized_level not in supported_levels:
        raise ValueError(
            f"Unsupported preprocessing level {level!r}; expected L0, L1, L2, or L3."
        )

    curated = _read_csv(
        _CURATED_PATH,
        {ID_COLUMN, TEXT_COLUMN, LABEL_COLUMN},
    )
    manifest = _read_csv(
        _MANIFEST_PATH,
        {ID_COLUMN, SPLIT_COLUMN},
    )

    if manifest[SPLIT_COLUMN].isna().any():
        raise ValueError(f"{_MANIFEST_PATH.name} contains missing split assignments.")
    actual_splits = set(manifest[SPLIT_COLUMN])
    if actual_splits != set(_SPLITS):
        raise ValueError(
            f"{_MANIFEST_PATH.name} has invalid split values: {sorted(actual_splits)}."
        )

    labels = curated[[ID_COLUMN, LABEL_COLUMN]]
    if normalized_level == "L0":
        texts = curated[[ID_COLUMN, TEXT_COLUMN]]
    else:
        texts = _read_csv(
            _LEVEL_PATHS[normalized_level],
            {ID_COLUMN, TEXT_COLUMN},
        )[[ID_COLUMN, TEXT_COLUMN]]
        if set(texts[ID_COLUMN]) != set(curated[ID_COLUMN]):
            raise ValueError(
                f"{normalized_level}.csv IDs do not match the curated dataset IDs."
            )

    joined = manifest.merge(
        texts,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
        sort=False,
    ).merge(
        labels,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(joined) != len(manifest) or not joined[ID_COLUMN].equals(manifest[ID_COLUMN]):
        raise ValueError("Dataset join did not preserve complete manifest coverage and order.")
    for column in _OUTPUT_COLUMNS:
        invalid_values = joined[column].isna() | joined[column].str.strip().eq("")
        if invalid_values.any():
            raise ValueError(
                f"{normalized_level} contains missing, empty, or whitespace-only "
                f"{column} values for retained IDs."
            )

    partitions = tuple(
        joined.loc[joined[SPLIT_COLUMN].eq(split), _OUTPUT_COLUMNS].reset_index(drop=True)
        for split in _SPLITS
    )
    partition_ids = [set(partition[ID_COLUMN]) for partition in partitions]
    if any(
        partition_ids[index] & partition_ids[other]
        for index in range(len(partition_ids))
        for other in range(index + 1, len(partition_ids))
    ):
        raise ValueError("Split manifest assigns at least one ID to multiple partitions.")

    train, validation, test = partitions
    return train, validation, test
