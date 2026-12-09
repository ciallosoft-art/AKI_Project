"""Data loading, validation and feature/label extraction.

The raw Excel file is only ever read; it is never written back.
`row_id` is the 0-based row index of the data rows (header excluded) and is used
only for splitting, auditing and hand-over -- never as a model input.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "y"
ROW_ID = "row_id"
FEATURES = [f"X_{i}" for i in range(1, 47)]
BINARY_FEATURES = [f"X_{i}" for i in range(1, 27)]
NUMERIC_FEATURES = [f"X_{i}" for i in range(27, 47)]
POSITIVE_CLASS = 1

# Facts verified in TASK.md; differences are recorded, structural violations raise.
EXPECTED = {
    "n_rows": 256,
    "n_features": 46,
    "label_counts": {"0": 174, "1": 82},
    "n_missing": 0,
    "n_duplicate_rows": 0,
    "n_constant_features": 0,
}


class DataValidationError(ValueError):
    """Raised when the data structure is incompatible with the task definition."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: str | Path, sheet: str = "Sheet1") -> pd.DataFrame:
    """Read the Excel sheet and attach `row_id` (0-based, header excluded)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    df = df.reset_index(drop=True)
    df.insert(0, ROW_ID, np.arange(len(df), dtype=int))
    return df


def validate(df: pd.DataFrame) -> dict:
    """Check structure and content; return a JSON-serialisable summary.

    Hard errors (raise DataValidationError): missing feature/label columns,
    non-numeric features, infinite values, labels missing or outside {0, 1},
    binary features with values outside {0, 1}.
    Soft differences from the TASK.md facts (row count, label counts, missing,
    duplicates, constant columns) are recorded in `differences_from_expected`.
    """
    errors: list[str] = []
    columns = [c for c in df.columns if c != ROW_ID]
    missing_cols = [c for c in FEATURES + [TARGET] if c not in columns]
    extra_cols = [c for c in columns if c not in FEATURES + [TARGET]]
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    feat = df[FEATURES]
    non_numeric = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(feat[c])]
    if non_numeric:
        raise DataValidationError(f"Non-numeric feature columns: {non_numeric}")

    values = feat.to_numpy(dtype=float)
    n_inf = int(np.isinf(values).sum())
    if n_inf:
        errors.append(f"{n_inf} infinite feature values")

    y = df[TARGET]
    if y.isna().any():
        errors.append(f"{int(y.isna().sum())} missing labels")
    label_values = sorted(pd.unique(y.dropna()).tolist())
    if not set(label_values) <= {0, 1}:
        errors.append(f"Label values outside {{0,1}}: {label_values}")

    binary_values = {}
    bad_binary = []
    for c in BINARY_FEATURES:
        vals = sorted(pd.unique(df[c].dropna()).tolist())
        binary_values[c] = [int(v) if float(v).is_integer() else float(v) for v in vals]
        if not set(vals) <= {0, 1}:
            bad_binary.append(c)
    if bad_binary:
        errors.append(f"Binary features with values outside {{0,1}}: {bad_binary}")
    if errors:
        raise DataValidationError("; ".join(errors))

    missing_per_col = {c: int(v) for c, v in df[FEATURES + [TARGET]].isna().sum().items() if v}
    n_missing = int(df[FEATURES + [TARGET]].isna().sum().sum())
    n_dup_full = int(df[FEATURES + [TARGET]].duplicated().sum())
    n_dup_features = int(df[FEATURES].duplicated().sum())
    constant = [c for c in FEATURES if df[c].nunique(dropna=True) <= 1]
    counts = {str(int(k)): int(v) for k, v in y.value_counts().sort_index().items()}
    n = len(df)

    numeric_stats = {
        c: {
            "dtype": str(df[c].dtype),
            "min": float(df[c].min()),
            "max": float(df[c].max()),
            "mean": float(df[c].mean()),
            "std": float(df[c].std(ddof=1)),
            "median": float(df[c].median()),
            "n_unique": int(df[c].nunique()),
        }
        for c in NUMERIC_FEATURES
    }

    observed = {
        "n_rows": n,
        "n_features": len(FEATURES),
        "label_counts": counts,
        "n_missing": n_missing,
        "n_duplicate_rows": n_dup_full,
        "n_constant_features": len(constant),
    }
    differences = {k: {"expected": EXPECTED[k], "observed": observed[k]}
                   for k in EXPECTED if EXPECTED[k] != observed[k]}

    return {
        "n_rows": n,
        "n_columns_in_file": len(columns),
        "columns_in_file": columns,
        "extra_columns_ignored": extra_cols,
        "feature_columns": FEATURES,
        "binary_features": BINARY_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target": TARGET,
        "positive_class": POSITIVE_CLASS,
        "row_id_definition": "0-based index of data rows in Sheet1 (header excluded); not a model input",
        "dtypes": {c: str(df[c].dtype) for c in FEATURES + [TARGET]},
        "label_counts": counts,
        "label_proportions": {k: round(v / n, 6) for k, v in counts.items()},
        "positive_rate": round(counts.get("1", 0) / n, 6),
        "majority_class_accuracy": round(max(counts.values()) / n, 6),
        "n_missing_total": n_missing,
        "missing_per_column": missing_per_col,
        "n_infinite_values": n_inf,
        "n_duplicate_rows_features_and_label": n_dup_full,
        "n_duplicate_rows_features_only": n_dup_features,
        "constant_features": constant,
        "binary_feature_values": binary_values,
        "binary_features_all_in_0_1": True,
        "label_values": [int(v) for v in label_values],
        "numeric_feature_stats": numeric_stats,
        "expected_from_task": EXPECTED,
        "differences_from_expected": differences,
        "matches_expected": not differences,
    }


def get_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return X (46 features in natural order), y (int 0/1) and row_id."""
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).to_numpy()
    row_id = df[ROW_ID].to_numpy()
    assert list(X.columns) == FEATURES
    assert TARGET not in X.columns and ROW_ID not in X.columns
    return X, y, row_id
