"""Dataset loading, cleaning and transformation."""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.schemas import (INSTITUTIONAL_FEATURES, UCI_CATEGORICAL, UCI_NUMERIC, UCI_REQUIRED)


class DatasetError(ValueError):
    """Raised with a readable message when a file cannot be used."""


def normalise_name(name):
    """'Curricular units 1st sem (approved)' -> 'curricular_units_1st_sem_approved'."""
    text = str(name).replace("'", "").replace("\u2019", "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def read_table(path):
    """Read CSV (comma, semicolon or tab separated) or XLSX."""
    path = str(path)
    try:
        if path.lower().endswith(".xlsx"):
            frame = pd.read_excel(path)
        else:
            with open(path, encoding="utf-8-sig", errors="replace") as fh:
                header = fh.readline()
            sep = max(",;\t", key=header.count)
            frame = pd.read_csv(path, sep=sep, encoding="utf-8-sig", encoding_errors="replace")
    except Exception as exc:
        raise DatasetError(f"The file could not be read: {exc}") from exc
    if frame.empty:
        raise DatasetError("The file has no data rows.")
    frame.columns = [normalise_name(c) for c in frame.columns]
    if frame.columns.duplicated().any():
        raise DatasetError("The file has two columns with the same name.")
    return frame


def detect_schema(frame):
    cols = set(frame.columns)
    if set(UCI_REQUIRED) - {"target"} <= cols:
        return "uci"
    needed = set(INSTITUTIONAL_FEATURES) - {"marks_change"}
    if needed <= cols:
        return "institutional"
    missing_inst = sorted(needed - cols)
    raise DatasetError(
        "The columns match neither the institutional nor the UCI format. "
        "Missing institutional columns: " + ", ".join(missing_inst[:6])
        + (" ..." if len(missing_inst) > 6 else ""))


def clean_institutional(frame, need_target=True):
    frame = frame.copy()
    raw = [c for c in INSTITUTIONAL_FEATURES if c != "marks_change"]
    for col in raw:
        lo, hi = INSTITUTIONAL_FEATURES[col][1:3]
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame.loc[(frame[col] < lo) | (frame[col] > hi), col] = np.nan
    frame["marks_change"] = (frame["current_marks"] - frame["previous_marks"]).round(2)
    if need_target:
        if "dropout" not in frame.columns:
            raise DatasetError("A training file needs a 'dropout' column with 0 and 1.")
        frame["dropout"] = pd.to_numeric(frame["dropout"], errors="coerce")
        frame = frame[frame["dropout"].isin([0, 1])]
        frame["dropout"] = frame["dropout"].astype(int)
        frame = frame.drop_duplicates()
    return frame.reset_index(drop=True)


def clean_uci(frame, need_target=True, enrolled_policy="exclude"):
    """Clean the UCI file and build the binary target.

    enrolled_policy
      exclude - rows still 'Enrolled' are left out: their final outcome is unknown (default)
      retain  - 'Enrolled' rows count as not dropped out (0)
    """
    frame = frame.copy()
    for col in UCI_NUMERIC:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in UCI_CATEGORICAL:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(-1).astype(int)
    if need_target:
        if "target" not in frame.columns:
            raise DatasetError("The UCI training file needs the 'Target' column.")
        label = frame["target"].astype(str).str.strip().str.lower()
        frame = frame[label.isin(["dropout", "enrolled", "graduate"])]
        label = label.loc[frame.index]
        if enrolled_policy == "exclude":
            frame = frame[label != "enrolled"]
            label = label.loc[frame.index]
        frame["dropout"] = (label == "dropout").astype(int)
        frame = frame.drop_duplicates()
    return frame.reset_index(drop=True)


def feature_columns(frame, schema, stage="full"):
    """Return (numeric, categorical) predictors present in the frame.

    stage='first_semester' removes 2nd-semester columns so the UCI model can be
    used earlier in the student's course.
    """
    if schema == "institutional":
        return list(INSTITUTIONAL_FEATURES), []
    numeric = [c for c in UCI_NUMERIC if c in frame.columns]
    categorical = [c for c in UCI_CATEGORICAL if c in frame.columns]
    if stage == "first_semester":
        numeric = [c for c in numeric if "2nd_sem" not in c]
    return numeric, categorical


def prepare(path, schema=None, enrolled_policy="exclude", stage="full"):
    """Load a training file and return a dict ready for the trainers."""
    raw = read_table(path)
    found = detect_schema(raw)
    if schema and schema != found:
        raise DatasetError(f"This file is in {found} format, not {schema}.")
    if found == "uci":
        frame = clean_uci(raw, True, enrolled_policy)
    else:
        frame = clean_institutional(raw, True)
    if len(frame) < 200:
        raise DatasetError(f"Only {len(frame)} usable rows were found; at least 200 are needed.")
    counts = frame["dropout"].value_counts()
    if len(counts) < 2 or counts.min() < 30:
        raise DatasetError("Both outcomes need at least 30 rows each.")
    numeric, categorical = feature_columns(frame, found, stage)
    return {
        "schema": found, "X": frame[numeric + categorical], "y": frame["dropout"].to_numpy(),
        "numeric": numeric, "categorical": categorical, "raw_rows": len(raw), "rows": len(frame),
        "dropout_rate": float(frame["dropout"].mean()),
        "enrolled_policy": enrolled_policy if found == "uci" else None,
        "stage": stage if found == "uci" else None,
    }


def build_preprocessor(numeric, categorical):
    steps = [("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                               ("scale", StandardScaler())]), numeric)]
    if categorical:
        steps.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=25,
                                           sparse_output=False), categorical))
    return ColumnTransformer(steps)


def transformed_origin(preprocessor, numeric, categorical):
    """For each transformed column, the original feature it came from."""
    origin = list(numeric)
    if categorical:
        encoder = preprocessor.named_transformers_["cat"]
        for col, out in zip(categorical, _onehot_sizes(encoder)):
            origin += [col] * out
    return origin


def _onehot_sizes(encoder):
    """Output columns per input column; rare categories share one column."""
    rare = getattr(encoder, "infrequent_categories_", [None] * len(encoder.categories_))
    return [len(c) if r is None else len(c) - len(r) + 1 for c, r in zip(encoder.categories_, rare)]
