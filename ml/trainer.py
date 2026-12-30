"""Train, calibrate, evaluate and save all models."""
import hashlib
import json
import os
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from deep_learning.networks import ARCHITECTURES, build_dl_model
from ml.estimators import ML_MODELS, SEED, build_ml_model
from ml.preprocessing import prepare

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_ROOT = os.environ.get("RETAINEDU_MODELS", ROOT)
ALL_KEYS = list(ML_MODELS) + list(ARCHITECTURES)


def family_of(key):
    return "DL" if key in ARCHITECTURES else "ML"


def label_of(key):
    return ARCHITECTURES[key][0] if key in ARCHITECTURES else ML_MODELS[key][0]


def saved_dir(schema, family="ML"):
    folder = os.path.join(SAVE_ROOT, "deep_learning" if family == "DL" else "ml", "saved", schema)
    os.makedirs(folder, exist_ok=True)
    return folder


def model_path(schema, key):
    return os.path.join(saved_dir(schema, family_of(key)), f"{key}.joblib")


def registry_path(schema):
    return os.path.join(saved_dir(schema), "registry.json")


def load_registry(schema):
    try:
        with open(registry_path(schema), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def save_registry(schema, registry):
    path = registry_path(schema)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(registry, fh, indent=1)
    os.replace(path + ".tmp", path)


def library_versions(key):
    """Versions that decide whether a saved model file can be opened safely."""
    import sklearn
    found = {"scikit-learn": ".".join(sklearn.__version__.split(".")[:2])}
    if key == "xgboost":
        import xgboost
        found["xgboost"] = xgboost.__version__.split(".")[0]
    return found


def outdated(schema):
    """Models saved with other library versions, or whose file is missing. Active model first."""
    registry = load_registry(schema)
    if not registry:
        return []
    keys = [k for k, m in registry["models"].items()
            if m.get("versions") != library_versions(k) or not os.path.exists(model_path(schema, k))]
    return sorted(keys, key=lambda k: k != registry.get("active"))


def training_file(schema):
    """The file the saved models were trained on, found by its contents."""
    registry = load_registry(schema) or {}
    data = registry.get("dataset", {})
    for folder in (os.path.join(ROOT, "datasets"), os.path.join(ROOT, "uploads")):
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            path = os.path.join(folder, name)
            if name.lower().endswith((".csv", ".xlsx")) and signature(
                    path, data.get("enrolled_policy"), data.get("stage")) == registry.get("signature"):
                return path
    return None


def rebuild(schema, keys, progress=None):
    """Train the given models again on the same data; the active model stays selected."""
    path = training_file(schema)
    if path is None:
        raise ValueError("The training file of the saved models was not found. "
                         "Choose a dataset on the Model Training page and train again.")
    data = load_registry(schema)["dataset"]
    return train_models(path, keys, data["enrolled_policy"] or "exclude", data["stage"] or "full",
                        progress, keep_active=True)


def choose_thresholds(y, p):
    """Turn a probability into Low / Medium / High using training folds only.

    High   : the cut-off with the best F1-score for the dropout class
    Medium : the highest cut-off that still finds 90 % of actual dropouts
    """
    precision, recall, cuts = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    high = float(cuts[int(np.argmax(f1))])
    enough = cuts[recall >= 0.90]
    medium = float(enough.max()) if len(enough) else high / 2
    return {"medium": round(min(medium, high * 0.8), 4), "high": round(high, 4)}


def risk_level(probability, thresholds):
    if probability >= thresholds["high"]:
        return "High"
    return "Medium" if probability >= thresholds["medium"] else "Low"


def evaluate(y, p, thresholds):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thresholds["high"]).astype(int)
    fpr, tpr, _ = roc_curve(y, p)
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int))
    order = np.argsort(p)
    calibration, ece = [], 0.0
    for part in np.array_split(order, 8):
        predicted, observed = float(p[part].mean()), float(y[part].mean())
        ece += abs(predicted - observed) * len(part) / len(p)
        calibration.append([round(predicted, 4), round(observed, 4), len(part)])
    levels = np.array([risk_level(v, thresholds) for v in p])
    bands = {}
    for level in ("Low", "Medium", "High"):
        mask = levels == level
        bands[level] = {"students": int(mask.sum()), "dropouts": int(y[mask].sum()),
                        "rate": round(float(y[mask].mean()), 4) if mask.any() else None}
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "brier": round(brier_score_loss(y, p), 4),
        "ece": round(ece, 4),
        "confusion": confusion_matrix(y, pred).tolist(),
        "report": classification_report(y, pred, target_names=["Continues", "Dropout"],
                                        output_dict=True, zero_division=0),
        "roc": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(fpr[keep], tpr[keep])],
        "calibration": calibration, "bands": bands,
    }


def signature(path, enrolled_policy, stage):
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    return f"{digest}-{enrolled_policy}-{stage}"


def train_models(path, keys=None, enrolled_policy="exclude", stage="full", progress=None,
                 keep_active=False):
    """Train the chosen models on one file and update the registry of that dataset."""
    keys = list(keys or ALL_KEYS)
    progress = progress or (lambda pct, message: None)
    progress(2, "Reading and cleaning the dataset")
    data = prepare(path, enrolled_policy=enrolled_policy, stage=stage)
    schema, X, y = data["schema"], data["X"], data["y"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    sign = signature(path, data["enrolled_policy"], data["stage"])
    registry = load_registry(schema)
    if not registry or registry.get("signature") != sign:
        registry = {"signature": sign, "schema": schema, "models": {}}   # new data: results restart
    registry["dataset"] = {
        "file": os.path.basename(path), "raw_rows": data["raw_rows"], "rows": data["rows"],
        "features": len(data["numeric"]) + len(data["categorical"]), "dropout_rate": data["dropout_rate"],
        "train_rows": len(X_train), "test_rows": len(X_test),
        "enrolled_policy": data["enrolled_policy"], "stage": data["stage"]}

    background = X_train.sample(min(40, len(X_train)), random_state=SEED)
    for number, key in enumerate(keys):
        progress(5 + 90 * number / len(keys), f"Training {label_of(key)}")
        started = time.time()
        build = build_dl_model if key in ARCHITECTURES else build_ml_model
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
        oof = cross_val_predict(build(key, data["numeric"], data["categorical"]), X_train, y_train,
                                cv=folds, method="predict_proba")[:, 1]
        fold_auc = [roc_auc_score(y_train[i], oof[i]) for _, i in folds.split(X_train, y_train)]
        thresholds = choose_thresholds(y_train, oof)
        model = build(key, data["numeric"], data["categorical"]).fit(X_train, y_train)
        metrics = evaluate(y_test, model.predict_proba(X_test)[:, 1], thresholds)
        metrics.update(cv_auc=round(float(np.mean(fold_auc)), 4), cv_std=round(float(np.std(fold_auc)), 4))
        history = getattr(model.named_steps["clf"], "history_", None) if key in ARCHITECTURES else None
        trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        bundle = {"key": key, "label": label_of(key), "family": family_of(key), "schema": schema,
                  "numeric": data["numeric"], "categorical": data["categorical"], "model": model,
                  "thresholds": thresholds, "background": background, "trained_at": trained_at,
                  "signature": sign}
        target = model_path(schema, key)
        joblib.dump(bundle, target + ".tmp", compress=3)
        os.replace(target + ".tmp", target)
        registry["models"][key] = {
            "label": label_of(key), "family": family_of(key), "trained_at": trained_at,
            "versions": library_versions(key), "seconds": round(time.time() - started, 1), "thresholds": thresholds, "metrics": metrics,
            "history": history, "balancing": ("weighted loss (pos_weight)" if key in ARCHITECTURES
                                              else ML_MODELS[key][1])}
        # The model is chosen on cross-validation, never on the test set
        registry["best"] = max(registry["models"], key=lambda k: registry["models"][k]["metrics"]["cv_auc"])
        if not keep_active or registry.get("active") not in registry["models"]:
            registry["active"] = registry["best"]
        save_registry(schema, registry)
    progress(97, "Saving results")
    return registry


def set_active(schema, key):
    registry = load_registry(schema)
    if not registry or key not in registry["models"]:
        raise ValueError("That model has not been trained.")
    registry["active"] = key
    save_registry(schema, registry)
