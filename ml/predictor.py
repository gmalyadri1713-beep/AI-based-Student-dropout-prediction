"""Prediction and SHAP explanation with the saved models."""
import os
import threading

import joblib
import numpy as np
import pandas as pd

from ml.estimators import BalancedClassifier
from ml.preprocessing import transformed_origin
from ml.schemas import group_for, label_for
from ml.trainer import library_versions, load_registry, model_path, risk_level


class ModelUnavailable(RuntimeError):
    """No usable trained model was found."""


_cache = {}
_lock = threading.Lock()


def load_bundle(schema="institutional", key=None):
    registry = load_registry(schema)
    if not registry or not registry.get("models"):
        raise ModelUnavailable("No trained model was found. Open Model Training and train the models.")
    key = key or registry["active"]
    path = model_path(schema, key)
    if key not in registry["models"] or not os.path.exists(path):
        raise ModelUnavailable("That model has not been trained yet.")
    if registry["models"][key].get("versions") != library_versions(key):
        raise ModelUnavailable(f"{registry['models'][key]['label']} is being prepared for this computer. "
                               "Try again in a minute, or train it from Model Training.")
    stamp = os.path.getmtime(path)
    with _lock:
        cached = _cache.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        try:
            bundle = joblib.load(path)
        except Exception as exc:
            raise ModelUnavailable(
                f"The model file could not be opened ({type(exc).__name__}). "
                "Train the models again from Model Training.") from exc
        _cache[path] = (stamp, bundle)
        return bundle


def _frame(rows, bundle):
    columns = bundle["numeric"] + bundle["categorical"]
    return pd.DataFrame(rows).reindex(columns=columns).apply(pd.to_numeric, errors="coerce").astype(float)


def predict_proba(rows, bundle):
    frame = _frame(rows, bundle)
    if bundle["categorical"]:
        frame[bundle["categorical"]] = frame[bundle["categorical"]].fillna(-1).astype(int)
    return bundle["model"].predict_proba(frame)[:, 1]


def _pipeline(bundle):
    model = bundle["model"]
    if hasattr(model, "calibrated_classifiers_"):
        return model.calibrated_classifiers_[0].estimator
    return model


def _fast_proba(bundle, columns):
    """Probability function for the permutation explainer.

    libsvm predicts slowly on the thousands of rows SHAP asks for, so the RBF
    decision function is computed with matrix operations for the SVM.
    """
    if bundle["key"] != "svm":
        return lambda a: predict_proba(pd.DataFrame(a, columns=columns), bundle)
    calibrated = bundle["model"].calibrated_classifiers_[0]
    prep, svc = calibrated.estimator.named_steps["prep"], calibrated.estimator.named_steps["clf"]
    vectors, dual, bias = svc.support_vectors_, svc.dual_coef_[0], svc.intercept_[0]

    def proba(a):
        frame = pd.DataFrame(a, columns=columns)
        if bundle["categorical"]:
            frame[bundle["categorical"]] = frame[bundle["categorical"]].fillna(-1).astype(int)
        x = np.asarray(prep.transform(frame))
        distance = (x ** 2).sum(1)[:, None] + (vectors ** 2).sum(1)[None] - 2 * x @ vectors.T
        return calibrated.calibrators[0].predict(np.exp(-svc._gamma * distance) @ dual + bias)
    return proba


def shap_values(rows, bundle):
    """SHAP value per original feature; positive pushes towards dropout.

    Trees use TreeExplainer and Logistic Regression uses LinearExplainer on the
    model score. SVM, KNN, ANN and DNN use the model-agnostic
    PermutationExplainer on the calibrated probability.
    """
    import shap
    frame = _frame(rows, bundle)
    columns = list(frame.columns)
    key = bundle["key"]
    pipeline = _pipeline(bundle)
    if key in ("logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "xgboost"):
        prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
        if isinstance(clf, BalancedClassifier):
            clf = clf.estimator_
        data = np.asarray(prep.transform(frame))
        if key == "logistic_regression":
            base = np.asarray(prep.transform(bundle["background"]))
            values = shap.LinearExplainer(clf, base).shap_values(data)
        else:
            values = shap.TreeExplainer(clf).shap_values(data, check_additivity=False)
        if isinstance(values, list):
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
        origin = transformed_origin(prep, bundle["numeric"], bundle["categorical"])
        out = np.zeros((len(frame), len(columns)))
        for j, name in enumerate(origin):
            out[:, columns.index(name)] += values[:, j]
        return out, columns
    background = bundle["background"].reindex(columns=columns).astype(float).fillna(
        bundle["background"].median(numeric_only=True)).to_numpy()
    explainer = shap.PermutationExplainer(_fast_proba(bundle, columns), background, seed=0)
    filled = frame.fillna(bundle["background"].median(numeric_only=True)).to_numpy()
    result = explainer(filled, max_evals=4 * len(columns) + 2, silent=True)
    return np.asarray(result.values), columns


def predict(rows, schema="institutional", key=None, explain=True, top=8):
    """Predict a list of feature dictionaries."""
    bundle = load_bundle(schema, key)
    probabilities = predict_proba(rows, bundle)
    values, columns = shap_values(rows, bundle) if explain else (None, None)
    results = []
    for i, probability in enumerate(probabilities):
        factors = []
        if explain:
            for j in np.argsort(-np.abs(values[i]))[:top]:
                if abs(values[i][j]) < 1e-9:
                    continue
                raw = rows[i].get(columns[j])
                missing = raw is None or (isinstance(raw, float) and np.isnan(raw))
                factors.append({"feature": columns[j], "label": label_for(columns[j]),
                                "group": group_for(columns[j]), "value": None if missing else round(float(raw), 2),
                                "impact": round(float(values[i][j]), 4),
                                "direction": "raises" if values[i][j] > 0 else "lowers"})
        results.append({"probability": round(float(probability), 4),
                        "risk_level": risk_level(probability, bundle["thresholds"]),
                        "factors": factors, "model": bundle["label"], "model_key": bundle["key"],
                        "model_version": bundle["trained_at"], "thresholds": bundle["thresholds"]})
    return results


def global_importance(schema="institutional", key=None):
    """Mean absolute SHAP value over the stored background students."""
    bundle = load_bundle(schema, key)
    values, columns = shap_values(bundle["background"].to_dict("records"), bundle)
    mean = np.abs(values).mean(axis=0)
    order = np.argsort(-mean)[:12]
    return [{"label": label_for(columns[i]), "value": round(float(mean[i]), 4)} for i in order]
