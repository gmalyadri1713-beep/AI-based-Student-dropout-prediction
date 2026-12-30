"""The seven machine-learning algorithms, each ready for imbalanced data."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ml.preprocessing import build_preprocessor

SEED = 42


class BalancedClassifier(ClassifierMixin, BaseEstimator):
    """Balance the classes inside fit(), for algorithms without class_weight.

    method='weight'     - balanced sample weights (boosting)
    method='oversample' - repeat minority rows (KNN, which cannot use weights)
    Balancing happens inside each training fold, so validation rows never leak.
    """

    def __init__(self, estimator, method="weight", random_state=SEED):
        self.estimator = estimator
        self.method = method
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        self.estimator_ = clone(self.estimator)
        if self.method == "oversample":
            rng = np.random.default_rng(self.random_state)
            size = max(np.sum(y == c) for c in self.classes_)
            index = np.concatenate([
                np.concatenate([np.flatnonzero(y == c),
                                rng.choice(np.flatnonzero(y == c), size - np.sum(y == c))])
                for c in self.classes_])
            self.estimator_.fit(X[index], y[index])
        else:
            self.estimator_.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# Logistic Regression uses strong regularisation (C=0.01): marks, internals and practicals are
# correlated, and weaker settings gave some of them the wrong sign in the explanations.
ML_MODELS = {
    "logistic_regression": ("Logistic Regression", "class_weight = balanced", lambda: LogisticRegression(
        C=0.01, max_iter=2000, class_weight="balanced")),
    "decision_tree": ("Decision Tree", "class_weight = balanced", lambda: DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=25, class_weight="balanced", random_state=SEED)),
    "random_forest": ("Random Forest", "class_weight = balanced_subsample", lambda: RandomForestClassifier(
        n_estimators=250, max_depth=11, min_samples_leaf=5, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED)),
    "svm": ("Support Vector Machine", "class_weight = balanced", lambda: SVC(
        C=1.0, kernel="rbf", gamma=0.01, class_weight="balanced", cache_size=500)),
    "gradient_boosting": ("Gradient Boosting", "balanced sample weights", lambda: BalancedClassifier(
        GradientBoostingClassifier(n_estimators=160, learning_rate=0.05, max_depth=3, subsample=0.8,
                                   min_samples_leaf=15, random_state=SEED))),
    "xgboost": ("XGBoost", "balanced sample weights", lambda: BalancedClassifier(
        XGBClassifier(n_estimators=220, learning_rate=0.05, max_depth=3, subsample=0.8,
                      colsample_bytree=0.8, reg_lambda=2.0, min_child_weight=3,
                      eval_metric="logloss", n_jobs=2, random_state=SEED))),
    "knn": ("K-Nearest Neighbors", "minority oversampling", lambda: BalancedClassifier(
        KNeighborsClassifier(n_neighbors=45, weights="uniform"), method="oversample")),
}


def build_ml_model(key, numeric, categorical):
    """Preprocessing + classifier, wrapped in Platt (sigmoid) calibration.

    Class balancing inflates raw scores; the calibrator is fitted on
    out-of-fold scores with the real class ratio, which corrects that.
    """
    pipeline = Pipeline([("prep", build_preprocessor(numeric, categorical)),
                         ("clf", ML_MODELS[key][2]())])
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return CalibratedClassifierCV(pipeline, method="sigmoid", cv=folds, ensemble=False)
