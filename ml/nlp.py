"""NLP: find the topic of a counselling remark or a student's message.

TF-IDF (words + character n-grams) plus counts from a small topic word list,
classified with Logistic Regression.
    python -m ml.nlp        train and show cross-validated results
"""
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer

from ml.trainer import ROOT, SAVE_ROOT

LEXICON = {
    "Academic": "mark score exam test subject syllabus arrear backlog fail remedial grade concept paper tutor lecture study internal understand doubt",
    "Attendance": "attend absent absence leave bus late miss travel hour class return train distance shortage regular",
    "Financial": "fee money pay paid scholarship loan income afford job instalment due concession bank cost salary fund rupee",
    "Personal and wellbeing": "stress anxious worry family lonely home sick health friend sleep feel mother father hostel pressure emotional ill hospital sad",
    "Engagement": "interest motivat bored assignment submit portal club activity participat library career phone course goal group event",
    "Progress": "improve good better progress complete clear pass thank confident well excellent increase help approve happy success",
}


def lexicon_counts(texts):
    """Share of word-list hits per topic (prefix match, so 'fees' matches 'fee')."""
    rows = []
    for text in texts:
        words = re.findall(r"[a-z]+", str(text).lower())
        hits = [sum(w.startswith(k) for w in words for k in keys.split()) for keys in LEXICON.values()]
        rows.append([h / max(sum(hits), 1) for h in hits])
    return np.array(rows)


DATA = os.path.join(ROOT, "datasets", "counselling_notes.csv")
_model = None


def _path(name):
    folder = os.path.join(SAVE_ROOT, "ml", "saved", "nlp")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


def train():
    global _model
    notes = pd.read_csv(DATA)
    model = make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=None),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
                   FunctionTransformer(lexicon_counts)),
        LogisticRegression(C=8, max_iter=2000))
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    guess = cross_val_predict(model, notes["text"], notes["topic"], cv=folds)
    result = {"notes": len(notes), "topics": int(notes["topic"].nunique()),
              "accuracy": round(accuracy_score(notes["topic"], guess), 4),
              "macro_f1": round(f1_score(notes["topic"], guess, average="macro"), 4)}
    _model = model.fit(notes["text"], notes["topic"])
    joblib.dump(_model, _path("topic_model.joblib"), compress=3)
    with open(_path("metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return result


def metrics():
    try:
        with open(_path("metrics.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def classify(text):
    """Return (topic, confidence); 'General' when no topic is clear."""
    global _model
    if _model is None:
        try:
            _model = joblib.load(_path("topic_model.joblib"))
            _model.predict_proba(["check"])   # fails here if saved with another library version
        except Exception:
            train()
    scores = _model.predict_proba([text])[0]
    best = int(scores.argmax())
    confidence = round(float(scores[best]), 3)
    return (str(_model.classes_[best]) if confidence >= 0.30 else "General"), confidence


if __name__ == "__main__":
    from ml import nlp   # import by module name so the saved model can be loaded by the app
    print(nlp.train())
