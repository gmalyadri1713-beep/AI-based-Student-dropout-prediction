"""Predict stored students and keep the results."""
import json

from database import now
from ml import predictor
from models import student as students
from services import recommendation_service as reco


def predict_students(db, student_ids, user_id=None, as_of=None, created_at=None, recommend=True):
    """Predict many students in one batch. Returns (saved results, skipped)."""
    rows, kept, skipped = [], [], []
    for sid in student_ids:
        try:
            rows.append(students.features(db, sid, as_of))
            kept.append(sid)
        except students.IncompleteRecords as exc:
            skipped.append((sid, str(exc)))
    saved = []
    if rows:
        stamp = created_at or now()
        for sid, features, result in zip(kept, rows, predictor.predict(rows)):
            cur = db.execute(
                """INSERT INTO predictions (student_id,model_name,model_version,probability,risk_level,
                   features_json,factors_json,created_by,created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
                (sid, result["model"], result["model_version"], result["probability"], result["risk_level"],
                 json.dumps(features), json.dumps(result["factors"]), user_id, stamp))
            if recommend:
                reco.save(db, sid, cur.lastrowid, reco.build(features, result), stamp)
            saved.append({"id": cur.lastrowid, "student_id": sid, **result})
    return saved, skipped
