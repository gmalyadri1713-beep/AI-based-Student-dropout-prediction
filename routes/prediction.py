"""Dropout prediction, results, risk analysis (early warning) and analytics."""
from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for

from database import get_db
from ml import predictor
from ml.schemas import BINARY, DERIVED, INSTITUTIONAL_FEATURES
from ml.trainer import load_registry
from models import analytics
from models import student as students
from routes.auth import lookups
from services import helpers as h
from services import prediction_service
from services.recommendation_service import build, indicators

bp = Blueprint("prediction", __name__)


@bp.get("/predict")
@h.staff
def predict():
    db = get_db()
    registry = load_registry("institutional")
    everyone = students.search(db, h.scope(), per_page=100000)["rows"]
    chosen = request.args.get("student", type=int)
    row, features, problem = None, {}, None
    if chosen:
        row = h.student_or_404(chosen)
        try:
            features = students.features(db, chosen)
        except students.IncompleteRecords as exc:
            problem = str(exc)
    fields = {}
    for name, spec in INSTITUTIONAL_FEATURES.items():
        if name not in DERIVED:
            fields.setdefault(spec[4], []).append((name, spec))
    return render_template("predict.html", registry=registry, everyone=everyone, s=row, features=features,
                           problem=problem, fields=fields, binary=BINARY)


@bp.post("/api/simulate")
@h.staff
def simulate():
    """Predict the typed values without saving anything (what-if)."""
    try:
        values = {name: h.number(name, spec[0], spec[1], spec[2], name in ("attendance_pct", "current_marks", "previous_marks"))
                  for name, spec in INSTITUTIONAL_FEATURES.items() if name not in DERIVED}
    except h.FormError as exc:
        return {"error": str(exc)}, 400
    values["marks_change"] = round(values["current_marks"] - values["previous_marks"], 1)
    result = predictor.predict([values], key=request.form.get("model") or None)[0]
    result["recommendations"] = build(values, result)
    result["indicators"] = indicators(values)
    return result


@bp.post("/predict/<int:student_id>")
@h.staff
def predict_one(student_id):
    h.student_or_404(student_id)
    db = get_db()
    saved, skipped = prediction_service.predict_students(db, [student_id], g.user["id"])
    db.commit()
    if skipped:
        flash(skipped[0][1], "danger")
        return redirect(url_for("records.view", student_id=student_id))
    flash("Prediction saved.", "success")
    return redirect(url_for("prediction.result", prediction_id=saved[0]["id"]))


@bp.post("/predict/all")
@h.staff
def predict_all():
    db = get_db()
    saved, skipped = prediction_service.predict_students(db, students.ids(db, h.scope()), g.user["id"])
    db.commit()
    flash(f"{len(saved)} students assessed." + (f" {len(skipped)} skipped because records are missing." if skipped else ""), "success")
    return redirect(url_for("prediction.results"))


@bp.get("/predictions")
@h.staff
def results():
    db = get_db()
    filters = {k: request.args.get(k, "").strip() for k in ("q", "department", "risk", "year")}
    return render_template("predictions.html", filters=filters, totals=analytics.totals(db, h.scope()),
                           result=students.search(db, h.scope(), page=h.page_arg(), order="risk", **filters),
                           registry=load_registry("institutional"), **lookups(db))


@bp.get("/predictions/<int:prediction_id>")
@h.staff
def result(prediction_id):
    db = get_db()
    row = db.execute("SELECT * FROM predictions WHERE id=?", (prediction_id,)).fetchone()
    if row is None:
        abort(404)
    student = h.student_or_404(row["student_id"])
    items = db.execute("""SELECT * FROM intervention_recommendations WHERE student_id=? AND status<>'Dismissed'
        ORDER BY CASE priority WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END""", (student["id"],)).fetchall()
    return render_template("prediction_result.html", p=row, s=student, items=items)


@bp.get("/risk-analysis")
@h.staff
def risk():
    db, mine = get_db(), h.scope()
    warning = []
    for level in ("High", "Medium"):
        for row in students.search(db, mine, risk=level, order="risk", per_page=60 if level == "High" else 40)["rows"]:
            warning.append((row, indicators(students.features(db, row["id"]))))
    return render_template("risk.html", warning=warning, changes=analytics.changes(db, mine, 10),
                           factors=analytics.top_factors(db, mine), totals=analytics.totals(db, mine))


@bp.get("/analytics")
@h.staff
def charts():
    db, mine = get_db(), h.scope()
    registry = load_registry("institutional")
    models = [{"label": m["label"], **{k: m["metrics"][k] for k in ("accuracy", "f1", "roc_auc")}}
              for m in registry["models"].values()] if registry else []
    return render_template("analytics.html", totals=analytics.totals(db, mine),
                           departments=analytics.grouped(db, "department_code", mine),
                           years=analytics.grouped(db, "year_of_study", mine),
                           attendance=analytics.scatter(db, "attendance_pct", mine),
                           marks=analytics.scatter(db, "current_marks", mine),
                           monthly=analytics.monthly(db, mine), semesters=analytics.semester_risk(db, mine),
                           factors=analytics.top_factors(db, mine), models=models)
