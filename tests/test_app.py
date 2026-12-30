"""Automated tests.   Run:  python -m pytest -q

The tests use a temporary database and a temporary model folder, so the
project's own data and trained models are not changed.
"""
import io
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
TEMP = tempfile.mkdtemp(prefix="retainedu_")
os.environ["RETAINEDU_DB"] = os.path.join(TEMP, "test.db")
os.environ["RETAINEDU_MODELS"] = TEMP
for part in ("ml", "deep_learning"):
    shutil.copytree(os.path.join(ROOT, part, "saved"), os.path.join(TEMP, part, "saved"))

from app import create_app                                      # noqa: E402
from database import init_db, session                           # noqa: E402
from datasets.generate_dataset import generate, with_missing    # noqa: E402
from ml import nlp, predictor                                   # noqa: E402
from ml.preprocessing import DatasetError, clean_uci, detect_schema, prepare, read_table  # noqa: E402
from ml.trainer import (ALL_KEYS, choose_thresholds, load_registry, model_path, outdated, rebuild,  # noqa: E402
                        save_registry, train_models)
from models import student as students                          # noqa: E402
from services import recommendation_service as reco             # noqa: E402
from services.seed_service import seed                          # noqa: E402


@pytest.fixture(scope="session")
def app():
    init_db()
    seed(120)
    yield create_app()
    shutil.rmtree(TEMP, ignore_errors=True)


class Browser:
    """Test client that signs in and adds the CSRF token by itself."""

    def __init__(self, app, name=None, password=None):
        self.client = app.test_client()
        self.token = re.search(r'name="csrf" value="(\w+)"', self.client.get("/login").text)[1]
        if name:
            reply = self.post("/login", username=name, password=password)
            assert reply.status_code == 302, reply.text
            self.token = re.search(r'name="csrf" value="(\w+)"', self.client.get("/account").text)[1]

    def get(self, url):
        return self.client.get(url)

    def post(self, url, follow=False, **data):
        return self.client.post(url, data={"csrf": self.token, **data}, follow_redirects=follow,
                                content_type="multipart/form-data", headers={"Referer": "http://localhost/account"})


@pytest.fixture
def admin(app):
    return Browser(app, "admin", "Admin@123")


@pytest.fixture
def teacher(app):
    return Browser(app, "teacher1", "Teacher@123")


def one(sql, *args):
    with session() as db:
        row = db.execute(sql, args).fetchone()
        return row[0] if row and len(row.keys()) == 1 else row


def uci_format_file(path, rows=700):
    """Made-up rows with the UCI column names, to test the UCI code path only."""
    r = np.random.default_rng(1)
    approved = r.integers(0, 8, rows)
    score = approved + 2 * r.integers(0, 2, rows) + r.normal(0, 1.5, rows)
    frame = pd.DataFrame({
        "Marital status": 1, "Application mode": r.choice([1, 17, 39], rows), "Application order": r.integers(0, 6, rows),
        "Course": r.choice([33, 171, 9238], rows), "Daytime/evening attendance\t": 1, "Previous qualification": 1,
        "Previous qualification (grade)": r.normal(130, 10, rows), "Nacionality": 1, "Mother's qualification": 1,
        "Father's qualification": 1, "Mother's occupation": 5, "Father's occupation": 5,
        "Admission grade": r.normal(126, 14, rows), "Debtor": r.integers(0, 2, rows),
        "Tuition fees up to date": r.integers(0, 2, rows), "Gender": 1, "Scholarship holder": r.integers(0, 2, rows),
        "Age at enrollment": r.integers(18, 40, rows), "Curricular units 1st sem (approved)": approved,
        "Curricular units 1st sem (grade)": r.normal(11, 3, rows), "Curricular units 2nd sem (approved)": approved,
        "Curricular units 2nd sem (grade)": r.normal(11, 3, rows), "GDP": 0.3,
        "Target": np.where(score < 3.5, "Dropout", np.where(score < 5, "Enrolled", "Graduate"))})
    frame.to_csv(path, sep=";", index=False)
    return frame


# ---------------------------------------------------------------- data and models

def test_generator_is_repeatable_and_in_range():
    a, b = generate(500, 3), generate(500, 3)
    pd.testing.assert_frame_equal(a, b)
    assert a["attendance_pct"].between(0, 100).all() and 0.1 < generate(4000)["dropout"].mean() < 0.35


def test_preprocessing_cleans_bad_values(tmp_path):
    frame = with_missing(generate(600, 5))
    frame.loc[0, "attendance_pct"] = 900
    frame["arrears"] = frame["arrears"].astype(object)
    frame.loc[1, "arrears"] = "two"
    frame.loc[2, "dropout"] = 7
    frame.to_csv(tmp_path / "x.csv", index=False)
    data = prepare(tmp_path / "x.csv")
    assert data["schema"] == "institutional" and data["rows"] == 599
    assert np.isnan(data["X"].loc[0, "attendance_pct"]) and np.isnan(data["X"].loc[1, "arrears"])
    assert "gender" not in data["X"].columns


@pytest.fixture(scope="session", autouse=True)
def ready_models():
    """Rebuild the copied models when this computer has other library versions."""
    keys = outdated("institutional")
    if keys:
        rebuild("institutional", keys)


def test_models_from_another_library_version_are_rebuilt():
    registry = load_registry("institutional")
    registry["models"]["logistic_regression"]["versions"] = {"scikit-learn": "0.1"}
    active = registry["active"]
    save_registry("institutional", registry)
    with open(model_path("institutional", "logistic_regression"), "wb") as fh:
        fh.write(b"not a model")
    with pytest.raises(predictor.ModelUnavailable):
        predictor.load_bundle("institutional", "logistic_regression")
    assert outdated("institutional") == ["logistic_regression"]
    rebuild("institutional", ["logistic_regression"])
    assert outdated("institutional") == [] and load_registry("institutional")["active"] == active
    assert predictor.load_bundle("institutional", "logistic_regression")["model"] is not None


def test_unknown_columns_are_refused(tmp_path):
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(DatasetError):
        detect_schema(read_table(tmp_path / "bad.csv"))


def test_uci_target_rules(tmp_path):
    raw = uci_format_file(tmp_path / "u.csv")
    frame = read_table(tmp_path / "u.csv")
    assert detect_schema(frame) == "uci"
    counts = raw["Target"].value_counts()
    excluded, retained = clean_uci(frame), clean_uci(frame, enrolled_policy="retain")
    assert len(excluded) == counts["Dropout"] + counts["Graduate"] and len(retained) == len(raw)
    assert excluded["dropout"].sum() == retained["dropout"].sum() == counts["Dropout"]
    stage = prepare(tmp_path / "u.csv", stage="first_semester")
    assert not any("2nd_sem" in c for c in stage["X"].columns)


def test_training_on_uci_format(tmp_path):
    uci_format_file(tmp_path / "u.csv")
    registry = train_models(str(tmp_path / "u.csv"), ["logistic_regression", "xgboost", "ann"])
    assert registry["schema"] == "uci" and len(registry["models"]) == 3
    rows = clean_uci(read_table(tmp_path / "u.csv"), False).head(4).to_dict("records")
    for key in registry["models"]:
        for result in predictor.predict(rows, "uci", key):
            assert 0 <= result["probability"] <= 1 and result["factors"]


def test_all_nine_models_are_saved_and_better_than_chance():
    registry = load_registry("institutional")
    assert set(registry["models"]) == set(ALL_KEYS)
    for item in registry["models"].values():
        assert item["metrics"]["roc_auc"] > 0.8 and item["metrics"]["ece"] < 0.06
        assert item["thresholds"]["medium"] < item["thresholds"]["high"]
    best = max(registry["models"], key=lambda k: registry["models"][k]["metrics"]["cv_auc"])
    assert registry["best"] == best


@pytest.mark.parametrize("key", ALL_KEYS)
def test_model_reacts_to_the_input(key):
    good = generate(300, 11).query("dropout == 0").iloc[0].to_dict()
    good.update(attendance_pct=95, current_marks=85, previous_marks=82, marks_change=3, internal_marks=86, arrears=0,
                pending_fee_pct=0, assignment_pct=95, participation=8.5, consecutive_absence=0, ontime_completion=92)
    poor = {**good, "attendance_pct": 48, "previous_marks": 50, "current_marks": 35, "marks_change": -15, "internal_marks": 35, "arrears": 6,
            "pending_fee_pct": 80, "assignment_pct": 40, "participation": 2, "consecutive_absence": 12, "ontime_completion": 25}
    low, high = predictor.predict([good, poor], key=key)
    assert low["probability"] < 0.25 < high["probability"] and high["risk_level"] == "High"
    assert any(f["impact"] > 0 for f in high["factors"])


def test_linear_shap_adds_up_to_the_model_score():
    bundle = predictor.load_bundle("institutional", "logistic_regression")
    rows = generate(5, 21)
    rows["marks_change"] = rows["current_marks"] - rows["previous_marks"]
    values, _ = predictor.shap_values(rows.to_dict("records"), bundle)
    pipe = bundle["model"].calibrated_classifiers_[0].estimator
    columns = bundle["numeric"]
    base = pipe.decision_function(bundle["background"][columns].astype(float)).mean()
    np.testing.assert_allclose(values.sum(1) + base, pipe.decision_function(rows[columns].astype(float)), atol=1e-6)


def test_fast_svm_matches_scikit_learn():
    bundle = predictor.load_bundle("institutional", "svm")
    rows = generate(20, 8)
    rows["marks_change"] = rows["current_marks"] - rows["previous_marks"]
    data = rows[bundle["numeric"]].astype(float)
    np.testing.assert_allclose(predictor._fast_proba(bundle, bundle["numeric"])(data.to_numpy()),
                               bundle["model"].predict_proba(data)[:, 1], atol=1e-6)


def test_thresholds_are_ordered():
    r = np.random.default_rng(0)
    y = r.integers(0, 2, 400)
    t = choose_thresholds(y, np.clip(y * .4 + r.random(400) * .6, 0, 1))
    assert 0 < t["medium"] < t["high"] < 1


def test_text_topics():
    assert nlp.classify("My family cannot pay the tuition fee and I need a scholarship")[0] == "Financial"
    assert nlp.classify("I was absent for many days because the bus is late")[0] == "Attendance"


def test_recommendations_follow_the_records():
    features = {"attendance_pct": 60, "pending_fee_pct": 70, "current_marks": 80, "arrears": 0}
    factors = [{"feature": "attendance_pct", "impact": 1.0}, {"feature": "pending_fee_pct", "impact": .5}]
    items = reco.build(features, {"risk_level": "High", "factors": factors})
    assert [i["category"] for i in items] == ["Attendance", "Financial"]
    assert items[0]["priority"] == "High" and "60%" in items[0]["evidence"]
    assert reco.build({"attendance_pct": 92}, {"risk_level": "Low", "factors": []}) == []


# ---------------------------------------------------------------- pages and access

STAFF = ["/students", "/attendance", "/academic-records", "/interventions", "/messages", "/predict", "/predictions",
         "/risk-analysis", "/analytics", "/reports/"]
ADMIN = ["/admin/", "/admin/teachers", "/admin/structure", "/admin/training", "/admin/models", "/admin/import", "/students/new"]


@pytest.mark.parametrize("url", ["/", "/login", "/register"])
def test_public_pages(app, url):
    assert app.test_client().get(url).status_code == 200


@pytest.mark.parametrize("url", STAFF + ADMIN)
def test_pages_need_a_login(app, url):
    reply = app.test_client().get(url)
    assert reply.status_code == 302 and "/login" in reply.location


@pytest.mark.parametrize("url", STAFF + ADMIN)
def test_admin_pages(admin, url):
    assert admin.get(url).status_code == 200


@pytest.mark.parametrize("key", ALL_KEYS)
def test_model_detail_pages(admin, key):
    assert admin.get(f"/admin/models?model={key}").status_code == 200


def test_teacher_pages_and_limits(teacher):
    assert teacher.get("/teacher/").status_code == 200
    assert all(teacher.get(u).status_code == 200 for u in STAFF)
    assert all(teacher.get(u).status_code == 403 for u in ADMIN)
    mine = one("SELECT s.id FROM students s JOIN teachers t ON t.id=s.mentor_id JOIN users u ON u.id=t.user_id WHERE u.username='teacher1' LIMIT 1")
    other = one("SELECT s.id FROM students s JOIN teachers t ON t.id=s.mentor_id JOIN users u ON u.id=t.user_id WHERE u.username='teacher3' LIMIT 1")
    assert teacher.get(f"/students/{mine}").status_code == 200
    assert teacher.get(f"/students/{other}").status_code == 404
    assert teacher.post(f"/predict/{other}").status_code == 404
    assert teacher.get(f"/reports/student/{other}.pdf").status_code == 404


def test_student_sees_only_own_pages(app):
    number = one("SELECT student_no FROM students LIMIT 1")
    me = Browser(app, number, "Student@123")
    page = me.get("/student/")
    assert page.status_code == 200 and "probability" not in page.text.lower()
    assert me.get("/student/profile").status_code == 200
    assert all(me.get(u).status_code == 403 for u in STAFF + ADMIN)
    assert me.post("/student/support", message="I cannot pay the tuition fee this month").status_code == 302
    assert one("SELECT topic FROM support_requests ORDER BY id DESC LIMIT 1") == "Financial"


def test_wrong_login_and_missing_csrf(app):
    guest = Browser(app)
    assert guest.post("/login", username="nobody", password="x").status_code == 401
    assert app.test_client().post("/login", data={"username": "admin", "password": "Admin@123"}).status_code == 400
    assert Browser(app).post("/login?next=//evil.example", username="admin", password="Admin@123").location == "/dashboard"


# ---------------------------------------------------------------- forms and records

def profile(**changes):
    data = dict(student_no="26TEST01", full_name="Test Student", email="test01@student.example", course_id=1,
                academic_year_id=1, year_of_study=2, age=19, gender="Female", family_income_band=2, admission_marks=70,
                password="Study2026", confirm="Study2026")
    return {**data, **changes}


def test_registration(app):
    guest = Browser(app)
    assert guest.post("/register", **profile(age=5)).status_code == 400
    assert guest.post("/register", **profile(password="short", confirm="short")).status_code == 400
    assert guest.post("/register", **profile(year_of_study=6)).status_code == 400
    assert guest.post("/register", **profile()).status_code == 302
    assert guest.get("/student/").status_code == 200
    assert Browser(app).post("/register", **profile()).status_code == 400
    assert one("SELECT mentor_id FROM students WHERE student_no='26TEST01'") is not None


def test_new_student_from_records_to_pdf(admin):
    admin.post("/students/new", **profile(student_no="26TEST02", email="test02@student.example"))
    sid = one("SELECT id FROM students WHERE student_no='26TEST02'")
    assert admin.get(f"/students/{sid}").status_code == 200
    assert "Add an academic record" in admin.post(f"/predict/{sid}", follow=True).text
    month = time.strftime("%Y-%m")
    assert "cannot be more than" in admin.post(f"/students/{sid}/attendance", follow=True, month=month, working_days=20, present_days=25, max_consecutive_absence=0).text
    admin.post(f"/students/{sid}/attendance", month=month, working_days=20, present_days=10, max_consecutive_absence=6)
    admin.post(f"/students/{sid}/academic", semester=3, internal_marks=40, practical_marks=45, semester_marks=38, assignment_pct=45, arrears=4)
    admin.post(f"/students/{sid}/fees", semester=3, total_fee=48000, paid_amount=8000)
    admin.post(f"/students/{sid}/engagement", month=month, lms_logins=5, library_visits=0, participation=2.5, ontime_completion=30, extracurricular=0)
    assert admin.post(f"/predict/{sid}").status_code == 302
    first = one("SELECT * FROM latest_predictions WHERE student_id=?", sid)
    assert first["risk_level"] == "High" and first["probability"] > 0.5
    assert one("SELECT COUNT(*) FROM intervention_recommendations WHERE student_id=? AND status='Pending review'", sid) >= 4

    item = one("SELECT id FROM intervention_recommendations WHERE student_id=? AND category='Financial'", sid)
    admin.post(f"/interventions/{item}", status="Approved", teacher_note="Scholarship form given")
    admin.post(f"/students/{sid}/counselling", session_date="2026-01-10", status="Completed", remarks="Needs help with fees and a scholarship")
    pdf = admin.get(f"/reports/student/{sid}.pdf")
    assert pdf.status_code == 200 and pdf.data.startswith(b"%PDF")

    # better records must lower the stored probability, and approved actions must stay
    admin.post(f"/students/{sid}/attendance", month=month, working_days=20, present_days=20, max_consecutive_absence=0)
    admin.post(f"/students/{sid}/academic", semester=3, internal_marks=85, practical_marks=85, semester_marks=82, assignment_pct=95, arrears=0)
    admin.post(f"/predict/{sid}")
    second = one("SELECT * FROM latest_predictions WHERE student_id=?", sid)
    assert second["probability"] < first["probability"] / 2
    assert one("SELECT status FROM intervention_recommendations WHERE id=?", item) == "Approved"
    assert one("SELECT COUNT(*) FROM predictions WHERE student_id=?", sid) == 2

    admin.post(f"/students/{sid}/delete")
    assert one("SELECT COUNT(*) FROM predictions WHERE student_id=?", sid) == 0
    assert one("SELECT COUNT(*) FROM users WHERE username='26TEST02'") == 0


def test_what_if_endpoint(admin):
    row = generate(1, 9).iloc[0].drop(["student_ref", "gender", "department", "dropout"]).to_dict()
    ok = admin.post("/api/simulate", **row)
    assert ok.status_code == 200 and {"probability", "risk_level", "factors", "recommendations"} <= set(ok.json)
    assert admin.post("/api/simulate", **{**row, "attendance_pct": 140}).status_code == 400
    assert admin.post("/api/simulate", **{**row, "current_marks": "nan"}).status_code == 400


def test_assess_all_and_class_attendance(teacher):
    before = one("SELECT COUNT(*) FROM predictions")
    assert teacher.post("/predict/all").status_code == 302
    assert one("SELECT COUNT(*) FROM predictions") > before
    mine = one("SELECT s.id FROM students s JOIN teachers t ON t.id=s.mentor_id JOIN users u ON u.id=t.user_id WHERE u.username='teacher1' LIMIT 1")
    teacher.post("/attendance", month="2025-01", working_days=20, **{f"present_{mine}": 15, f"run_{mine}": 2})
    assert one("SELECT absent_days FROM attendance WHERE student_id=? AND month='2025-01'", mine) == 5


def test_admin_lists(admin):
    admin.post("/admin/structure", kind="departments", code="BIO", name="Biotechnology")
    dept = one("SELECT id FROM departments WHERE code='BIO'")
    admin.post("/admin/structure", kind="courses", department_id=dept, code="BT-BIO", name="B.Tech Biotechnology", duration_years=4)
    assert "still used" in admin.post("/admin/structure/delete", follow=True, kind="departments", id=dept).text
    admin.post("/admin/structure", kind="academic_years", label="2030-31", start_date="2030-06-15", end_date="2031-05-15", is_current=1)
    assert one("SELECT COUNT(*) FROM academic_years WHERE is_current=1") == 1
    admin.post("/admin/teachers", employee_no="EMP900", username="newteacher", password="Teach2026", full_name="New Teacher",
               email="new@college.example", department_id=dept)
    tid = one("SELECT id FROM teachers WHERE employee_no='EMP900'")
    assert tid and admin.post(f"/admin/teachers/{tid}/delete").status_code == 302
    assert one("SELECT COUNT(*) FROM users WHERE username='newteacher'") == 0


def test_import_and_batch_scoring(admin):
    template = admin.get("/admin/import/template.csv").data
    page = admin.post("/admin/import", follow=True, password="Welcome2026", file=(io.BytesIO(template), "students.csv"))
    assert "2 students added" in page.text
    page = admin.post("/admin/import", follow=True, password="Welcome2026", file=(io.BytesIO(template), "students.csv"))
    assert "already exists" in page.text
    body = io.BytesIO(generate(30, 4).to_csv(index=False).encode())
    reply = admin.post("/admin/score", file=(body, "class.csv"))
    out = pd.read_csv(io.BytesIO(reply.data))
    assert len(out) == 30 and out["dropout_probability"].between(0, 1).all() and out["main_factors"].notna().all()
    assert "accepted" in admin.post("/admin/training/upload", follow=True, file=(io.BytesIO(b"x"), "virus.exe")).text


def test_training_from_the_web_page(admin):
    admin.post("/admin/training/start", dataset="Supplied/institutional_students.csv", models="logistic_regression",
               enrolled="exclude", stage="full")
    for _ in range(120):
        state = admin.get("/admin/training/status").json
        if state["finished"]:
            break
        time.sleep(0.5)
    assert state["finished"] and state["error"] is None
    assert one("SELECT COUNT(*) FROM model_performance WHERE model_key='logistic_regression'") >= 1


def test_summary_downloads(admin):
    assert admin.get("/reports/summary.pdf").data.startswith(b"%PDF")
    assert "dropout" not in admin.get("/reports/students.csv").text[:20] and admin.get("/reports/students.csv").status_code == 200


def test_database_rules(app):
    with session() as db:
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"users", "students", "teachers", "departments", "courses", "attendance", "academic_records", "fee_records",
                "student_engagement", "predictions", "intervention_recommendations", "counselling_records", "model_performance"} <= names
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    with pytest.raises(sqlite3.IntegrityError), session() as db:
        db.execute("INSERT INTO attendance (student_id,month,working_days,present_days) VALUES (99999,'2026-01',20,20)")
