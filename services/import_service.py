"""Bulk student import and batch scoring of uploaded files."""
import re
from datetime import date

import pandas as pd
from werkzeug.security import generate_password_hash

from ml import predictor
from ml.preprocessing import DatasetError, clean_institutional, clean_uci, detect_schema, read_table
from models import student as students

IMPORT_COLUMNS = [
    "student_no", "full_name", "email", "course_code", "year_of_study", "age", "gender", "guardian_name",
    "guardian_phone", "first_generation", "family_income_band", "admission_marks", "semester",
    "previous_marks", "current_marks", "internal_marks", "practical_marks", "arrears", "assignment_pct",
    "working_days", "present_days", "consecutive_absence", "total_fee", "paid_amount", "scholarship",
    "financial_assistance", "lms_logins", "library_visits", "participation", "ontime_completion",
    "extracurricular"]
REQUIRED = ["student_no", "full_name", "email", "course_code", "year_of_study", "age"]


def import_students(db, path, password):
    """Add new students with their records. A bad row is reported and skipped."""
    frame = read_table(path)
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        raise DatasetError("Missing columns: " + ", ".join(missing))
    courses = {r["code"].upper(): r["id"] for r in db.execute("SELECT id, code FROM courses")}
    year = db.execute("SELECT id FROM academic_years WHERE is_current=1").fetchone()
    month = date.today().strftime("%Y-%m")
    hashed = generate_password_hash(password)
    added, errors = 0, []

    for number, row in enumerate(frame.to_dict("records"), start=2):
        def value(name, default=None, kind=float):
            raw = row.get(name)
            if raw is None or pd.isna(raw) or str(raw).strip() == "":
                return default
            return str(raw).strip() if kind is str else kind(float(raw))
        db.execute("SAVEPOINT row")
        try:
            code = (value("course_code", "", str)).upper()
            if code not in courses:
                raise ValueError(f"unknown course code '{code}'")
            for name in REQUIRED:
                if value(name, None, str) is None:
                    raise ValueError(f"{name} is empty")
            if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value("email", "", str)):
                raise ValueError("email is not valid")
            study_year = value("year_of_study", kind=int)
            sid = students.create(db, {
                "student_no": value("student_no", kind=str).upper(), "full_name": value("full_name", kind=str),
                "email": value("email", kind=str).lower(), "course_id": courses[code],
                "academic_year_id": year["id"] if year else None,
                "mentor_id": students.auto_mentor(db, courses[code]), "year_of_study": study_year,
                "age": value("age", kind=int), "gender": value("gender", None, str),
                "guardian_name": value("guardian_name", None, str),
                "guardian_phone": value("guardian_phone", None, str),
                "first_generation": value("first_generation", 0, int),
                "family_income_band": value("family_income_band", 2, int),
                "admission_marks": value("admission_marks")}, password_hash=hashed)
            semester = value("semester", 2 * study_year - 1, int)
            if value("previous_marks") is not None and semester > 1:
                db.execute("INSERT INTO academic_records (student_id,semester,semester_marks) VALUES (?,?,?)",
                           (sid, semester - 1, value("previous_marks")))
            if value("current_marks") is not None or value("internal_marks") is not None:
                db.execute("""INSERT INTO academic_records (student_id,semester,internal_marks,practical_marks,
                    semester_marks,assignment_pct,arrears) VALUES (?,?,?,?,?,?,?)""",
                           (sid, semester, value("internal_marks"), value("practical_marks"),
                            value("current_marks"), value("assignment_pct"), value("arrears", 0, int)))
            if value("working_days"):
                db.execute("""INSERT INTO attendance (student_id,month,working_days,present_days,
                    max_consecutive_absence) VALUES (?,?,?,?,?)""",
                           (sid, month, value("working_days", kind=int), value("present_days", 0, int),
                            value("consecutive_absence", 0, int)))
            if value("total_fee"):
                db.execute("""INSERT INTO fee_records (student_id,semester,total_fee,paid_amount,scholarship,
                    financial_assistance) VALUES (?,?,?,?,?,?)""",
                           (sid, semester, value("total_fee"), value("paid_amount", 0.0),
                            value("scholarship", 0, int), value("financial_assistance", 0, int)))
            if value("lms_logins") is not None:
                db.execute("""INSERT INTO student_engagement (student_id,month,lms_logins,library_visits,
                    participation,ontime_completion,extracurricular) VALUES (?,?,?,?,?,?,?)""",
                           (sid, month, value("lms_logins", 0, int), value("library_visits", 0, int),
                            value("participation", 0.0), value("ontime_completion", 0.0),
                            value("extracurricular", 0, int)))
            db.execute("RELEASE row")
            added += 1
        except Exception as exc:
            db.execute("ROLLBACK TO row")
            db.execute("RELEASE row")
            reason = str(exc)
            if "UNIQUE" in reason:
                reason = "student number or email already exists"
            elif "CHECK" in reason:
                reason = "a value is outside the allowed range (" + reason.split(": ")[-1][:80] + ")"
            errors.append(f"Row {number}: {reason}")
    return added, errors


def score_file(path):
    """Predict every row of a file in either dataset format."""
    frame = read_table(path)
    schema = detect_schema(frame)
    clean = clean_institutional(frame, False) if schema == "institutional" else clean_uci(frame, False)
    if len(clean) > 20000:
        raise DatasetError("Please upload at most 20,000 rows at a time.")
    results = predictor.predict(clean.to_dict("records"), schema, explain=len(clean) <= 2000, top=3)
    out = frame.copy()
    out["dropout_probability"] = [r["probability"] for r in results]
    out["risk_level"] = [r["risk_level"] for r in results]
    out["main_factors"] = ["; ".join(f"{f['label']} ({f['direction']} risk)" for f in r["factors"]) for r in results]
    return out, schema, results[0]["model"]


def safe_csv(frame):
    """CSV text in which no cell can start a spreadsheet formula."""
    def guard(value):
        return "'" + value if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r") else value
    return frame.map(guard).to_csv(index=False)
