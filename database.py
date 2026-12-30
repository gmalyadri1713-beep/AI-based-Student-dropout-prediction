"""SQLite connection helpers, schema and command-line setup.

    python database.py            create the tables if they do not exist
    python database.py --reset    rebuild the database with the sample records
"""
import argparse
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from config import Config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin','teacher','student')),
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS departments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL UNIQUE COLLATE NOCASE,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS courses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    department_id INTEGER NOT NULL REFERENCES departments(id) ON DELETE RESTRICT,
    code TEXT NOT NULL UNIQUE COLLATE NOCASE,
    name TEXT NOT NULL,
    duration_years INTEGER NOT NULL CHECK (duration_years BETWEEN 1 AND 6)
);
CREATE TABLE IF NOT EXISTS academic_years (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL UNIQUE,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    is_current INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS teachers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    department_id INTEGER NOT NULL REFERENCES departments(id) ON DELETE RESTRICT,
    employee_no TEXT NOT NULL UNIQUE COLLATE NOCASE,
    designation TEXT,
    phone TEXT
);
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    student_no TEXT NOT NULL UNIQUE COLLATE NOCASE,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE RESTRICT,
    academic_year_id INTEGER REFERENCES academic_years(id) ON DELETE SET NULL,
    mentor_id INTEGER REFERENCES teachers(id) ON DELETE SET NULL,
    year_of_study INTEGER NOT NULL CHECK (year_of_study BETWEEN 1 AND 6),
    age INTEGER NOT NULL CHECK (age BETWEEN 16 AND 60),
    gender TEXT,
    phone TEXT,
    guardian_name TEXT,
    guardian_phone TEXT,
    first_generation INTEGER NOT NULL DEFAULT 0 CHECK (first_generation IN (0,1)),
    family_income_band INTEGER NOT NULL DEFAULT 2 CHECK (family_income_band BETWEEN 1 AND 4),
    admission_marks REAL CHECK (admission_marks BETWEEN 0 AND 100)
);
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    month TEXT NOT NULL,
    working_days INTEGER NOT NULL CHECK (working_days BETWEEN 1 AND 31),
    present_days INTEGER NOT NULL CHECK (present_days >= 0),
    absent_days INTEGER GENERATED ALWAYS AS (working_days - present_days) VIRTUAL,
    max_consecutive_absence INTEGER NOT NULL DEFAULT 0,
    UNIQUE (student_id, month),
    CHECK (present_days <= working_days),
    CHECK (max_consecutive_absence BETWEEN 0 AND working_days - present_days)
);
CREATE TABLE IF NOT EXISTS academic_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 12),
    internal_marks REAL CHECK (internal_marks BETWEEN 0 AND 100),
    practical_marks REAL CHECK (practical_marks BETWEEN 0 AND 100),
    semester_marks REAL CHECK (semester_marks BETWEEN 0 AND 100),
    assignment_pct REAL CHECK (assignment_pct BETWEEN 0 AND 100),
    arrears INTEGER NOT NULL DEFAULT 0 CHECK (arrears BETWEEN 0 AND 20),
    updated_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    UNIQUE (student_id, semester)
);
CREATE TABLE IF NOT EXISTS fee_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 12),
    total_fee REAL NOT NULL CHECK (total_fee > 0),
    paid_amount REAL NOT NULL DEFAULT 0 CHECK (paid_amount >= 0),
    scholarship INTEGER NOT NULL DEFAULT 0 CHECK (scholarship IN (0,1)),
    financial_assistance INTEGER NOT NULL DEFAULT 0 CHECK (financial_assistance IN (0,1)),
    due_date TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now','localtime')),
    UNIQUE (student_id, semester),
    CHECK (paid_amount <= total_fee)
);
CREATE TABLE IF NOT EXISTS student_engagement (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    month TEXT NOT NULL,
    lms_logins INTEGER NOT NULL DEFAULT 0 CHECK (lms_logins BETWEEN 0 AND 200),
    library_visits INTEGER NOT NULL DEFAULT 0 CHECK (library_visits BETWEEN 0 AND 60),
    participation REAL NOT NULL DEFAULT 0 CHECK (participation BETWEEN 0 AND 10),
    ontime_completion REAL NOT NULL DEFAULT 0 CHECK (ontime_completion BETWEEN 0 AND 100),
    extracurricular INTEGER NOT NULL DEFAULT 0 CHECK (extracurricular BETWEEN 0 AND 10),
    UNIQUE (student_id, month)
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    probability REAL NOT NULL CHECK (probability BETWEEN 0 AND 1),
    risk_level TEXT NOT NULL CHECK (risk_level IN ('Low','Medium','High')),
    features_json TEXT NOT NULL,
    factors_json TEXT NOT NULL,
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS intervention_recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    prediction_id INTEGER REFERENCES predictions(id) ON DELETE SET NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    evidence TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('High','Medium','Low')),
    status TEXT NOT NULL DEFAULT 'Pending review'
        CHECK (status IN ('Pending review','Approved','In progress','Completed','Dismissed')),
    teacher_note TEXT,
    reviewed_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    reviewed_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS counselling_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    counsellor_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    session_date TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('Scheduled','In progress','Completed','No response')),
    remarks TEXT NOT NULL,
    topic TEXT,
    topic_confidence REAL,
    next_followup TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS support_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    message TEXT NOT NULL,
    topic TEXT,
    topic_confidence REAL,
    status TEXT NOT NULL DEFAULT 'Open' CHECK (status IN ('Open','Answered')),
    reply TEXT,
    replied_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS model_performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    dataset_file TEXT NOT NULL,
    model_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    family TEXT NOT NULL CHECK (family IN ('ML','DL')),
    accuracy REAL, precision_score REAL, recall_score REAL, f1_score REAL,
    roc_auc REAL, pr_auc REAL, brier REAL, cv_auc REAL,
    confusion_json TEXT,
    trained_at TEXT NOT NULL,
    UNIQUE (dataset, model_key, trained_at)
);
CREATE INDEX IF NOT EXISTS idx_students_mentor ON students(mentor_id);
CREATE INDEX IF NOT EXISTS idx_predictions_student ON predictions(student_id, created_at);
CREATE INDEX IF NOT EXISTS idx_reco_student ON intervention_recommendations(student_id, status);
CREATE INDEX IF NOT EXISTS idx_counselling_student ON counselling_records(student_id);
CREATE VIEW IF NOT EXISTS latest_predictions AS
    SELECT p.* FROM predictions p
    WHERE p.id = (SELECT q.id FROM predictions q WHERE q.student_id = p.student_id
                  ORDER BY q.created_at DESC, q.id DESC LIMIT 1);
CREATE VIEW IF NOT EXISTS student_overview AS
    SELECT s.*, u.full_name, u.email, u.is_active, c.name AS course_name, c.code AS course_code,
           d.id AS department_id, d.code AS department_code, d.name AS department_name,
           y.label AS academic_year, mu.full_name AS mentor_name,
           lp.probability, lp.risk_level, lp.created_at AS predicted_at, lp.id AS prediction_id,
           (SELECT ROUND(100.0 * SUM(a.present_days) / SUM(a.working_days), 1)
              FROM attendance a WHERE a.student_id = s.id) AS attendance_pct,
           (SELECT r.semester_marks FROM academic_records r WHERE r.student_id = s.id
              ORDER BY r.semester DESC LIMIT 1) AS current_marks,
           (SELECT r.arrears FROM academic_records r WHERE r.student_id = s.id
              ORDER BY r.semester DESC LIMIT 1) AS arrears
    FROM students s
    JOIN users u ON u.id = s.user_id
    JOIN courses c ON c.id = s.course_id
    JOIN departments d ON d.id = c.department_id
    LEFT JOIN academic_years y ON y.id = s.academic_year_id
    LEFT JOIN teachers t ON t.id = s.mentor_id
    LEFT JOIN users mu ON mu.id = t.user_id
    LEFT JOIN latest_predictions lp ON lp.student_id = s.id;
"""


def connect():
    db = sqlite3.connect(Config.DATABASE, timeout=20)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    return db


def get_db():
    """One connection per request."""
    from flask import g
    if "db" not in g:
        g.db = connect()
    return g.db


def close_db(_error=None):
    from flask import g
    db = g.pop("db", None)
    if db is not None:
        db.close()


@contextmanager
def session():
    """Connection for scripts and background threads."""
    db = connect()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_db():
    with session() as db:
        db.executescript(SCHEMA)


def sync_model_performance(registry):
    """Copy evaluation results from the model registry into the database."""
    if not registry:
        return
    with session() as db:
        for key, item in registry["models"].items():
            m = item["metrics"]
            db.execute(
                """INSERT OR IGNORE INTO model_performance
                   (dataset, dataset_file, model_key, model_name, family, accuracy, precision_score,
                    recall_score, f1_score, roc_auc, pr_auc, brier, cv_auc, confusion_json, trained_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (registry["schema"], registry["dataset"]["file"], key, item["label"], item["family"],
                 m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"], m["pr_auc"],
                 m["brier"], m["cv_auc"], json.dumps(m["confusion"]), item["trained_at"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="delete all data and load the sample records")
    if parser.parse_args().reset:
        if os.path.exists(Config.DATABASE):
            os.remove(Config.DATABASE)
        init_db()
        from services.seed_service import seed
        seed()
    else:
        init_db()
    print("Database ready:", Config.DATABASE)
