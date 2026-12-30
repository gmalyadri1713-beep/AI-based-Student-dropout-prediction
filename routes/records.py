"""Student information, attendance, academic, fee and engagement records, follow-up work."""
import calendar
from datetime import date

from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for

from database import get_db, now
from ml import nlp
from models import student as students
from models import user as users
from routes.auth import lookups, profile_form
from services import helpers as h
from services.recommendation_service import indicators

bp = Blueprint("records", __name__)
STATUSES = ("Pending review", "Approved", "In progress", "Completed", "Dismissed")
SESSION_STATUSES = ("Scheduled", "In progress", "Completed", "No response")


def _to_student(student_id, tab):
    return redirect(url_for("records.view", student_id=student_id) + "#" + tab)


@bp.get("/students")
@h.staff
def index():
    db = get_db()
    filters = {k: request.args.get(k, "").strip() for k in ("q", "department", "risk", "year")}
    return render_template("students.html", result=students.search(db, h.scope(), page=h.page_arg(), **filters),
                           filters=filters, **lookups(db))


@bp.get("/students/<int:student_id>")
@h.staff
def view(student_id):
    row, db = h.student_or_404(student_id), get_db()
    history = students.history(db, student_id)
    try:
        features, problem = students.features(db, student_id), None
    except students.IncompleteRecords as exc:
        features, problem = None, str(exc)
    semester = history["academic"][-1]["semester"] if history["academic"] else 2 * row["year_of_study"] - 1
    return render_template("student_view.html", s=row, h=history, problem=problem, bands=students.INCOME_BANDS,
                           flags=indicators(features) if features else [], statuses=STATUSES, semester=semester,
                           session_statuses=SESSION_STATUSES, today=date.today().isoformat(),
                           this_month=date.today().strftime("%Y-%m"))


@bp.route("/students/new", methods=["GET", "POST"])
@h.admin_only
def new():
    db = get_db()
    if request.method == "POST":
        try:
            data = profile_form()
            data["student_no"] = h.text("student_no", "Student ID", limit=20).upper()
            data["mentor_id"] = h.row_id("mentor_id", "Mentor", "teachers", required=False) \
                or students.auto_mentor(db, data["course_id"])
            if db.execute("SELECT 1 FROM users WHERE username=? OR email=?",
                          (data["student_no"], data["email"])).fetchone():
                raise h.FormError("That student ID or email is already registered.")
            student_id = students.create(db, data, h.password())
            db.commit()
        except h.FormError as exc:
            flash(str(exc), "danger")
            return render_template("student_form.html", s=None, form=request.form,
                                   teachers=users.teachers(db), **lookups(db)), 400
        flash("Student added.", "success")
        return redirect(url_for("records.view", student_id=student_id))
    return render_template("student_form.html", s=None, form={}, teachers=users.teachers(db), **lookups(db))


@bp.route("/students/<int:student_id>/edit", methods=["GET", "POST"])
@h.admin_only
def edit(student_id):
    row, db = h.student_or_404(student_id), get_db()
    if request.method == "POST":
        data = profile_form()
        data["mentor_id"] = h.row_id("mentor_id", "Mentor", "teachers", required=False)
        students.update(db, student_id, data)
        db.commit()
        flash("Student saved.", "success")
        return redirect(url_for("records.view", student_id=student_id))
    return render_template("student_form.html", s=row, form=dict(row), teachers=users.teachers(db), **lookups(db))


@bp.post("/students/<int:student_id>/delete")
@h.admin_only
def delete(student_id):
    row, db = h.student_or_404(student_id), get_db()
    db.execute("DELETE FROM users WHERE id=?", (row["user_id"],))   # records follow by cascade
    db.commit()
    flash(f"{row['full_name']} was deleted.", "success")
    return redirect(url_for("records.index"))


# ---- records of one student ------------------------------------------------------

def save_attendance(db, student_id, month, working, present, run):
    if present > working:
        raise h.FormError("Present days cannot be more than working days.")
    if run > working - present:
        raise h.FormError("Consecutive absence cannot be more than the absent days.")
    if working > calendar.monthrange(int(month[:4]), int(month[5:]))[1]:
        raise h.FormError("Working days are more than the days in that month.")
    db.execute("""INSERT INTO attendance (student_id,month,working_days,present_days,max_consecutive_absence)
        VALUES (?,?,?,?,?) ON CONFLICT(student_id,month) DO UPDATE SET working_days=excluded.working_days,
        present_days=excluded.present_days, max_consecutive_absence=excluded.max_consecutive_absence""",
               (student_id, month, working, present, run))


@bp.post("/students/<int:student_id>/attendance")
@h.staff
def add_attendance(student_id):
    h.student_or_404(student_id)
    db = get_db()
    save_attendance(db, student_id, h.month(), h.number("working_days", "Working days", 1, 31, whole=True),
                    h.number("present_days", "Present days", 0, 31, whole=True),
                    h.number("max_consecutive_absence", "Consecutive absence", 0, 31, whole=True))
    db.commit()
    flash("Attendance saved.", "success")
    return _to_student(student_id, "attendance")


@bp.post("/students/<int:student_id>/academic")
@h.staff
def add_academic(student_id):
    h.student_or_404(student_id)
    db = get_db()
    db.execute("""INSERT INTO academic_records (student_id,semester,internal_marks,practical_marks,semester_marks,
        assignment_pct,arrears,updated_at) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(student_id,semester) DO UPDATE SET
        internal_marks=excluded.internal_marks, practical_marks=excluded.practical_marks,
        semester_marks=excluded.semester_marks, assignment_pct=excluded.assignment_pct,
        arrears=excluded.arrears, updated_at=excluded.updated_at""",
               (student_id, h.number("semester", "Semester", 1, 12, whole=True),
                h.number("internal_marks", "Internal marks", 0, 100, False),
                h.number("practical_marks", "Practical marks", 0, 100, False),
                h.number("semester_marks", "Semester marks", 0, 100, False),
                h.number("assignment_pct", "Assignment submission", 0, 100, False),
                h.number("arrears", "Arrears", 0, 20, whole=True), now()))
    db.commit()
    flash("Academic record saved.", "success")
    return _to_student(student_id, "academic")


@bp.post("/students/<int:student_id>/fees")
@h.staff
def add_fee(student_id):
    h.student_or_404(student_id)
    total = h.number("total_fee", "Total fee", 1, 5000000)
    paid = h.number("paid_amount", "Paid amount", 0, 5000000)
    if paid > total:
        raise h.FormError("The paid amount cannot be more than the total fee.")
    db = get_db()
    db.execute("""INSERT INTO fee_records (student_id,semester,total_fee,paid_amount,scholarship,
        financial_assistance,due_date,updated_at) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(student_id,semester) DO UPDATE SET
        total_fee=excluded.total_fee, paid_amount=excluded.paid_amount, scholarship=excluded.scholarship,
        financial_assistance=excluded.financial_assistance, due_date=excluded.due_date, updated_at=excluded.updated_at""",
               (student_id, h.number("semester", "Semester", 1, 12, whole=True), total, paid, h.flag("scholarship"),
                h.flag("financial_assistance"), h.day("due_date", "Due date", False), now()))
    db.commit()
    flash("Fee record saved.", "success")
    return _to_student(student_id, "fees")


@bp.post("/students/<int:student_id>/engagement")
@h.staff
def add_engagement(student_id):
    h.student_or_404(student_id)
    db = get_db()
    db.execute("""INSERT INTO student_engagement (student_id,month,lms_logins,library_visits,participation,
        ontime_completion,extracurricular) VALUES (?,?,?,?,?,?,?) ON CONFLICT(student_id,month) DO UPDATE SET
        lms_logins=excluded.lms_logins, library_visits=excluded.library_visits, participation=excluded.participation,
        ontime_completion=excluded.ontime_completion, extracurricular=excluded.extracurricular""",
               (student_id, h.month(), h.number("lms_logins", "LMS logins", 0, 200, whole=True),
                h.number("library_visits", "Library visits", 0, 60, whole=True),
                h.number("participation", "Participation", 0, 10),
                h.number("ontime_completion", "On-time completion", 0, 100),
                h.number("extracurricular", "Activities", 0, 10, whole=True)))
    db.commit()
    flash("Engagement record saved.", "success")
    return _to_student(student_id, "engagement")


@bp.post("/students/<int:student_id>/counselling")
@h.staff
def add_counselling(student_id):
    h.student_or_404(student_id)
    remarks = h.text("remarks", "Remarks", limit=1000)
    topic, confidence = nlp.classify(remarks)
    db = get_db()
    db.execute("""INSERT INTO counselling_records (student_id,counsellor_id,session_date,status,remarks,topic,
        topic_confidence,next_followup) VALUES (?,?,?,?,?,?,?,?)""",
               (student_id, g.user["id"], h.day("session_date", "Session date"),
                h.choice("status", "Status", SESSION_STATUSES), remarks, topic, confidence,
                h.day("next_followup", "Next follow-up", False)))
    db.commit()
    flash("Follow-up remark saved.", "success")
    return _to_student(student_id, "support")


# ---- class-wide pages ------------------------------------------------------------

@bp.route("/attendance", methods=["GET", "POST"])
@h.staff
def attendance():
    db = get_db()
    if request.method == "POST":
        month = h.month()
        working = h.number("working_days", "Working days", 1, 31, whole=True)
        saved = 0
        for key in request.form:
            if not key.startswith("present_") or not key[8:].isdigit() or not request.form[key].strip():
                continue
            sid = int(key[8:])
            row = h.student_or_404(sid)
            present = h.number(key, f"Present days of {row['full_name']}", 0, working, whole=True)
            run = h.number(f"run_{sid}", f"Consecutive absence of {row['full_name']}", 0, 31, False, True)
            save_attendance(db, sid, month, working, present, run if run is not None else 0)
            saved += 1
        db.commit()
        flash(f"Attendance saved for {saved} students.", "success")
        return redirect(url_for("records.attendance", month=month, department=request.form.get("department", ""),
                                page=request.form.get("page", 1)))
    month = request.args.get("month") or date.today().strftime("%Y-%m")
    department = request.args.get("department", "")
    result = students.search(db, h.scope(), department=department, page=h.page_arg(), per_page=25)
    marks = ",".join("?" * len(result["rows"])) or "NULL"
    saved = {r["student_id"]: r for r in db.execute(
        f"SELECT * FROM attendance WHERE month=? AND student_id IN ({marks})",
        [month] + [r["id"] for r in result["rows"]])}
    default = max((r["working_days"] for r in saved.values()), default=20)
    return render_template("attendance.html", month=month, result=result, saved=saved, working=default,
                           filters={"month": month, "department": department}, **lookups(db))


@bp.get("/academic-records")
@h.staff
def academic():
    db = get_db()
    q, department = request.args.get("q", "").strip(), request.args.get("department", "")
    semester = request.args.get("semester", type=int)
    where, params = ["1=1"], []
    if h.scope() is not None:
        where.append("o.mentor_id=?")
        params.append(h.scope())
    if q:
        where.append("(o.full_name LIKE ? OR o.student_no LIKE ?)")
        params += [f"%{q}%"] * 2
    if department:
        where.append("o.department_code=?")
        params.append(department)
    if semester:
        where.append("r.semester=?")
        params.append(semester)
    clause = " AND ".join(where)
    base = f"FROM academic_records r JOIN student_overview o ON o.id=r.student_id WHERE {clause}"
    total = db.execute(f"SELECT COUNT(*) {base}", params).fetchone()[0]
    pages = max(1, -(-total // 25))
    page = min(h.page_arg(), pages)
    rows = db.execute(f"""SELECT r.*, o.full_name, o.student_no, o.department_code, o.risk_level {base}
        ORDER BY o.full_name, r.semester DESC LIMIT 25 OFFSET ?""", params + [(page - 1) * 25]).fetchall()
    return render_template("academic.html", result={"rows": rows, "total": total, "page": page, "pages": pages},
                           filters={"q": q, "department": department, "semester": semester or ""}, **lookups(db))


@bp.get("/interventions")
@h.staff
def interventions():
    db = get_db()
    status, category = request.args.get("status", "Pending review"), request.args.get("category", "")
    where, params = ["1=1"], []
    if h.scope() is not None:
        where.append("o.mentor_id=?")
        params.append(h.scope())
    if status:
        where.append("r.status=?")
        params.append(status)
    if category:
        where.append("r.category=?")
        params.append(category)
    base = "FROM intervention_recommendations r JOIN student_overview o ON o.id=r.student_id WHERE " + " AND ".join(where)
    total = db.execute(f"SELECT COUNT(*) {base}", params).fetchone()[0]
    pages = max(1, -(-total // 15))
    page = min(h.page_arg(), pages)
    rows = db.execute(f"""SELECT r.*, o.full_name, o.student_no, o.department_code, o.risk_level, o.probability {base}
        ORDER BY CASE r.priority WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END, o.probability DESC, r.id
        LIMIT 15 OFFSET ?""", params + [(page - 1) * 15]).fetchall()
    categories = [r[0] for r in db.execute("SELECT DISTINCT category FROM intervention_recommendations ORDER BY 1")]
    from models import analytics
    return render_template("interventions.html", result={"rows": rows, "total": total, "page": page, "pages": pages},
                           statuses=STATUSES, categories=categories, counts=analytics.interventions(db, h.scope()),
                           filters={"status": status, "category": category})


@bp.post("/interventions/<int:item_id>")
@h.staff
def update_intervention(item_id):
    db = get_db()
    row = db.execute("SELECT * FROM intervention_recommendations WHERE id=?", (item_id,)).fetchone()
    if row is None:
        abort(404)
    h.student_or_404(row["student_id"])
    note = h.text("teacher_note", "Note", False, 500)
    db.execute("""UPDATE intervention_recommendations SET status=?, teacher_note=COALESCE(?,teacher_note),
                  reviewed_by=?, reviewed_at=? WHERE id=?""",
               (h.choice("status", "Status", STATUSES), note, g.user["id"], now(), item_id))
    db.commit()
    flash("Recommendation updated.", "success")
    if request.form.get("from") == "student":
        return _to_student(row["student_id"], "support")
    return redirect(url_for("records.interventions", status=request.form.get("view", "Pending review")))


@bp.route("/messages", methods=["GET", "POST"])
@h.staff
def messages():
    db = get_db()
    if request.method == "POST":
        row = db.execute("SELECT * FROM support_requests WHERE id=?",
                         (h.row_id("id", "Message", "support_requests"),)).fetchone()
        h.student_or_404(row["student_id"])
        db.execute("UPDATE support_requests SET reply=?, status='Answered', replied_by=? WHERE id=?",
                   (h.text("reply", "Reply", limit=600), g.user["id"], row["id"]))
        db.commit()
        flash("Reply sent.", "success")
        return redirect(url_for("records.messages"))
    clause, params = ("", []) if h.scope() is None else (" WHERE o.mentor_id=?", [h.scope()])
    rows = db.execute(f"""SELECT r.*, o.full_name, o.student_no, o.department_code FROM support_requests r
        JOIN student_overview o ON o.id=r.student_id{clause} ORDER BY r.status DESC, r.id DESC LIMIT 100""", params).fetchall()
    return render_template("messages.html", rows=rows)
