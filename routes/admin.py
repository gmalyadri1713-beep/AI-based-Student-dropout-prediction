"""Admin dashboard and management of teachers, departments, courses and years."""
from flask import Blueprint, flash, redirect, render_template, request, url_for

from database import get_db
from ml.trainer import load_registry
from models import analytics
from models import student as students
from models import user as users
from routes.auth import lookups
from services import helpers as h

bp = Blueprint("admin", __name__, url_prefix="/admin")


@bp.get("/")
@h.admin_only
def dashboard():
    db = get_db()
    counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("teachers", "departments", "courses", "predictions")}
    return render_template("admin_dashboard.html", totals=analytics.totals(db), counts=counts,
                           registry=load_registry("institutional"), monthly=analytics.monthly(db),
                           departments=analytics.grouped(db, "department_code"),
                           high=students.search(db, risk="High", order="risk", per_page=6)["rows"],
                           interventions=analytics.interventions(db))


@bp.route("/teachers", methods=["GET", "POST"])
@h.admin_only
def teachers():
    db = get_db()
    if request.method == "POST":
        data = {"full_name": h.text("full_name", "Full name", limit=80), "email": h.email(),
                "department_id": h.row_id("department_id", "Department", "departments"),
                "designation": h.text("designation", "Designation", False, 60), "phone": h.phone("phone", "Phone")}
        teacher_id = request.form.get("id", "")
        if teacher_id:
            teacher_id = h.row_id("id", "Teacher", "teachers")
            db.execute("UPDATE teachers SET department_id=?, designation=?, phone=? WHERE id=?",
                       (data["department_id"], data["designation"], data["phone"], teacher_id))
            db.execute("UPDATE users SET full_name=?, email=?, is_active=? WHERE id=(SELECT user_id FROM teachers WHERE id=?)",
                       (data["full_name"], data["email"], h.flag("is_active"), teacher_id))
            if request.form.get("password"):
                user_id = db.execute("SELECT user_id FROM teachers WHERE id=?", (teacher_id,)).fetchone()[0]
                users.set_password(db, user_id, h.password())
        else:
            data["username"] = h.text("username", "Username", limit=30)
            data["employee_no"] = h.text("employee_no", "Employee number", limit=20).upper()
            users.create_teacher(db, data, h.password())
        db.commit()
        flash("Teacher saved.", "success")
        return redirect(url_for("admin.teachers"))
    return render_template("admin_teachers.html", teachers=users.teachers(db), **lookups(db))


@bp.post("/teachers/<int:teacher_id>/delete")
@h.admin_only
def delete_teacher(teacher_id):
    db = get_db()
    db.execute("DELETE FROM users WHERE id=(SELECT user_id FROM teachers WHERE id=?)", (teacher_id,))
    db.commit()
    flash("Teacher deleted. Assign a new mentor to the students of this teacher.", "success")
    return redirect(url_for("admin.teachers"))


@bp.route("/structure", methods=["GET", "POST"])
@h.admin_only
def structure():
    """Departments, courses and academic years."""
    db = get_db()
    if request.method == "POST":
        kind = h.choice("kind", "Record type", ("departments", "courses", "academic_years"))
        item = h.row_id("id", "Record", kind, required=False)
        if kind == "departments":
            values = (h.text("code", "Code", limit=10).upper(), h.text("name", "Name"))
            sql = ("UPDATE departments SET code=?, name=? WHERE id=?", "INSERT INTO departments (code,name) VALUES (?,?)")
        elif kind == "courses":
            values = (h.row_id("department_id", "Department", "departments"), h.text("code", "Code", limit=15).upper(),
                      h.text("name", "Name"), h.number("duration_years", "Duration", 1, 6, whole=True))
            sql = ("UPDATE courses SET department_id=?, code=?, name=?, duration_years=? WHERE id=?",
                   "INSERT INTO courses (department_id,code,name,duration_years) VALUES (?,?,?,?)")
        else:
            values = (h.text("label", "Label", limit=15), h.day("start_date", "Start date"), h.day("end_date", "End date"))
            if values[1] >= values[2]:
                raise h.FormError("The end date must be after the start date.")
            sql = ("UPDATE academic_years SET label=?, start_date=?, end_date=? WHERE id=?",
                   "INSERT INTO academic_years (label,start_date,end_date) VALUES (?,?,?)")
        if item:
            db.execute(sql[0], values + (item,))
        else:
            item = db.execute(sql[1], values).lastrowid
        if kind == "academic_years" and h.flag("is_current"):
            db.execute("UPDATE academic_years SET is_current = (id = ?)", (item,))
        db.commit()
        flash("Saved.", "success")
        return redirect(url_for("admin.structure") + "#" + kind)
    return render_template("admin_structure.html", counts={
        "departments": dict(db.execute("SELECT department_id, COUNT(*) FROM student_overview GROUP BY 1").fetchall()),
        "courses": dict(db.execute("SELECT course_id, COUNT(*) FROM students GROUP BY 1").fetchall()),
        "years": dict(db.execute("SELECT academic_year_id, COUNT(*) FROM students GROUP BY 1").fetchall())}, **lookups(db))


@bp.post("/structure/delete")
@h.admin_only
def delete_structure():
    kind = h.choice("kind", "Record type", ("departments", "courses", "academic_years"))
    db = get_db()
    db.execute(f"DELETE FROM {kind} WHERE id=?", (h.row_id("id", "Record", kind),))
    db.commit()
    flash("Deleted.", "success")
    return redirect(url_for("admin.structure") + "#" + kind)
