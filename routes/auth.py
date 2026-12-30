"""Registration, login, logout and account settings."""
import time

from flask import Blueprint, flash, g, redirect, render_template, request, session, url_for

from database import get_db
from models import student as students
from models import user as users
from services import helpers as h

bp = Blueprint("auth", __name__)
_failures = {}   # login name -> (count, time of the last failure)


def _sign_in(user):
    session.clear()
    session["uid"] = user["id"]
    session.permanent = True


def profile_form(existing=None):
    """Read and check the student profile fields used on several pages."""
    course_id = h.row_id("course_id", "Course", "courses")
    duration = get_db().execute("SELECT duration_years FROM courses WHERE id=?", (course_id,)).fetchone()[0]
    return {
        "full_name": h.text("full_name", "Full name", limit=80), "email": h.email(), "course_id": course_id,
        "academic_year_id": h.row_id("academic_year_id", "Academic year", "academic_years"),
        "year_of_study": h.number("year_of_study", "Year of study", 1, duration, whole=True),
        "age": h.number("age", "Age", 16, 60, whole=True),
        "gender": h.choice("gender", "Gender", ("Female", "Male", "Other", "Not stated")),
        "phone": h.phone("phone", "Phone"),
        "guardian_name": h.text("guardian_name", "Guardian name", required=False, limit=80),
        "guardian_phone": h.phone("guardian_phone", "Guardian phone"),
        "first_generation": h.flag("first_generation"),
        "family_income_band": h.number("family_income_band", "Family income", 1, 4, whole=True),
        "admission_marks": h.number("admission_marks", "Admission marks", 0, 100),
    }


def lookups(db):
    return {"courses": db.execute("""SELECT c.*, d.code AS department_code, d.name AS department_name FROM courses c
                                     JOIN departments d ON d.id=c.department_id ORDER BY d.code, c.name""").fetchall(),
            "years": db.execute("SELECT * FROM academic_years ORDER BY start_date DESC").fetchall(),
            "departments": db.execute("SELECT * FROM departments ORDER BY code").fetchall(),
            "bands": students.INCOME_BANDS}


@bp.route("/register", methods=["GET", "POST"])
def register():
    db = get_db()
    if request.method == "POST":
        try:
            data = profile_form()
            data["student_no"] = h.text("student_no", "Student ID", limit=20).upper()
            password = h.password()
            if password != request.form.get("confirm"):
                raise h.FormError("The two passwords are different.")
            if db.execute("SELECT 1 FROM users WHERE username=? OR email=?",
                          (data["student_no"], data["email"])).fetchone():
                raise h.FormError("That student ID or email is already registered.")
            data["mentor_id"] = students.auto_mentor(db, data["course_id"])
            students.create(db, data, password)
            db.commit()
        except h.FormError as exc:
            flash(str(exc), "danger")
            return render_template("register.html", form=request.form, **lookups(db)), 400
        _sign_in(db.execute("SELECT * FROM users WHERE username=?", (data["student_no"],)).fetchone())
        flash("Your account is ready.", "success")
        return redirect(url_for("student.dashboard"))
    return render_template("register.html", form={}, **lookups(db))


@bp.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("main.dashboard"))
    if request.method == "POST":
        name = request.form.get("username", "").strip().lower()[:120]
        count, last = _failures.get(name, (0, 0))
        if count >= 5 and time.time() - last < 60:
            flash("Too many attempts. Try again in one minute.", "danger")
            return render_template("login.html", name=name), 429
        user = users.authenticate(get_db(), name, request.form.get("password", ""))
        if user is None:
            _failures[name] = (count + 1 if time.time() - last < 300 else 1, time.time())
            flash("The username or password is incorrect.", "danger")
            return render_template("login.html", name=name), 401
        _failures.pop(name, None)
        _sign_in(user)
        target = request.args.get("next", "")
        if target.startswith("/") and not target.startswith(("//", "/\\")):
            return redirect(target)
        return redirect(url_for("main.dashboard"))
    return render_template("login.html", name="")


@bp.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("main.home"))


@bp.route("/account", methods=["GET", "POST"])
@h.roles("admin", "teacher", "student")
def account():
    if request.method == "POST":
        db = get_db()
        if not users.authenticate(db, g.user["username"], request.form.get("current", "")):
            raise h.FormError("The current password is incorrect.")
        new = h.password("password")
        if new != request.form.get("confirm"):
            raise h.FormError("The two new passwords are different.")
        users.set_password(db, g.user["id"], new)
        db.commit()
        flash("Password changed.", "success")
        return redirect(url_for("auth.account"))
    return render_template("account.html")
