"""Student dashboard: own records, support plan and messages to the mentor."""
from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for

from database import get_db
from ml import nlp
from models import student as students
from services import helpers as h

bp = Blueprint("student", __name__, url_prefix="/student")
SUPPORT = {"Low": "On track", "Medium": "Extra attention", "High": "Priority support"}


def me():
    row = students.by_user(get_db(), g.user["id"])
    if row is None:
        abort(404)
    return row


@bp.get("/")
@h.roles("student")
def dashboard():
    row = me()
    history = students.history(get_db(), row["id"])
    plan = [r for r in history["recommendations"] if r["status"] in ("Approved", "In progress", "Completed")]
    return render_template("student_dashboard.html", s=row, h=history, plan=plan,
                           support=SUPPORT.get(row["risk_level"], "Not assessed yet"))


@bp.route("/profile", methods=["GET", "POST"])
@h.roles("student")
def profile():
    row, db = me(), get_db()
    if request.method == "POST":
        email = h.email()
        db.execute("UPDATE users SET email=? WHERE id=?", (email, g.user["id"]))
        db.execute("UPDATE students SET phone=?, guardian_name=?, guardian_phone=? WHERE id=?",
                   (h.phone("phone", "Phone"), h.text("guardian_name", "Guardian name", False, 80),
                    h.phone("guardian_phone", "Guardian phone"), row["id"]))
        db.commit()
        flash("Profile saved.", "success")
        return redirect(url_for("student.profile"))
    return render_template("student_profile.html", s=row, bands=students.INCOME_BANDS)


@bp.post("/support")
@h.roles("student")
def support():
    message = h.text("message", "Message", limit=600)
    topic, confidence = nlp.classify(message)
    db = get_db()
    db.execute("INSERT INTO support_requests (student_id,message,topic,topic_confidence) VALUES (?,?,?,?)",
               (me()["id"], message, topic, confidence))
    db.commit()
    flash("Your message was sent to your mentor.", "success")
    return redirect(url_for("student.dashboard") + "#support")
