"""Login checks, CSRF protection and form validation shared by all routes."""
import hmac
import re
import secrets
from datetime import date, datetime
from functools import wraps

from flask import abort, flash, g, redirect, request, session, url_for

from database import get_db
from models import student as students
from models import user as users


class FormError(ValueError):
    """A message that can be shown to the user."""


def load_user():
    g.user = users.get(get_db(), session["uid"]) if session.get("uid") else None
    g.teacher = users.teacher_by_user(get_db(), g.user["id"]) if g.user and g.user["role"] == "teacher" else None


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(24)
    return session["csrf"]


def check_csrf():
    if request.method in ("POST", "PUT", "DELETE"):
        sent = request.form.get("csrf") or request.headers.get("X-CSRF-Token") or ""
        if not hmac.compare_digest(sent, session.get("csrf", "")) or not sent:
            abort(400, "The form has expired. Reload the page and try again.")


def roles(*allowed):
    def wrap(view):
        @wraps(view)
        def inner(*args, **kwargs):
            if g.user is None:
                flash("Please sign in to continue.", "info")
                return redirect(url_for("auth.login", next=request.full_path.rstrip("?")
                                        if request.method == "GET" else None))
            if g.user["role"] not in allowed:
                abort(403)
            return view(*args, **kwargs)
        return inner
    return wrap


staff = roles("teacher", "admin")
admin_only = roles("admin")


def scope():
    """Teacher id for a teacher (assigned students only), None for an admin."""
    return g.teacher["id"] if g.user["role"] == "teacher" else None


def student_or_404(student_id):
    row = students.get(get_db(), student_id)
    if row is None or (scope() is not None and row["mentor_id"] != scope()):
        abort(404)
    return row


def text(name, label, required=True, limit=120):
    value = " ".join(request.form.get(name, "").split())
    if required and not value:
        raise FormError(f"{label} is required.")
    if len(value) > limit:
        raise FormError(f"{label} can have at most {limit} characters.")
    return value or None


def number(name, label, low, high, required=True, whole=False):
    raw = request.form.get(name, "").strip()
    if not raw:
        if required:
            raise FormError(f"{label} is required.")
        return None
    try:
        value = float(raw)
    except ValueError:
        raise FormError(f"{label} must be a number.") from None
    if not low <= value <= high:   # also rejects NaN
        raise FormError(f"{label} must be between {low:g} and {high:g}.")
    if whole:
        if value != int(value):
            raise FormError(f"{label} must be a whole number.")
        return int(value)
    return value


def flag(name):
    return int(request.form.get(name) in ("1", "on", "yes"))


def email():
    value = (text("email", "Email") or "").lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
        raise FormError("Enter a valid email address.")
    return value


def phone(name, label):
    value = text(name, label, required=False, limit=20)
    if value and not re.fullmatch(r"\+?[\d\s-]{7,18}", value):
        raise FormError(f"{label} is not a valid phone number.")
    return value


def password(name="password"):
    value = request.form.get(name, "")
    if len(value) < 8 or not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
        raise FormError("The password needs at least 8 characters with letters and numbers.")
    return value


def day(name, label, required=True):
    raw = request.form.get(name, "").strip()
    if not raw:
        if required:
            raise FormError(f"{label} is required.")
        return None
    try:
        return date.fromisoformat(raw).isoformat()
    except ValueError:
        raise FormError(f"{label} is not a valid date.") from None


def month(name="month"):
    raw = request.form.get(name, "").strip()
    try:
        value = datetime.strptime(raw, "%Y-%m")
    except ValueError:
        raise FormError("Choose a valid month.") from None
    if value.date() > date.today():
        raise FormError("The month cannot be in the future.")
    return value.strftime("%Y-%m")


def choice(name, label, options):
    value = request.form.get(name, "")
    if value not in options:
        raise FormError(f"Choose a valid {label.lower()}.")
    return value


def row_id(name, label, table, required=True):
    """Check that the chosen id exists. 'table' is always a constant from our code."""
    raw = request.form.get(name, "").strip()
    if not raw and not required:
        return None
    if not raw.isdigit() or not get_db().execute(f"SELECT 1 FROM {table} WHERE id=?", (int(raw),)).fetchone():
        raise FormError(f"Choose a valid {label.lower()}.")
    return int(raw)


def page_arg():
    return max(request.args.get("page", 1, type=int) or 1, 1)
