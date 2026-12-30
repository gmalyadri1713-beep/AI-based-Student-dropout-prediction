"""Public home page, and the way to the right dashboard."""
from flask import Blueprint, g, redirect, render_template, url_for

from ml.trainer import load_registry

bp = Blueprint("main", __name__)


@bp.get("/")
def home():
    registry = load_registry("institutional")
    active = registry["models"][registry["active"]] if registry and registry.get("models") else None
    return render_template("home.html", active=active, model_count=len(registry["models"]) if registry else 0)


@bp.get("/dashboard")
def dashboard():
    if g.user is None:
        return redirect(url_for("auth.login"))
    return redirect(url_for({"admin": "admin.dashboard", "teacher": "teacher.dashboard",
                             "student": "student.dashboard"}[g.user["role"]]))
