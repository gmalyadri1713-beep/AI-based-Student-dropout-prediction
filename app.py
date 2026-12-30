"""RetainEdu - student dropout prediction and early intervention system.

    python app.py     then open http://127.0.0.1:5000
"""
import json
import os
import sqlite3

from flask import Flask, flash, g, redirect, render_template, request, url_for

from config import Config
from database import close_db, init_db
from services import helpers


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    for folder in (Config.UPLOAD_DIR, Config.REPORT_DIR):
        os.makedirs(folder, exist_ok=True)

    init_db()

    from routes import admin, auth, main, prediction, records, reports, student, teacher, training
    for module in (main, auth, student, teacher, admin, records, prediction, training, reports):
        app.register_blueprint(module.bp)

    app.before_request(helpers.load_user)
    app.before_request(helpers.check_csrf)
    app.teardown_appcontext(close_db)

    app.jinja_env.filters["fromjson"] = json.loads
    app.jinja_env.filters["pct"] = _percent
    app.jinja_env.filters["num"] = lambda v, unit="": "–" if v is None else f"{v:g}{unit}"
    app.jinja_env.filters["money"] = lambda v: "–" if v is None else f"₹{v:,.0f}"
    app.jinja_env.filters["nice_date"] = _nice_date
    app.jinja_env.globals["csrf_token"] = helpers.csrf_token

    @app.context_processor
    def shared():
        alerts = requests = 0
        if g.get("user") and g.user["role"] in ("admin", "teacher"):
            from database import get_db
            where, params = ("", []) if helpers.scope() is None else (" AND s.mentor_id=?", [helpers.scope()])
            alerts = get_db().execute(f"""SELECT COUNT(*) FROM latest_predictions p JOIN students s ON s.id=p.student_id
                WHERE p.risk_level='High' AND NOT EXISTS (SELECT 1 FROM counselling_records c
                WHERE c.student_id=s.id){where}""", params).fetchone()[0]
            requests = get_db().execute(f"""SELECT COUNT(*) FROM support_requests r JOIN students s ON s.id=r.student_id
                WHERE r.status='Open'{where}""", params).fetchone()[0]
        return {"app_name": Config.APP_NAME, "institution": Config.INSTITUTION, "alert_count": alerts,
                "request_count": requests, "current_user": g.get("user")}

    @app.errorhandler(helpers.FormError)
    def form_error(error):
        flash(str(error), "danger")
        return _back()

    @app.errorhandler(sqlite3.IntegrityError)
    def integrity_error(error):
        reason = str(error)
        if "UNIQUE" in reason:
            message = "That code, number or email is already in use."
        elif "FOREIGN KEY" in reason:
            message = "This item is still used by other records, so it cannot be deleted."
        else:
            message = "The values do not match the rules for this record."
        flash(message, "danger")
        return _back()

    from ml.predictor import ModelUnavailable

    @app.errorhandler(ModelUnavailable)
    def model_error(error):
        flash(str(error), "danger")
        if request.accept_mimetypes.best == "application/json":
            return {"error": str(error)}, 503
        return redirect(url_for("training.index") if g.user and g.user["role"] == "admin" else url_for("main.home"))

    for code, title, words in (
            (400, "Request not accepted", None),
            (403, "No access", "Your account does not have access to this page."),
            (404, "Page not found", "The page or record does not exist, or it is not assigned to you."),
            (413, "File too large", "The file can be at most 20 MB."),
            (500, "Something went wrong", "The action was not completed. Please try again.")):
        app.register_error_handler(code, _error_page(code, title, words))

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "script-src 'self'; form-action 'self'; frame-ancestors 'self'")
        if g.get("user") and request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        return response
    return app


def _back():
    """Return to the page the form was on (same site only)."""
    from urllib.parse import urlparse
    target = urlparse(request.referrer or "")
    if target.netloc == request.host and target.path:
        return redirect(target.path + (f"?{target.query}" if target.query else ""))
    return redirect(url_for("main.home"))


def _error_page(code, title, words):
    def handler(error):
        message = words or getattr(error, "description", "")
        return render_template("error.html", code=code, title=title, message=message), code
    return handler


def _percent(value):
    """A probability is never shown as exactly 0 % or 100 %."""
    if value is None:
        return "–"
    return ">99.9%" if 0.9995 <= value < 1 else "<0.1%" if 0 < value < 0.0005 else f"{100 * value:.1f}%"


def _nice_date(value):
    from datetime import datetime
    if not value:
        return "–"
    for pattern, length, out in (("%Y-%m-%d", 10, "%d %b %Y"), ("%Y-%m", 7, "%b %Y")):
        try:
            return datetime.strptime(str(value)[:length], pattern).strftime(out)
        except ValueError:
            continue
    return value


if __name__ == "__main__":
    application = create_app()
    from services.training_service import prepare_models
    prepare_models()
    print("\n  RetainEdu is running at http://127.0.0.1:5000  (press Ctrl+C to stop)\n")
    application.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
