"""PDF and CSV reports."""
import io
from datetime import date

from flask import Blueprint, Response, render_template, request, send_file

from database import get_db
from models import analytics
from models import student as students
from routes.auth import lookups
from services import helpers as h
from services import report_service

bp = Blueprint("reports", __name__, url_prefix="/reports")


@bp.get("/")
@h.staff
def index():
    db = get_db()
    filters = {k: request.args.get(k, "").strip() for k in ("q", "department", "risk", "year")}
    return render_template("reports.html", filters=filters, totals=analytics.totals(db, h.scope()),
                           result=students.search(db, h.scope(), page=h.page_arg(), order="risk", per_page=15, **filters),
                           **lookups(db))


@bp.get("/student/<int:student_id>.pdf")
@h.staff
def student_pdf(student_id):
    row = h.student_or_404(student_id)
    body = report_service.student_report(row, students.history(get_db(), student_id))
    return send_file(io.BytesIO(body), mimetype="application/pdf",
                     as_attachment=request.args.get("view") != "1",
                     download_name=f"{row['student_no']}_risk_report_{date.today()}.pdf")


@bp.get("/summary.pdf")
@h.staff
def summary_pdf():
    db, mine = get_db(), h.scope()
    body = report_service.summary_report(
        analytics.totals(db, mine), analytics.grouped(db, "department_code", mine),
        analytics.grouped(db, "year_of_study", mine), analytics.top_factors(db, mine),
        students.search(db, mine, risk="High", order="risk", per_page=200)["rows"], analytics.interventions(db, mine))
    return send_file(io.BytesIO(body), mimetype="application/pdf", as_attachment=True,
                     download_name=f"risk_summary_{date.today()}.pdf")


@bp.get("/students.csv")
@h.staff
def students_csv():
    import pandas as pd
    from services.import_service import safe_csv
    keys = ("student_no", "full_name", "department_code", "course_name", "year_of_study", "attendance_pct",
            "current_marks", "arrears", "probability", "risk_level", "predicted_at", "mentor_name")
    rows = students.search(get_db(), h.scope(), order="risk", per_page=100000)["rows"]
    body = safe_csv(pd.DataFrame([{k: r[k] for k in keys} for r in rows], columns=keys))
    return Response("\ufeff" + body, mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=student_risk_{date.today()}.csv"})
