"""Teacher dashboard."""
from flask import Blueprint, render_template

from database import get_db
from models import analytics
from models import student as students
from services import helpers as h

bp = Blueprint("teacher", __name__, url_prefix="/teacher")


@bp.get("/")
@h.roles("teacher")
def dashboard():
    db, mine = get_db(), h.scope()
    followups = db.execute("""SELECT c.*, o.full_name, o.student_no FROM counselling_records c
        JOIN student_overview o ON o.id=c.student_id
        WHERE o.mentor_id=? AND c.status IN ('Scheduled','In progress') AND c.id=(SELECT MAX(id)
        FROM counselling_records WHERE student_id=c.student_id)
        ORDER BY COALESCE(c.next_followup,c.session_date) LIMIT 6""", (mine,)).fetchall()
    return render_template("teacher_dashboard.html", totals=analytics.totals(db, mine),
                           high=students.search(db, mine, risk="High", order="risk", per_page=8)["rows"],
                           changes=analytics.changes(db, mine, 6), monthly=analytics.monthly(db, mine),
                           factors=analytics.top_factors(db, mine, 6), followups=followups,
                           interventions=analytics.interventions(db, mine))
