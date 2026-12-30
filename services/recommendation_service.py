"""Early-warning indicators and intervention recommendations.

Two sources are combined:
1. indicators - values in the student's records that cross a college limit
2. SHAP       - factors that pushed this student's prediction upwards
Every recommendation stores its evidence and starts as 'Pending review'.
"""
from database import now
from ml.schemas import INSTITUTIONAL_FEATURES

# feature: (category, watch limit, serious limit, 'below' or 'above', sentence)
LIMITS = {
    "attendance_pct": ("Attendance", 75, 65, "below", "Attendance is {v}%"),
    "consecutive_absence": ("Repeated absence", 4, 7, "above", "Absent for {v} working days in a row"),
    "current_marks": ("Academic performance", 55, 45, "below", "Current semester marks are {v}%"),
    "marks_change": ("Academic performance", -4, -8, "below", "Marks changed by {v} points from the previous marks"),
    "internal_marks": ("Academic performance", 50, 40, "below", "Internal assessment marks are {v}%"),
    "arrears": ("Arrears", 1, 3, "above", "{v} arrear subject(s)"),
    "assignment_pct": ("Assignments", 70, 55, "below", "Assignment submission is {v}%"),
    "ontime_completion": ("Assignments", 55, 40, "below", "On-time assignment completion is {v}%"),
    "pending_fee_pct": ("Financial", 20, 50, "above", "{v}% of the semester fee is pending"),
    "participation": ("Engagement", 5, 3.5, "below", "Classroom participation score is {v} out of 10"),
    "lms_logins": ("Engagement", 14, 8, "below", "{v} LMS logins per month"),
    "library_visits": ("Engagement", 2, 0.5, "below", "{v} library visits per month"),
}

ACTIONS = {
    "Attendance": ("Mentor follow-up and attendance monitoring",
                   "Meet the student this week, note the reasons for absence, and check attendance every week for the next month."),
    "Repeated absence": ("Contact the student and guardian",
                         "Contact the student first, then the guardian, through the college's authorised channels. Agree a return date and missed-work plan."),
    "Academic performance": ("Arrange remedial classes",
                             "Enrol the student in remedial classes for the weakest subjects and review marks after the next internal test."),
    "Arrears": ("Arrear clearance plan",
                "Prepare a subject-wise plan for the next arrear examination with a subject teacher and past question practice."),
    "Assignments": ("Assignment catch-up schedule",
                    "Agree new dates for pending assignments and ask the subject teachers to confirm each submission."),
    "Financial": ("Refer to scholarship and financial assistance",
                  "Refer the student to the scholarship cell and discuss an instalment plan with the accounts office."),
    "Engagement": ("Academic counselling and mentoring",
                   "Hold a counselling session about study habits, and involve the student in a study group or club."),
    "Mentoring": ("Assign a peer mentor",
                  "Pair the student with a senior from the same course and check in every two weeks."),
}


def _show(value):
    return f"{value:g}"


def indicators(features):
    """List of record values that cross a limit, serious ones first."""
    found = []
    for name, (category, watch, serious, side, text) in LIMITS.items():
        value = features.get(name)
        if value is None:
            continue
        crossed = (lambda limit: value < limit) if side == "below" else (lambda limit: value >= limit)
        if crossed(serious) or crossed(watch):
            is_serious = crossed(serious)
            limit = serious if is_serious else watch
            found.append({"feature": name, "category": category, "serious": is_serious,
                          "text": text.format(v=_show(value)),
                          "limit": f"limit: {'at least' if side == 'below' else 'under'} {_show(limit)}"})
    return sorted(found, key=lambda f: not f["serious"])


def build(features, prediction):
    """Return recommendation dictionaries for one prediction."""
    level = prediction["risk_level"]
    raising = [f for f in prediction["factors"] if f["impact"] > 0]
    rank = {f["feature"]: i for i, f in enumerate(raising)}
    grouped = {}
    for item in indicators(features):
        grouped.setdefault(item["category"], []).append(item)
    output = []
    for category, items in grouped.items():
        serious = any(i["serious"] for i in items)
        if level == "Low" and not serious:
            continue
        influence = min((rank.get(i["feature"], 99) for i in items), default=99)
        if level == "High" and (serious or influence < 3):
            priority = "High"
        elif level == "Low":
            priority = "Low"
        else:
            priority = "Medium" if serious or influence < 3 or level == "High" else "Low"
        evidence = "; ".join(i["text"] for i in items)
        if influence < 5:
            evidence += f". Number {influence + 1} among the factors raising this prediction."
        output.append({"category": category, "priority": priority, "evidence": evidence, "influence": influence})
    if level != "Low" and rank.get("first_generation", 99) < 3 and features.get("first_generation"):
        output.append({"category": "Mentoring", "priority": "Medium", "influence": rank["first_generation"],
                       "evidence": "First-generation learner; among the top three factors raising this prediction."})
    if level == "High" and not output:
        names = ", ".join(INSTITUTIONAL_FEATURES[f["feature"]][0].lower() for f in raising[:3])
        output.append({"category": "Engagement", "priority": "High", "influence": 0,
                       "evidence": f"Main factors raising this prediction: {names}."})
    order = {"High": 0, "Medium": 1, "Low": 2}
    output.sort(key=lambda r: (order[r["priority"]], r["influence"]))
    for item in output:
        item["title"], item["detail"] = ACTIONS[item["category"]]
    return output


def save(db, student_id, prediction_id, items, created_at=None):
    """Store new recommendations; refresh one that is still waiting for review.

    An action already approved or in progress is left as the teacher set it.
    Pending items that no longer apply are removed.
    """
    created_at = created_at or now()
    wanted = {i["category"] for i in items}
    open_rows = {r["category"]: r for r in db.execute(
        """SELECT * FROM intervention_recommendations WHERE student_id=?
           AND status IN ('Pending review','Approved','In progress')""", (student_id,))}
    for category, row in open_rows.items():
        if category not in wanted and row["status"] == "Pending review":
            db.execute("DELETE FROM intervention_recommendations WHERE id=?", (row["id"],))
    for item in items:
        row = open_rows.get(item["category"])
        if row is None:
            db.execute("""INSERT INTO intervention_recommendations
                (student_id,prediction_id,category,title,detail,evidence,priority,created_at)
                VALUES (?,?,?,?,?,?,?,?)""",
                       (student_id, prediction_id, item["category"], item["title"], item["detail"],
                        item["evidence"], item["priority"], created_at))
        elif row["status"] == "Pending review":
            db.execute("""UPDATE intervention_recommendations SET prediction_id=?, evidence=?, priority=?
                          WHERE id=?""", (prediction_id, item["evidence"], item["priority"], row["id"]))
