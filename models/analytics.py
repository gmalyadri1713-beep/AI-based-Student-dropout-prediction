"""Aggregations for the dashboards. mentor_id=None means the whole college."""


def _scope(mentor_id, alias=""):
    prefix = alias + "." if alias else ""
    return (f" AND {prefix}mentor_id = ?", [mentor_id]) if mentor_id is not None else ("", [])


def totals(db, mentor_id=None):
    clause, params = _scope(mentor_id)
    row = db.execute(f"""SELECT COUNT(*) AS total, SUM(risk_level='Low') AS low, SUM(risk_level='Medium') AS medium,
        SUM(risk_level='High') AS high, SUM(risk_level IS NULL) AS unassessed,
        ROUND(AVG(attendance_pct),1) AS attendance, ROUND(AVG(current_marks),1) AS marks
        FROM student_overview WHERE 1=1{clause}""", params).fetchone()
    return {k: (row[k] or 0) for k in row.keys()}


def grouped(db, column, mentor_id=None):
    if column not in ("department_code", "year_of_study", "course_code"):
        raise ValueError("Unknown grouping")
    clause, params = _scope(mentor_id)
    rows = db.execute(f"""SELECT {column} AS name, COUNT(*) AS total, SUM(risk_level='Low') AS low,
        SUM(risk_level='Medium') AS medium, SUM(risk_level='High') AS high,
        ROUND(100*AVG(probability),1) AS average FROM student_overview
        WHERE risk_level IS NOT NULL{clause} GROUP BY {column} ORDER BY {column}""", params)
    return [dict(r) for r in rows]


def scatter(db, column, mentor_id=None):
    if column not in ("attendance_pct", "current_marks"):
        raise ValueError("Unknown measure")
    clause, params = _scope(mentor_id)
    rows = db.execute(f"""SELECT id, full_name AS name, {column} AS x, ROUND(100*probability,1) AS y, risk_level AS level
        FROM student_overview WHERE probability IS NOT NULL AND {column} IS NOT NULL{clause}""", params)
    return [dict(r) for r in rows]


def monthly(db, mentor_id=None, months=12):
    """Last prediction of each student in each month, counted by risk level."""
    clause, params = _scope(mentor_id, "s")
    rows = db.execute(f"""WITH ranked AS (
            SELECT p.*, substr(p.created_at,1,7) AS month, ROW_NUMBER() OVER (
                PARTITION BY p.student_id, substr(p.created_at,1,7) ORDER BY p.created_at DESC, p.id DESC) AS rn
            FROM predictions p JOIN students s ON s.id=p.student_id WHERE 1=1{clause})
        SELECT month, COUNT(*) AS total, SUM(risk_level='Low') AS low, SUM(risk_level='Medium') AS medium,
               SUM(risk_level='High') AS high, ROUND(100*AVG(probability),1) AS average
        FROM ranked WHERE rn=1 GROUP BY month ORDER BY month DESC LIMIT ?""", params + [months])
    return [dict(r) for r in rows][::-1]


def semester_risk(db, mentor_id=None):
    """Average marks and latest risk by semester of study."""
    clause, params = _scope(mentor_id, "o")
    rows = db.execute(f"""SELECT r.semester AS name, COUNT(*) AS total, ROUND(AVG(r.semester_marks),1) AS marks,
        ROUND(AVG(r.internal_marks),1) AS internal, ROUND(AVG(r.arrears),2) AS arrears
        FROM academic_records r JOIN student_overview o ON o.id=r.student_id WHERE 1=1{clause}
        GROUP BY r.semester ORDER BY r.semester""", params)
    return [dict(r) for r in rows]


def interventions(db, mentor_id=None):
    clause, params = _scope(mentor_id, "s")
    rows = db.execute(f"""SELECT r.status, COUNT(*) AS total FROM intervention_recommendations r
        JOIN students s ON s.id=r.student_id WHERE 1=1{clause} GROUP BY r.status""", params)
    found = {r["status"]: r["total"] for r in rows}
    return {k: found.get(k, 0) for k in ("Pending review", "Approved", "In progress", "Completed", "Dismissed")}


def top_factors(db, mentor_id=None, limit=8):
    """How often each factor is among the top three raising risk for Medium and High students."""
    import json
    clause, params = _scope(mentor_id, "s")
    counts = {}
    for row in db.execute(f"""SELECT lp.factors_json FROM latest_predictions lp JOIN students s ON s.id=lp.student_id
            WHERE lp.risk_level IN ('Medium','High'){clause}""", params):
        for factor in [f for f in json.loads(row[0]) if f["impact"] > 0][:3]:
            counts[factor["label"]] = counts.get(factor["label"], 0) + 1
    return [{"label": k, "value": v} for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:limit]]


def changes(db, mentor_id=None, limit=8):
    """Students whose risk rose most between their last two predictions."""
    clause, params = _scope(mentor_id, "o")
    rows = db.execute(f"""WITH r AS (SELECT student_id, probability, ROW_NUMBER() OVER (
            PARTITION BY student_id ORDER BY created_at DESC, id DESC) AS rn FROM predictions)
        SELECT o.id, o.full_name, o.student_no, o.risk_level, ROUND(100*b.probability,1) AS before,
               ROUND(100*a.probability,1) AS after, ROUND(100*(a.probability-b.probability),1) AS change
        FROM r a JOIN r b ON a.student_id=b.student_id AND a.rn=1 AND b.rn=2
        JOIN student_overview o ON o.id=a.student_id
        WHERE a.probability-b.probability > 0.02{clause} ORDER BY change DESC LIMIT ?""", params + [limit])
    return [dict(r) for r in rows]
