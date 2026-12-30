"""Student queries and the feature vector used for prediction."""
from datetime import date

from werkzeug.security import generate_password_hash

INCOME_BANDS = {1: "Below 2 lakh", 2: "2 to 5 lakh", 3: "5 to 10 lakh", 4: "Above 10 lakh"}


class IncompleteRecords(ValueError):
    """The student does not have enough records for a prediction."""


def get(db, student_id):
    return db.execute("SELECT * FROM student_overview WHERE id = ?", (student_id,)).fetchone()


def by_user(db, user_id):
    return db.execute("SELECT * FROM student_overview WHERE user_id = ?", (user_id,)).fetchone()


def search(db, mentor_id=None, q="", department="", risk="", year="", page=1, per_page=20, order="name"):
    where, params = ["1=1"], []
    if mentor_id is not None:
        where.append("mentor_id = ?")
        params.append(mentor_id)
    if q:
        where.append("(full_name LIKE ? OR student_no LIKE ?)")
        params += [f"%{q}%"] * 2
    if department:
        where.append("department_code = ?")
        params.append(department)
    if risk == "None":
        where.append("risk_level IS NULL")
    elif risk:
        where.append("risk_level = ?")
        params.append(risk)
    if year:
        where.append("year_of_study = ?")
        params.append(year)
    clause = " AND ".join(where)
    sort = "probability IS NULL, probability DESC" if order == "risk" else "full_name"
    total = db.execute(f"SELECT COUNT(*) FROM student_overview WHERE {clause}", params).fetchone()[0]
    pages = max(1, -(-total // per_page))
    page = min(max(page, 1), pages)
    rows = db.execute(f"SELECT * FROM student_overview WHERE {clause} ORDER BY {sort} LIMIT ? OFFSET ?",
                      params + [per_page, (page - 1) * per_page]).fetchall()
    return {"rows": rows, "total": total, "page": page, "pages": pages}


def ids(db, mentor_id=None):
    if mentor_id is None:
        return [r[0] for r in db.execute("SELECT id FROM students ORDER BY id")]
    return [r[0] for r in db.execute("SELECT id FROM students WHERE mentor_id = ? ORDER BY id", (mentor_id,))]


def create(db, data, password=None, password_hash=None):
    """Insert the login and the student profile together."""
    cur = db.execute(
        "INSERT INTO users (username, email, password_hash, full_name, role) VALUES (?,?,?,?, 'student')",
        (data["student_no"], data["email"], password_hash or generate_password_hash(password),
         data["full_name"]))
    return db.execute(
        """INSERT INTO students (user_id, student_no, course_id, academic_year_id, mentor_id, year_of_study,
             age, gender, phone, guardian_name, guardian_phone, first_generation, family_income_band,
             admission_marks) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (cur.lastrowid, data["student_no"], data["course_id"], data.get("academic_year_id"),
         data.get("mentor_id"), data["year_of_study"], data["age"], data.get("gender"), data.get("phone"),
         data.get("guardian_name"), data.get("guardian_phone"), data.get("first_generation", 0),
         data.get("family_income_band", 2), data.get("admission_marks"))).lastrowid


def update(db, student_id, data):
    db.execute(
        """UPDATE students SET course_id=?, academic_year_id=?, mentor_id=?, year_of_study=?, age=?, gender=?,
             phone=?, guardian_name=?, guardian_phone=?, first_generation=?, family_income_band=?,
             admission_marks=? WHERE id=?""",
        (data["course_id"], data["academic_year_id"], data["mentor_id"], data["year_of_study"], data["age"],
         data["gender"], data["phone"], data["guardian_name"], data["guardian_phone"],
         data["first_generation"], data["family_income_band"], data["admission_marks"], student_id))
    db.execute("""UPDATE users SET full_name=?, email=? WHERE id=(SELECT user_id FROM students WHERE id=?)""",
               (data["full_name"], data["email"], student_id))


def auto_mentor(db, course_id):
    """Teacher of the same department with the fewest students."""
    row = db.execute(
        """SELECT t.id FROM teachers t JOIN courses c ON c.department_id = t.department_id
           JOIN users u ON u.id = t.user_id AND u.is_active = 1
           LEFT JOIN students s ON s.mentor_id = t.id
           WHERE c.id = ? GROUP BY t.id ORDER BY COUNT(s.id), t.id LIMIT 1""", (course_id,)).fetchone()
    return row[0] if row else None


def history(db, student_id):
    def rows(sql):
        return db.execute(sql, (student_id,)).fetchall()
    return {
        "academic": rows("SELECT * FROM academic_records WHERE student_id=? ORDER BY semester"),
        "attendance": rows("SELECT * FROM attendance WHERE student_id=? ORDER BY month"),
        "fees": rows("SELECT *, total_fee - paid_amount AS pending FROM fee_records WHERE student_id=? ORDER BY semester"),
        "engagement": rows("SELECT * FROM student_engagement WHERE student_id=? ORDER BY month"),
        "predictions": rows("SELECT * FROM predictions WHERE student_id=? ORDER BY created_at, id"),
        "recommendations": rows("""SELECT r.*, u.full_name AS reviewer FROM intervention_recommendations r
            LEFT JOIN users u ON u.id = r.reviewed_by WHERE r.student_id=?
            ORDER BY CASE r.priority WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END, r.id DESC"""),
        "counselling": rows("""SELECT c.*, u.full_name AS counsellor FROM counselling_records c
            LEFT JOIN users u ON u.id = c.counsellor_id WHERE c.student_id=?
            ORDER BY c.session_date DESC, c.id DESC"""),
        "requests": rows("SELECT * FROM support_requests WHERE student_id=? ORDER BY id DESC"),
    }


def _mean(rows, name):
    values = [r[name] for r in rows if r[name] is not None]
    return round(sum(values) / len(values), 1) if values else None


def features(db, student_id, as_of=None):
    """Build the model's feature dictionary from the stored records.

    Attendance uses the latest four months, engagement the latest two.
    as_of ('YYYY-MM') limits monthly records, for the risk history.
    """
    as_of = as_of or date.today().strftime("%Y-%m")
    s = db.execute("SELECT * FROM students WHERE id=?", (student_id,)).fetchone()
    if s is None:
        raise IncompleteRecords("Student not found.")
    marks = db.execute("SELECT * FROM academic_records WHERE student_id=? ORDER BY semester DESC LIMIT 2",
                       (student_id,)).fetchall()
    days = db.execute("SELECT * FROM attendance WHERE student_id=? AND month<=? ORDER BY month DESC LIMIT 4",
                      (student_id, as_of)).fetchall()
    use = db.execute("SELECT * FROM student_engagement WHERE student_id=? AND month<=? ORDER BY month DESC LIMIT 2",
                     (student_id, as_of)).fetchall()
    fee = db.execute("SELECT * FROM fee_records WHERE student_id=? ORDER BY semester DESC LIMIT 1",
                     (student_id,)).fetchone()
    missing = [name for name, value in
               (("an academic record", marks), ("an attendance record", days), ("a fee record", fee)) if not value]
    if missing:
        raise IncompleteRecords("Add " + ", ".join(missing) + " before predicting.")
    current = marks[0]
    previous = marks[1]["semester_marks"] if len(marks) > 1 else s["admission_marks"]
    change = None
    if current["semester_marks"] is not None and previous is not None:
        change = round(current["semester_marks"] - previous, 1)
    return {
        "age": s["age"], "year_of_study": s["year_of_study"], "first_generation": s["first_generation"],
        "family_income_band": s["family_income_band"], "previous_marks": previous,
        "current_marks": current["semester_marks"], "marks_change": change,
        "internal_marks": current["internal_marks"], "practical_marks": current["practical_marks"],
        "arrears": current["arrears"], "assignment_pct": current["assignment_pct"],
        "attendance_pct": round(100 * sum(d["present_days"] for d in days)
                                / sum(d["working_days"] for d in days), 1),
        "consecutive_absence": max(d["max_consecutive_absence"] for d in days),
        "pending_fee_pct": round(100 * (fee["total_fee"] - fee["paid_amount"]) / fee["total_fee"], 1),
        "scholarship": fee["scholarship"], "financial_assistance": fee["financial_assistance"],
        "lms_logins": _mean(use, "lms_logins"), "library_visits": _mean(use, "library_visits"),
        "participation": _mean(use, "participation"), "ontime_completion": _mean(use, "ontime_completion"),
        "extracurricular": max((u["extracurricular"] for u in use), default=None),
    }
