"""Sample college: departments, courses, teachers and 240 students with six months of records.

Risk levels are not written here. They come from the trained model.
"""
import calendar
from datetime import date, datetime

import numpy as np
from werkzeug.security import generate_password_hash

from database import now, session
from datasets.generate_dataset import generate
from ml import nlp
from ml.trainer import load_registry
from models import student as students
from models import user as users
from services.prediction_service import predict_students

DEPTS = [("CSE", "Computer Science and Engineering"), ("ECE", "Electronics and Communication Engineering"),
         ("EEE", "Electrical and Electronics Engineering"), ("MECH", "Mechanical Engineering"),
         ("CIVIL", "Civil Engineering"), ("IT", "Information Technology"), ("MBA", "Management Studies")]
COURSES = [("CSE", "BE-CSE", "B.E. Computer Science", 4), ("CSE", "BT-AIDS", "B.Tech AI and Data Science", 4),
           ("ECE", "BE-ECE", "B.E. Electronics and Communication", 4), ("EEE", "BE-EEE", "B.E. Electrical", 4),
           ("MECH", "BE-MECH", "B.E. Mechanical", 4), ("CIVIL", "BE-CIVIL", "B.E. Civil", 4),
           ("IT", "BT-IT", "B.Tech Information Technology", 4), ("MBA", "MBA", "Master of Business Administration", 2)]
TEACHERS = [("Anitha Raman", "CSE", "Associate Professor"), ("Karthik Subbu", "CSE", "Assistant Professor"),
            ("Deepa Krishnan", "ECE", "Professor"), ("Ravi Shankar", "EEE", "Assistant Professor"),
            ("Suresh Babu", "MECH", "Associate Professor"), ("Lakshmi Narayan", "CIVIL", "Assistant Professor"),
            ("Priya Mohan", "IT", "Assistant Professor"), ("Vijay Anand", "MBA", "Professor")]
FEMALE = "Aarthi Abinaya Bhavani Divya Gayathri Harini Indhu Janani Kavya Keerthana Lavanya Meena Nandhini Nithya Pavithra Pooja Ramya Sandhya Saranya Shalini Sneha Swathi Tharani Varsha Yamini".split()
MALE = "Aakash Ajay Arun Ashwin Balaji Bharath Dinesh Ganesh Gokul Hari Jeeva Kishore Logesh Manoj Mukesh Naveen Prakash Pranav Rahul Sanjay Santhosh Sriram Surya Vignesh Yuvan".split()
LAST = "Kumar Rajan Selvam Murugan Iyer Nair Reddy Pillai Ravi Mani Velu Durai Babu Mohan Sekar Prasad Naidu Bose Balan Gopal".split()


def last_months(count):
    today, out = date.today(), []
    year, month = today.year, today.month
    for _ in range(count):
        out.append((year, month))
        year, month = (year, month - 1) if month > 1 else (year - 1, 12)
    return out[::-1]


def seed(count=240):
    r = np.random.default_rng(2026)
    clip = lambda v, lo, hi: float(min(max(v, lo), hi))
    months = last_months(6)
    with session() as db:
        db.execute("INSERT INTO users (username,email,password_hash,full_name,role) VALUES (?,?,?,?, 'admin')",
                   ("admin", "admin@retainedu.example", generate_password_hash("Admin@123"), "System Administrator"))
        for code, name in DEPTS:
            db.execute("INSERT INTO departments (code,name) VALUES (?,?)", (code, name))
        dept = {x["code"]: x["id"] for x in db.execute("SELECT * FROM departments")}
        for d, code, name, years in COURSES:
            db.execute("INSERT INTO courses (department_id,code,name,duration_years) VALUES (?,?,?,?)",
                       (dept[d], code, name, years))
        start = date.today().year if date.today().month >= 6 else date.today().year - 1
        for offset in range(3, -1, -1):
            y = start - offset
            db.execute("INSERT INTO academic_years (label,start_date,end_date,is_current) VALUES (?,?,?,?)",
                       (f"{y}-{str(y + 1)[2:]}", f"{y}-06-15", f"{y + 1}-05-15", int(offset == 0)))
        current_year = db.execute("SELECT id FROM academic_years WHERE is_current=1").fetchone()[0]
        teacher_hash = generate_password_hash("Teacher@123")
        for i, (name, d, title) in enumerate(TEACHERS, 1):
            users.create_teacher(db, {"username": f"teacher{i}", "email": f"teacher{i}@retainedu.example",
                                      "full_name": name, "department_id": dept[d], "employee_no": f"EMP{100 + i}",
                                      "designation": title, "phone": f"90000001{i:02d}"}, password_hash=teacher_hash)
        courses = db.execute("SELECT c.*, d.code AS dcode FROM courses c JOIN departments d ON d.id=c.department_id").fetchall()

        student_hash = generate_password_hash("Student@123")
        sample = generate(count, seed=777).to_dict("records")
        used = set()
        for i, row in enumerate(sample, 1):
            options = [c for c in courses if c["dcode"] == row["department"]]
            course = options[int(r.integers(len(options)))]
            year = min(row["year_of_study"], course["duration_years"])
            first = str(r.choice(FEMALE if row["gender"] == "Female" else MALE))
            name = next(n for n in (f"{first} {r.choice(LAST)}" for _ in range(200)) if n not in used or r.random() < .02)
            used.add(name)
            number = f"{str(start - year + 1)[2:]}{row['department']}{i:03d}"
            sid = students.create(db, {
                "student_no": number, "email": f"{number.lower()}@student.retainedu.example", "full_name": name,
                "course_id": course["id"], "academic_year_id": current_year,
                "mentor_id": students.auto_mentor(db, course["id"]), "year_of_study": year, "age": row["age"],
                "gender": row["gender"], "phone": f"90001{i:05d}", "guardian_name": f"{r.choice(MALE)} {name.split()[1]}",
                "guardian_phone": f"90002{i:05d}", "first_generation": row["first_generation"],
                "family_income_band": row["family_income_band"],
                "admission_marks": round(clip(row["previous_marks"] + r.normal(4, 5), 35, 98), 1)},
                password_hash=student_hash)

            semester = 2 * year - 1 if months[-1][1] >= 6 else 2 * year
            for s in range(1, semester + 1):
                back = semester - s
                if back == 0:
                    marks, internal, practical = row["current_marks"], row["internal_marks"], row["practical_marks"]
                    assignment, arrears = row["assignment_pct"], row["arrears"]
                else:
                    drift = 0 if back == 1 else r.normal(0, 3)
                    marks = round(clip(row["previous_marks"] + drift, 20, 98), 1)
                    internal = round(clip(marks + r.normal(3, 4), 20, 100), 1)
                    practical = round(clip(marks + r.normal(5, 4), 25, 100), 1)
                    assignment = round(clip(row["assignment_pct"] + r.normal(3, 5), 20, 100), 1)
                    arrears = max(0, row["arrears"] - back)
                db.execute("""INSERT INTO academic_records (student_id,semester,internal_marks,practical_marks,
                    semester_marks,assignment_pct,arrears) VALUES (?,?,?,?,?,?,?)""",
                           (sid, s, internal, practical, marks, assignment, arrears))
                total = 65000 if row["department"] == "MBA" else 48000
                pending = row["pending_fee_pct"] / 100 if back == 0 else 0
                y0, m0 = months[0]
                db.execute("""INSERT INTO fee_records (student_id,semester,total_fee,paid_amount,scholarship,
                    financial_assistance,due_date) VALUES (?,?,?,?,?,?,?)""",
                           (sid, s, total, round(total * (1 - pending), -2), row["scholarship"],
                            row["financial_assistance"], f"{y0 - back // 2}-{m0:02d}-28"))

            # monthly records move towards the current values; falling marks mean falling attendance
            slope = clip((row["current_marks"] - row["previous_marks"]) * 0.28 + r.normal(0, 0.8), -5, 3)
            worst = int(r.integers(2, 6))
            for k, (y, m) in enumerate(months):
                label = f"{y}-{m:02d}"
                days = sum(calendar.weekday(y, m, d) < 5 for d in range(1, calendar.monthrange(y, m)[1] + 1)) - int(r.integers(1, 4))
                if (y, m) == months[-1]:
                    days = max(3, min(days, sum(calendar.weekday(y, m, d) < 5 for d in range(1, date.today().day + 1))))
                share = clip(row["attendance_pct"] + slope * (k - 3.5) + r.normal(0, 2), 10, 100) / 100
                absent = days - round(days * share)
                run = 0 if absent == 0 else min(absent, int(row["consecutive_absence"]) if k == worst
                                                else int(r.integers(1, 3)))
                if k == worst and row["consecutive_absence"] > absent:
                    absent = run = min(days, int(row["consecutive_absence"]))
                db.execute("INSERT INTO attendance (student_id,month,working_days,present_days,max_consecutive_absence) VALUES (?,?,?,?,?)",
                           (sid, label, days, days - absent, run))
                level = 1 - slope * 0.035 * (4.5 - k)
                db.execute("""INSERT INTO student_engagement (student_id,month,lms_logins,library_visits,participation,
                    ontime_completion,extracurricular) VALUES (?,?,?,?,?,?,?)""",
                           (sid, label, int(clip(r.poisson(max(row["lms_logins"] * level, .5)), 0, 200)),
                            int(clip(r.poisson(max(row["library_visits"] * level, .2)), 0, 60)),
                            round(clip(row["participation"] * level + r.normal(0, .3), 0, 10), 1),
                            round(clip(row["ontime_completion"] * level + r.normal(0, 3), 0, 100), 1),
                            int(row["extracurricular"])))
    if load_registry("institutional"):
        backfill(months)


def backfill(months):
    """Run the active model month by month, then add a few example follow-ups."""
    with session() as db:
        everyone = students.ids(db)
        for position, (y, m) in enumerate(months):
            final = position == len(months) - 1
            stamp = now() if final else datetime(y, m, calendar.monthrange(y, m)[1], 17, 0).strftime("%Y-%m-%d %H:%M:%S")
            predict_students(db, everyone, None, f"{y}-{m:02d}", stamp, recommend=final)
        notes = [("Completed", "Met the student. The bus from his village is always late, so he misses the first hour."),
                 ("In progress", "Family cannot pay the pending fee now. Referred to the scholarship cell."),
                 ("Scheduled", "Marks dropped in two subjects. Planned remedial classes for mathematics."),
                 ("In progress", "Student is not interested in the course and wants career guidance.")]
        top = db.execute("""SELECT s.id, s.mentor_id, t.user_id FROM student_overview s JOIN teachers t ON t.id=s.mentor_id
                            WHERE s.risk_level='High' ORDER BY s.probability DESC LIMIT 24""").fetchall()
        today = date.today().isoformat()
        for i, row in enumerate(top[::2]):
            status, text = notes[i % len(notes)]
            topic, confidence = nlp.classify(text)
            db.execute("""INSERT INTO counselling_records (student_id,counsellor_id,session_date,status,remarks,
                topic,topic_confidence) VALUES (?,?,?,?,?,?,?)""", (row["id"], row["user_id"], today, status, text, topic, confidence))
            db.execute("""UPDATE intervention_recommendations SET status=?, reviewed_by=?, reviewed_at=?
                WHERE id=(SELECT id FROM intervention_recommendations WHERE student_id=? ORDER BY id LIMIT 1)""",
                       ("Approved" if i % 2 else "In progress", row["user_id"], now(), row["id"]))
        for i, text in enumerate(["I need information about the scholarship application and the last date.",
                                  "I am not able to follow the circuit theory classes. Can I get extra classes?",
                                  "The bus from my place is always late, so I miss the first period."]):
            sid = everyone[i * 37 + 4]
            topic, confidence = nlp.classify(text)
            db.execute("INSERT INTO support_requests (student_id,message,topic,topic_confidence) VALUES (?,?,?,?)",
                       (sid, text, topic, confidence))
