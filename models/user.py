"""Login accounts and teachers."""
from werkzeug.security import check_password_hash, generate_password_hash

_DUMMY = generate_password_hash("not-a-real-password")


def get(db, user_id):
    return db.execute("SELECT * FROM users WHERE id=? AND is_active=1", (user_id,)).fetchone()


def authenticate(db, login, password):
    row = db.execute("SELECT * FROM users WHERE username=? OR email=?", (login, login)).fetchone()
    ok = check_password_hash(row["password_hash"] if row else _DUMMY, password)
    return row if row and ok and row["is_active"] else None


def set_password(db, user_id, password):
    db.execute("UPDATE users SET password_hash=? WHERE id=?", (generate_password_hash(password), user_id))


def teacher_by_user(db, user_id):
    return db.execute("""SELECT t.*, d.name AS department_name, d.code AS department_code FROM teachers t
                         JOIN departments d ON d.id=t.department_id WHERE t.user_id=?""", (user_id,)).fetchone()


def teachers(db):
    return db.execute(
        """SELECT t.*, u.full_name, u.email, u.username, u.is_active, d.code AS department_code,
                  (SELECT COUNT(*) FROM students s WHERE s.mentor_id=t.id) AS students
           FROM teachers t JOIN users u ON u.id=t.user_id JOIN departments d ON d.id=t.department_id
           ORDER BY d.code, u.full_name""").fetchall()


def create_teacher(db, data, password=None, password_hash=None):
    cur = db.execute(
        "INSERT INTO users (username,email,password_hash,full_name,role) VALUES (?,?,?,?,'teacher')",
        (data["username"], data["email"], password_hash or generate_password_hash(password), data["full_name"]))
    return db.execute(
        "INSERT INTO teachers (user_id,department_id,employee_no,designation,phone) VALUES (?,?,?,?,?)",
        (cur.lastrowid, data["department_id"], data["employee_no"], data.get("designation"),
         data.get("phone"))).lastrowid
