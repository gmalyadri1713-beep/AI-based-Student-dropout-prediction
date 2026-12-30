"""Generate the institutional training dataset.

Four hidden traits (ability, motivation, financial stress, personal strain) drive
every recorded column. The outcome is then drawn at random from a probability that
depends on the records, on threshold effects (attendance under 65 %, three or more
arrears), on combinations of problems, and on personal strain, which is never
written to the file. The result is overlapping classes, as in real records.

    python datasets/generate_dataset.py --rows 4000
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEPARTMENTS = ["CSE", "ECE", "EEE", "MECH", "CIVIL", "IT", "MBA"]


def generate(rows=4000, seed=42):
    r = np.random.default_rng(seed)
    n = rows
    ability, motivation, strain = r.normal(size=(3, n))
    income = r.choice([1, 2, 3, 4], n, p=[.28, .34, .26, .12])
    stress = 0.75 * r.normal(size=n) + 0.55 * (2.4 - income)
    motivation = motivation - 0.30 * strain - 0.20 * stress

    year = r.choice([1, 2, 3, 4], n, p=[.30, .27, .23, .20])
    age = np.clip(17 + year + r.poisson(0.8, n) + (r.random(n) < .05) * r.integers(3, 12, n), 17, 45)
    first_gen = (r.random(n) < np.array([0, .62, .45, .28, .14])[income]).astype(int)

    attendance = np.clip(80 + 8.5 * motivation - 3.2 * strain - 2.0 * stress + r.normal(0, 5, n), 22, 100)
    consecutive = np.clip(r.poisson(np.exp(0.5 + (82 - attendance) / 24)), 0, 45)
    assignment = np.clip(78 + 11 * motivation + 4 * ability + r.normal(0, 8, n), 5, 100)
    previous = np.clip(65 + 9 * ability + 3.5 * motivation + r.normal(0, 5, n), 18, 98)
    current = np.clip(previous + 2.6 * motivation - 2.4 * strain + 0.16 * (attendance - 80)
                      + r.normal(0, 4.5, n), 10, 99)
    internal = np.clip(0.55 * current + 0.25 * assignment + 13 + r.normal(0, 5, n), 8, 100)
    practical = np.clip(0.45 * current + 0.20 * attendance + 24 + r.normal(0, 5.5, n), 15, 100)
    arrears = np.clip(r.poisson(np.exp(0.15 + (58 - current) / 12.5)), 0, 12)

    pending = np.where(r.random(n) < 1 / (1 + np.exp(0.9 - 1.0 * stress)),
                       np.clip(r.beta(1.8, 2.2, n) * 100 + 7 * stress, 5, 100), 0)
    scholarship = (r.random(n) < 1 / (1 + np.exp(1.5 - 0.6 * ability - 0.35 * (3 - income)))).astype(int)
    assistance = (r.random(n) < 1 / (1 + np.exp(2.0 - 0.6 * (3 - income)))).astype(int)

    lms = np.clip(r.poisson(np.exp(3.0 + 0.32 * motivation)), 0, 120)
    library = np.clip(r.poisson(np.exp(1.35 + 0.28 * motivation + 0.15 * ability)), 0, 30)
    participation = np.clip(6 + 1.35 * motivation + 0.4 * ability + r.normal(0, 1, n), 0, 10)
    ontime = np.clip(assignment - r.gamma(2.0, 4.5, n), 0, 100)
    extra = np.clip(r.poisson(np.exp(0.15 + 0.25 * motivation)), 0, 8)

    z = (-3.75
         + 0.050 * (80 - attendance) + 0.9 * (attendance < 65)
         + 0.030 * (62 - current) - 0.045 * (current - previous)
         + 0.22 * arrears + 0.8 * (arrears >= 3)
         + 0.013 * pending + 0.035 * consecutive
         + 0.012 * (75 - assignment) + 0.10 * (6 - participation) + 0.010 * (20 - lms)
         + 0.35 * first_gen - 0.55 * scholarship - 0.40 * assistance + 0.18 * (2.4 - income)
         + 0.030 * (age - 20) + 0.30 * (year == 1)
         + 1.0 * ((pending > 50) & (attendance < 75))
         + 0.8 * ((arrears >= 2) & (current - previous < -4))
         + 0.75 * strain)
    dropout = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)

    frame = pd.DataFrame({
        "student_ref": [f"TR{i:05d}" for i in range(1, n + 1)],
        "gender": r.choice(["Female", "Male"], n, p=[.47, .53]),
        "department": r.choice(DEPARTMENTS, n, p=[.24, .17, .12, .16, .12, .13, .06]),
        "age": age, "year_of_study": year, "first_generation": first_gen,
        "family_income_band": income, "previous_marks": previous.round(1),
        "current_marks": current.round(1), "internal_marks": internal.round(1),
        "practical_marks": practical.round(1), "arrears": arrears,
        "assignment_pct": assignment.round(1), "attendance_pct": attendance.round(1),
        "consecutive_absence": consecutive, "pending_fee_pct": pending.round(1),
        "scholarship": scholarship, "financial_assistance": assistance, "lms_logins": lms,
        "library_visits": library, "participation": participation.round(1),
        "ontime_completion": ontime.round(1), "extracurricular": extra, "dropout": dropout,
    })
    return frame


def with_missing(frame, seed=7):
    """Blank about 1.5 % of some cells, as happens in office records."""
    r = np.random.default_rng(seed)
    frame = frame.copy()
    for col in ("practical_marks", "library_visits", "participation", "lms_logins", "internal_marks"):
        frame[col] = frame[col].astype(float)
        frame.loc[r.random(len(frame)) < .015, col] = np.nan
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = with_missing(generate(args.rows, args.seed))
    target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "institutional_students.csv")
    data.to_csv(target, index=False)
    print(f"Saved {len(data)} rows to {target}; dropout rate {data.dropout.mean():.1%}")
