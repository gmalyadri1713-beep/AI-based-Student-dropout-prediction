"""Feature definitions for the two supported datasets.

institutional - the college's own records (attendance, marks, fees, engagement)
uci           - UCI "Predict Students' Dropout and Academic Success" (id 697)
"""

# column: (label, minimum, maximum, step, group, help text)
INSTITUTIONAL_FEATURES = {
    "age": ("Age", 16, 60, 1, "Personal", "years"),
    "year_of_study": ("Year of study", 1, 5, 1, "Personal", "1 to 5"),
    "first_generation": ("First-generation learner", 0, 1, 1, "Personal", "0 = no, 1 = yes"),
    "family_income_band": ("Family income band", 1, 4, 1, "Personal", "1 = lowest, 4 = highest"),
    "previous_marks": ("Previous semester marks", 0, 100, 0.1, "Academic", "%"),
    "current_marks": ("Current semester marks", 0, 100, 0.1, "Academic", "%"),
    "marks_change": ("Change in marks", -100, 100, 0.1, "Academic", "current minus previous"),
    "internal_marks": ("Internal assessment marks", 0, 100, 0.1, "Academic", "%"),
    "practical_marks": ("Practical examination marks", 0, 100, 0.1, "Academic", "%"),
    "arrears": ("Number of arrears", 0, 20, 1, "Academic", "subjects"),
    "assignment_pct": ("Assignment submission", 0, 100, 0.1, "Academic", "%"),
    "attendance_pct": ("Attendance", 0, 100, 0.1, "Attendance", "%"),
    "consecutive_absence": ("Longest consecutive absence", 0, 120, 1, "Attendance", "days"),
    "pending_fee_pct": ("Pending fees", 0, 100, 0.1, "Financial", "% of total fee"),
    "scholarship": ("Scholarship holder", 0, 1, 1, "Financial", "0 = no, 1 = yes"),
    "financial_assistance": ("Receives financial assistance", 0, 1, 1, "Financial", "0 = no, 1 = yes"),
    "lms_logins": ("LMS logins per month", 0, 200, 1, "Engagement", "logins"),
    "library_visits": ("Library visits per month", 0, 60, 1, "Engagement", "visits"),
    "participation": ("Classroom participation", 0, 10, 0.1, "Engagement", "score out of 10"),
    "ontime_completion": ("On-time assignment completion", 0, 100, 0.1, "Engagement", "%"),
    "extracurricular": ("Extracurricular activities", 0, 10, 1, "Engagement", "activities"),
}

# marks_change is derived, never typed in
DERIVED = {"marks_change"}
BINARY = {"first_generation", "scholarship", "financial_assistance"}

UCI_NUMERIC = [
    "application_order", "previous_qualification_grade", "admission_grade", "displaced",
    "educational_special_needs", "debtor", "tuition_fees_up_to_date", "scholarship_holder",
    "age_at_enrollment", "international", "daytime_evening_attendance",
    "curricular_units_1st_sem_credited", "curricular_units_1st_sem_enrolled",
    "curricular_units_1st_sem_evaluations", "curricular_units_1st_sem_approved",
    "curricular_units_1st_sem_grade", "curricular_units_1st_sem_without_evaluations",
    "curricular_units_2nd_sem_credited", "curricular_units_2nd_sem_enrolled",
    "curricular_units_2nd_sem_evaluations", "curricular_units_2nd_sem_approved",
    "curricular_units_2nd_sem_grade", "curricular_units_2nd_sem_without_evaluations",
    "unemployment_rate", "inflation_rate", "gdp",
]
UCI_CATEGORICAL = [
    "marital_status", "application_mode", "course", "previous_qualification",
    "mothers_qualification", "fathers_qualification", "mothers_occupation", "fathers_occupation",
]
# 'gender' and 'nacionality' are read but not used as predictors (see project report).
UCI_REQUIRED = [
    "course", "debtor", "tuition_fees_up_to_date", "scholarship_holder", "age_at_enrollment",
    "curricular_units_1st_sem_approved", "curricular_units_1st_sem_grade", "target",
]


def label_for(feature):
    if feature in INSTITUTIONAL_FEATURES:
        return INSTITUTIONAL_FEATURES[feature][0]
    text = feature.replace("_", " ")
    return (text[:1].upper() + text[1:]).replace("Gdp", "GDP").replace("mothers", "mother's")


def group_for(feature):
    if feature in INSTITUTIONAL_FEATURES:
        return INSTITUTIONAL_FEATURES[feature][4]
    if "curricular" in feature or "grade" in feature or "qualification" in feature:
        return "Academic"
    if feature in ("debtor", "tuition_fees_up_to_date", "scholarship_holder"):
        return "Financial"
    return "Personal"
