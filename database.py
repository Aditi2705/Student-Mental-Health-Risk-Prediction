"""
Local persistence for Feature 4: Mental Health Tracking & Assessment History.

This module owns all SQLite access for the Student Mental Health Risk
Predictor. It is intentionally kept separate from `app.py` (no Streamlit
imports here) and from `explainability.py` / `recommendations.py` - it only
ever *stores and retrieves* what those modules already produced, and never
recomputes a prediction, a SHAP value, or a recommendation.

Database: `mental_health.db` (created next to this file on first run).
This is completely independent of `Student_Dataset.csv`, which remains the
untouched training data for the model.

Privacy note: the identifier used throughout is whatever anonymous ID the
student chooses in the app (see `app.py`). No name, email, or other
personally-identifying information is collected or stored here. History is
always looked up by exact ID match, so one student's records are never mixed
into another's - the isolation is only as strong as the student keeping their
own ID private, which the UI reminds them of.
"""

import math
import sqlite3
from datetime import datetime

import pandas as pd

DB_PATH = "mental_health.db"

# How long a repeat of the exact same inputs/result for the same student is
# treated as an accidental duplicate (e.g. a double click, or Streamlit
# re-running the script) rather than a genuine second assessment.
DEDUP_WINDOW_SECONDS = 10

# Raw model feature name -> SQLite column name. Keys must match
# `model.feature_names_in_` (see explainability.get_model_feature_names);
# this module never reorders, renames, drops, or adds to that set - it only
# gives each one a column to live in.
FEATURE_COLUMNS = {
    "Age": "age",
    "Gender": "gender",
    "Sleep_Hours": "sleep_hours",
    "Study_Hours": "study_hours",
    "Screen_Time_Hours": "screen_time_hours",
    "Academic_Stress_Level": "academic_stress_level",
    "Physical_Activity_Hours": "physical_activity_hours",
    "Family_Support_Level": "family_support_level",
    "Social_Interaction_Level": "social_interaction_level",
    "Financial_Stress_Level": "financial_stress_level",
}

_TABLE_COLUMNS = ", ".join(f"{col} REAL NOT NULL" for col in FEATURE_COLUMNS.values())


def _connect(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database(db_path=DB_PATH):
    """
    Create the `assessments` table if it does not already exist.

    Safe to call on every app start (including every Streamlit rerun) - it
    never touches existing rows, so a restart does not lose history.
    """
    with _connect(db_path) as conn:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS assessments (
                assessment_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id        TEXT    NOT NULL,
                created_at        TEXT    NOT NULL,
                risk_class        INTEGER NOT NULL,
                risk_label        TEXT    NOT NULL,
                risk_probability  REAL,
                {_TABLE_COLUMNS}
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_assessments_student_time "
            "ON assessments (student_id, created_at)"
        )
        conn.commit()


def _is_duplicate(conn, student_id, risk_class, column_values):
    """
    True if the most recent saved assessment for this student has identical
    risk class and identical inputs, and was saved within
    `DEDUP_WINDOW_SECONDS`. Used only to absorb accidental double-submits
    (e.g. a double click re-running the same prediction) - a genuine later
    assessment with the same values (e.g. a routine weekly check-in) is not
    blocked because the time window has long since passed.
    """
    row = conn.execute(
        "SELECT created_at, risk_class, " + ", ".join(FEATURE_COLUMNS.values()) +
        " FROM assessments WHERE student_id = ? ORDER BY created_at DESC, "
        "assessment_id DESC LIMIT 1",
        (student_id,),
    ).fetchone()
    if row is None:
        return None

    try:
        previous_time = datetime.fromisoformat(row["created_at"])
    except ValueError:
        return None
    elapsed = (datetime.now() - previous_time).total_seconds()
    if elapsed > DEDUP_WINDOW_SECONDS:
        return None

    if int(row["risk_class"]) != int(risk_class):
        return None

    for col, value in column_values.items():
        if not math.isclose(float(row[col]), float(value), rel_tol=1e-9, abs_tol=1e-9):
            return None

    return row


def save_assessment(
    student_id,
    feature_values,
    risk_class,
    risk_label,
    risk_probability=None,
    db_path=DB_PATH,
):
   
    student_id = (student_id or "").strip()
    if not student_id:
        raise ValueError("student_id is required to save an assessment")

    missing = set(FEATURE_COLUMNS) - set(feature_values)
    extra = set(feature_values) - set(FEATURE_COLUMNS)
    if missing or extra:
        raise ValueError(
            f"feature_values must contain exactly the 10 model features "
            f"(missing={sorted(missing)}, unexpected={sorted(extra)})"
        )

    column_values = {
        FEATURE_COLUMNS[raw_name]: float(value)
        for raw_name, value in feature_values.items()
    }

    with _connect(db_path) as conn:
        duplicate = _is_duplicate(conn, student_id, risk_class, column_values)
        if duplicate is not None:
            existing = conn.execute(
                "SELECT assessment_id FROM assessments WHERE student_id = ? "
                "ORDER BY created_at DESC, assessment_id DESC LIMIT 1",
                (student_id,),
            ).fetchone()
            return int(existing["assessment_id"])

        columns = ["student_id", "created_at", "risk_class", "risk_label", "risk_probability"]
        values = [
            student_id,
            datetime.now().isoformat(timespec="seconds"),
            int(risk_class),
            str(risk_label),
            None if risk_probability is None else float(risk_probability),
        ]
        for col, value in column_values.items():
            columns.append(col)
            values.append(value)

        placeholders = ", ".join("?" for _ in columns)
        cursor = conn.execute(
            f"INSERT INTO assessments ({', '.join(columns)}) VALUES ({placeholders})",
            values,
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_assessment_history(student_id, db_path=DB_PATH):
    """
    All saved assessments for one student, oldest first (chronological).

    Returns an empty DataFrame (with the right columns) if the student has
    no history yet. Never returns another student's rows.
    """
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM assessments WHERE student_id = ? ORDER BY created_at ASC, assessment_id ASC",
            conn,
            params=(student_id,),
        )
    return df


def get_latest_assessments(student_id, n=2, db_path=DB_PATH):
    """
    The `n` most recent assessments for one student, newest first - so
    row 0 is "current" and row 1 is "previous" for a simple comparison.
    """
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM assessments WHERE student_id = ? "
            "ORDER BY created_at DESC, assessment_id DESC LIMIT ?",
            conn,
            params=(student_id, int(n)),
        )
    return df
