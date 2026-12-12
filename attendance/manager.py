"""SQLite attendance sessions, fail-closed marking, and minimal decision audit."""

from __future__ import annotations

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo
import csv
import json
import math
from pathlib import Path
import sqlite3
import secrets
from typing import Iterable
from typing import Any

from database.operations import _insert_audit, _require_role, connect, initialize_database
from security.paths import DATABASE_PATH as DEFAULT_DATABASE_PATH

REQUIRED_EVIDENCE = {
    "quality_passed": True,
    "recognition_status": "recognized",
    "motion_status": "live",
    "texture_status": "bona_fide",
    "combined_status": "eligible",
}


class AttendanceError(RuntimeError):
    """Raised when a session or attendance decision is invalid."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize_attendance(database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
    """Create session, record, and decision-audit tables without storing images."""
    initialize_database(database_path)
    with connect(database_path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS attendance_sessions (
                session_id TEXT PRIMARY KEY,
                course_id TEXT REFERENCES courses(course_id),
                course_section TEXT NOT NULL DEFAULT '',
                session_date TEXT NOT NULL DEFAULT '',
                started_at TEXT NOT NULL,
                closed_at TEXT
            );
            CREATE TABLE IF NOT EXISTS attendance (
                attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES attendance_sessions(session_id),
                student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                course_id TEXT REFERENCES courses(course_id) ON DELETE CASCADE,
                attendance_date TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                attendance_status TEXT NOT NULL DEFAULT 'present'
                    CHECK (attendance_status IN ('present', 'absent', 'excused', 'manual_review')),
                recognition_confidence REAL,
                liveness_decision TEXT NOT NULL DEFAULT '',
                reasons_json TEXT NOT NULL DEFAULT '[]',
                evidence_json TEXT NOT NULL DEFAULT '{}',
                person_processing_ms REAL NOT NULL DEFAULT 0,
                reviewed_by TEXT REFERENCES admin_users(admin_id) ON DELETE SET NULL,
                review_reason TEXT NOT NULL DEFAULT '',
                UNIQUE(session_id, student_id, course_id)
            );
            CREATE TABLE IF NOT EXISTS attendance_decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT REFERENCES attendance_sessions(session_id),
                track_id TEXT NOT NULL,
                candidate_student_id TEXT,
                decision_status TEXT NOT NULL,
                reasons_json TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                person_processing_ms REAL NOT NULL,
                frame_processing_ms REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_attendance_session ON attendance(session_id);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_once_session_student
                ON attendance(session_id, student_id);
            CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date);
            CREATE INDEX IF NOT EXISTS idx_attendance_course_student_date
                ON attendance(course_id, student_id, attendance_date);
            CREATE INDEX IF NOT EXISTS idx_attendance_decisions_session_time
                ON attendance_decisions(session_id, created_at);
            """
        )
        session_columns = {row[1] for row in db.execute("PRAGMA table_info(attendance_sessions)")}
        if "course_id" not in session_columns:
            db.execute("ALTER TABLE attendance_sessions ADD COLUMN course_id TEXT REFERENCES courses(course_id)")
        if "session_date" not in session_columns:
            db.execute("ALTER TABLE attendance_sessions ADD COLUMN session_date TEXT NOT NULL DEFAULT ''")
            db.execute("UPDATE attendance_sessions SET session_date = substr(started_at, 1, 10) WHERE session_date = ''")
        legacy = {row[1] for row in db.execute("PRAGMA table_info(attendance_records)")}
        if legacy:
            # Preserve older project attendance rows in the canonical table.
            db.execute(
                """INSERT OR IGNORE INTO attendance
                   (session_id, student_id, course_id, attendance_date, timestamp, attendance_status,
                    recognition_confidence, liveness_decision, reasons_json, evidence_json, person_processing_ms)
                   SELECT r.session_id, r.student_id, s.course_id, substr(r.marked_at, 1, 10), r.marked_at,
                          'present', r.recognition_score, r.motion_status || '+' || r.texture_status,
                          r.reasons_json, COALESCE(r.evidence_json, '{}'), r.person_processing_ms
                   FROM attendance_records r JOIN attendance_sessions s ON s.session_id = r.session_id"""
            )


def start_session(session_id: str, course_section: str = "",
                  database_path: str | Path = DEFAULT_DATABASE_PATH, course_id: str | None = None,
                  actor_admin_id: str | None = None) -> None:
    """Create an open class session. When supplied, course must be active."""
    value = session_id.strip()
    if not value:
        raise AttendanceError("Attendance session ID is required.")
    if not course_id:
        raise AttendanceError("A course ID is required to start an attendance session.")
    initialize_attendance(database_path)
    with connect(database_path) as db:
        actor_name = "system"
        if actor_admin_id:
            actor_name = _require_role(db, actor_admin_id, {"admin", "teacher"})["username"]
        course = db.execute("SELECT is_active FROM courses WHERE course_id = ?", (course_id,)).fetchone()
        if course is None or not course["is_active"]:
            raise AttendanceError("An active course is required to start this session.")
        try:
            now = _now()
            local_session_date = datetime.now(ZoneInfo("Asia/Karachi")).date().isoformat()
            db.execute("""INSERT INTO attendance_sessions
                (session_id, course_id, course_section, session_date, started_at)
                VALUES (?, ?, ?, ?, ?)""", (value, course_id, course_section.strip(), local_session_date, now))
            _insert_audit(db, "attendance.session_start", actor_name, actor_admin_id,
                          "attendance_session", value, {"course_id": course_id})
        except sqlite3.IntegrityError as exc:
            raise AttendanceError(f"Attendance session {value!r} already exists.") from exc


def close_session(session_id: str, database_path: str | Path = DEFAULT_DATABASE_PATH,
                  actor_admin_id: str | None = None) -> None:
    """Close a session so no further records can be added."""
    initialize_attendance(database_path)
    with connect(database_path) as db:
        actor_name = "system"
        if actor_admin_id:
            actor_name = _require_role(db, actor_admin_id, {"admin", "teacher"})["username"]
        cursor = db.execute("UPDATE attendance_sessions SET closed_at = ? WHERE session_id = ? AND closed_at IS NULL",
                            (_now(), session_id))
        if cursor.rowcount != 1:
            raise AttendanceError("Open attendance session was not found.")
        _insert_audit(db, "attendance.session_close", actor_name, actor_admin_id,
                      "attendance_session", session_id)


def session_is_open(session_id: str, database_path: str | Path = DEFAULT_DATABASE_PATH) -> bool:
    initialize_attendance(database_path)
    with connect(database_path) as db:
        row = db.execute("SELECT closed_at FROM attendance_sessions WHERE session_id = ?", (session_id,)).fetchone()
    return bool(row is not None and row["closed_at"] is None)


def record_decision_event(session_id: str | None, track_id: str, candidate_student_id: str | None,
                          decision_status: str, reasons: list[str], evidence: dict[str, Any],
                          person_processing_ms: float, frame_processing_ms: float,
                          database_path: str | Path = DEFAULT_DATABASE_PATH) -> int:
    """Append a transition-level audit event; no face pixels or embeddings are stored."""
    initialize_attendance(database_path)
    with connect(database_path) as db:
        if session_id is not None:
            session = db.execute("SELECT 1 FROM attendance_sessions WHERE session_id = ?", (session_id,)).fetchone()
            if session is None:
                raise AttendanceError(f"Unknown attendance session {session_id!r}.")
        cursor = db.execute(
            """INSERT INTO attendance_decisions
               (session_id, track_id, candidate_student_id, decision_status, reasons_json, evidence_json,
                person_processing_ms, frame_processing_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, track_id, candidate_student_id, decision_status,
             json.dumps(reasons, ensure_ascii=False), json.dumps(evidence, ensure_ascii=False, allow_nan=False),
             max(0.0, float(person_processing_ms)), max(0.0, float(frame_processing_ms)), _now()),
        )
        return int(cursor.lastrowid)


def mark_present(session_id: str, student_id: str, decision_metadata: dict[str, Any],
                  database_path: str | Path = DEFAULT_DATABASE_PATH) -> bool:
    """Insert attendance only if recognition, both liveness checks, and quality pass.

    Returns False for an already-marked student. Recognition by itself is never
    sufficient; every required signal is checked again at the persistence layer.
    """
    if not isinstance(decision_metadata, dict):
        raise AttendanceError("Complete evidence metadata is required to mark attendance.")
    failed = [key for key, expected in REQUIRED_EVIDENCE.items() if decision_metadata.get(key) != expected]
    if failed:
        raise AttendanceError("Attendance blocked: required evidence did not pass: " + ", ".join(failed))
    numeric_keys = ("recognition_score", "recognition_threshold", "motion_score",
                    "texture_score", "texture_threshold", "texture_uncertainty_margin")
    try:
        numeric = {key: float(decision_metadata[key]) for key in numeric_keys}
    except (KeyError, TypeError, ValueError) as exc:
        raise AttendanceError("Attendance blocked: calibrated scores and thresholds are required.") from exc
    if not all(math.isfinite(value) for value in numeric.values()):
        raise AttendanceError("Attendance blocked: evidence contains non-finite scores.")
    if numeric["recognition_score"] < numeric["recognition_threshold"]:
        raise AttendanceError("Attendance blocked: recognition score is below its calibrated threshold.")
    if numeric["motion_score"] < 0.5:
        raise AttendanceError("Attendance blocked: motion challenge score is insufficient.")
    if numeric["texture_score"] <= numeric["texture_threshold"] + numeric["texture_uncertainty_margin"]:
        raise AttendanceError("Attendance blocked: texture score did not clear the calibrated cutoff and uncertainty band.")
    if decision_metadata.get("motion_action") not in {"blink", "turn_left", "turn_right"}:
        raise AttendanceError("Attendance blocked: a valid motion challenge action is required.")
    initialize_attendance(database_path)
    with connect(database_path) as db:
        session = db.execute("SELECT closed_at, course_id, session_date FROM attendance_sessions WHERE session_id = ?", (session_id,)).fetchone()
        if session is None or session["closed_at"] is not None:
            raise AttendanceError("An open attendance session is required.")
        student = db.execute(
            "SELECT consent_given, synthetic, withdrawn_at, enrollment_status FROM students WHERE student_id = ?", (student_id,)
        ).fetchone()
        if (student is None or not student["consent_given"] or student["synthetic"] or
                student["withdrawn_at"] or student["enrollment_status"] != "active"):
            raise AttendanceError("An active, consented, real student record is required.")
        try:
            cursor = db.execute(
                """INSERT INTO attendance
                   (session_id, student_id, course_id, attendance_date, timestamp, attendance_status,
                    recognition_confidence, liveness_decision, reasons_json, evidence_json, person_processing_ms)
                   VALUES (?, ?, ?, ?, ?, 'present', ?, ?, ?, ?, ?)""",
                (session_id, student_id, session["course_id"], session["session_date"] or _now()[:10], _now(),
                 decision_metadata.get("recognition_score"),
                 decision_metadata["motion_status"] + "+" + decision_metadata["texture_status"],
                 json.dumps(decision_metadata.get("reasons", []), ensure_ascii=False),
                 json.dumps(decision_metadata, ensure_ascii=False, allow_nan=False),
                 max(0.0, float(decision_metadata.get("person_processing_ms", 0.0)))),
            )
        except sqlite3.IntegrityError as exc:
            if "UNIQUE" in str(exc).upper():
                return False
            raise AttendanceError(f"Attendance could not be written: {exc}") from exc
        return cursor.rowcount == 1


def get_attendance(session_id: str, database_path: str | Path = DEFAULT_DATABASE_PATH) -> list[dict]:
    """Return student/roll and timestamp for one session, without biometric data."""
    initialize_attendance(database_path)
    with connect(database_path) as db:
        rows = db.execute(
            """SELECT r.attendance_id, r.student_id, s.roll_no, s.full_name, s.course_section,
                      r.course_id, r.attendance_date, r.timestamp, r.attendance_status,
                      r.recognition_confidence, r.liveness_decision, r.person_processing_ms
               FROM attendance r JOIN students s ON s.student_id = r.student_id
               WHERE r.session_id = ? ORDER BY r.timestamp""",
            (session_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def search_attendance(database_path: str | Path = DEFAULT_DATABASE_PATH, *, attendance_date: str | None = None,
                      course_id: str | None = None, student_id: str | None = None,
                      actor_admin_id: str | None = None) -> list[dict]:
    """Filter attendance using bound parameters; results contain no biometric fields."""
    if attendance_date:
        try:
            date.fromisoformat(attendance_date)
        except ValueError as exc:
            raise ValueError("Date must use YYYY-MM-DD format.") from exc
    initialize_attendance(database_path)
    clauses, params = [], []
    for column, value in (("a.attendance_date", attendance_date), ("a.course_id", course_id), ("a.student_id", student_id)):
        if value:
            clauses.append(f"{column} = ?")
            params.append(value)
    query = """SELECT a.attendance_id, a.session_id, a.student_id, s.roll_no, s.full_name,
                      a.course_id, c.course_name, a.attendance_date, a.timestamp, a.attendance_status,
                      a.recognition_confidence, a.liveness_decision, a.reasons_json,
                      a.person_processing_ms, a.reviewed_by, a.review_reason
               FROM attendance a JOIN students s ON s.student_id = a.student_id
               LEFT JOIN courses c ON c.course_id = a.course_id"""
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY a.attendance_date DESC, a.timestamp DESC"
    with connect(database_path) as db:
        _require_role(db, actor_admin_id, {"admin", "teacher", "viewer"})
        return [dict(row) for row in db.execute(query, params).fetchall()]


def correct_attendance(attendance_id: int, status: str, reason: str, actor_admin_id: str,
                       database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
    """Correct a record through authorized review while retaining an audit trail."""
    allowed = {"present", "absent", "excused", "manual_review"}
    reason = " ".join(reason.strip().split())
    if status not in allowed or not reason:
        raise ValueError("A valid attendance status and correction reason are required.")
    initialize_attendance(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin", "teacher"})
        row = db.execute("SELECT attendance_status, student_id FROM attendance WHERE attendance_id = ?", (attendance_id,)).fetchone()
        if row is None:
            raise ValueError("Attendance record was not found.")
        old_status = row["attendance_status"]
        db.execute("""UPDATE attendance SET attendance_status = ?, reviewed_by = ?, review_reason = ?
                      WHERE attendance_id = ?""", (status, actor_admin_id, reason, attendance_id))
        _insert_audit(db, "attendance.manual_correction", actor["username"], actor_admin_id,
                      "attendance", str(attendance_id), {"student_id": row["student_id"],
                      "old_status": old_status, "new_status": status, "reason": reason})


def mark_manual_attendance(course_id: str, student_id: str, attendance_date: str, reason: str,
                           actor_admin_id: str, database_path: str | Path = DEFAULT_DATABASE_PATH) -> int:
    """Record a teacher-reviewed attendance fallback without using face data."""
    try:
        date.fromisoformat(attendance_date)
    except ValueError as exc:
        raise ValueError("Date must use YYYY-MM-DD format.") from exc
    reason = " ".join(reason.strip().split())
    if not reason:
        raise ValueError("A manual attendance reason is required.")
    initialize_attendance(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin", "teacher"})
        student = db.execute("""SELECT enrollment_status, withdrawn_at, synthetic
                                FROM students WHERE student_id=?""", (student_id,)).fetchone()
        course = db.execute("SELECT course_name FROM courses WHERE course_id=?", (course_id,)).fetchone()
        if not student or student["enrollment_status"] != "active" or student["withdrawn_at"] or student["synthetic"]:
            raise ValueError("An active real student roster record is required.")
        if not course:
            raise ValueError("Course ID was not found.")
        duplicate = db.execute("""SELECT attendance_id FROM attendance
                                 WHERE course_id=? AND student_id=? AND attendance_date=?""",
                               (course_id, student_id, attendance_date)).fetchone()
        if duplicate:
            raise ValueError("An attendance record already exists for this student, course, and date.")
        now = _now()
        session_id = f"MANUAL-{attendance_date}-{secrets.token_hex(6)}"
        db.execute("""INSERT INTO attendance_sessions
            (session_id, course_id, course_section, session_date, started_at, closed_at)
            VALUES (?, ?, '', ?, ?, ?)""", (session_id, course_id, attendance_date, now, now))
        cursor = db.execute("""INSERT INTO attendance
            (session_id, student_id, course_id, attendance_date, timestamp, attendance_status,
             recognition_confidence, liveness_decision, reasons_json, evidence_json,
             person_processing_ms, reviewed_by, review_reason)
            VALUES (?, ?, ?, ?, ?, 'present', NULL, 'manual_fallback', ?, ?, 0, ?, ?)""",
            (session_id, student_id, course_id, attendance_date, now, json.dumps([reason]),
             json.dumps({"source": "manual_fallback", "biometric_evidence_used": False}),
             actor_admin_id, reason))
        attendance_id = int(cursor.lastrowid)
        _insert_audit(db, "attendance.manual_fallback", actor["username"], actor_admin_id,
                      "attendance", str(attendance_id), {"course_id": course_id,
                      "student_id": student_id, "attendance_date": attendance_date, "reason": reason})
        return attendance_id


def export_attendance_csv(destination: str | Path, database_path: str | Path = DEFAULT_DATABASE_PATH, *,
                          actor_admin_id: str, attendance_date: str | None = None,
                          course_id: str | None = None, student_id: str | None = None) -> Path:
    """Export filtered attendance without biometrics, then audit the export."""
    initialize_attendance(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin", "teacher", "viewer"})
    records = search_attendance(database_path, attendance_date=attendance_date,
                                course_id=course_id, student_id=student_id, actor_admin_id=actor_admin_id)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = ["attendance_id", "session_id", "student_id", "roll_no", "full_name", "course_id",
              "course_name", "attendance_date", "timestamp", "attendance_status", "recognition_confidence",
              "liveness_decision", "person_processing_ms", "reviewed_by", "review_reason"]
    with target.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    with connect(database_path) as db:
        _insert_audit(db, "attendance.export", actor["username"], actor_admin_id, "attendance_export",
                      target.name, {"row_count": len(records), "filters": {"date": attendance_date,
                      "course_id": course_id, "student_id": student_id}})
    return target


def list_audit_logs(actor_admin_id: str, database_path: str | Path = DEFAULT_DATABASE_PATH,
                    limit: int = 500) -> list[dict]:
    """Return recent administrative audit fields to admins only."""
    if not 1 <= limit <= 5000:
        raise ValueError("Audit log limit must be between 1 and 5000.")
    initialize_attendance(database_path)
    with connect(database_path) as db:
        _require_role(db, actor_admin_id, {"admin"})
        return [dict(row) for row in db.execute(
            "SELECT audit_id, action, actor_admin_id, actor_username, timestamp, relevant_record_type, "
            "relevant_record_id, details_json FROM audit_logs ORDER BY audit_id DESC LIMIT ?", (limit,)
        ).fetchall()]


__all__ = ["AttendanceError", "close_session", "get_attendance", "initialize_attendance", "mark_present",
           "record_decision_event", "session_is_open", "start_session", "search_attendance",
           "correct_attendance", "export_attendance_csv", "list_audit_logs", "mark_manual_attendance"]
