"""SQLite persistence for student enrollment and dataset metadata."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
from typing import Iterator
from security.paths import DATABASE_PATH as DEFAULT_DATABASE_PATH, STORAGE_ROOT, prepare_private_storage


@contextmanager
def connect(database_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Yield a foreign-key-enabled SQLite connection and always close it."""
    path = Path(database_path)
    if path.expanduser().resolve().is_relative_to(STORAGE_ROOT):
        prepare_private_storage()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA secure_delete = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path: str | Path) -> None:
    """Create the enrollment and dataset metadata tables if missing."""
    with connect(database_path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                roll_no TEXT,
                full_name TEXT NOT NULL,
                course_section TEXT NOT NULL DEFAULT '',
                consent_given INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
                consent_recorded_at TEXT,
                consent_reference TEXT NOT NULL DEFAULT '',
                retention_until TEXT,
                synthetic INTEGER NOT NULL DEFAULT 0 CHECK (synthetic IN (0, 1)),
                created_at TEXT NOT NULL,
                enrollment_date TEXT NOT NULL DEFAULT '',
                enrollment_status TEXT NOT NULL DEFAULT 'active',
                withdrawn_at TEXT
            );
            CREATE TABLE IF NOT EXISTS image_samples (
                sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                relative_path TEXT NOT NULL UNIQUE,
                sha256 TEXT NOT NULL UNIQUE,
                perceptual_hash TEXT,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                blur_score REAL,
                variation_tags TEXT NOT NULL DEFAULT '',
                captured_at TEXT NOT NULL,
                raw_retained INTEGER NOT NULL DEFAULT 1 CHECK (raw_retained IN (0, 1))
            );
            CREATE INDEX IF NOT EXISTS idx_image_samples_student ON image_samples(student_id);
            CREATE TABLE IF NOT EXISTS dataset_samples (
                sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
                split TEXT NOT NULL CHECK (split IN ('test', 'unknown', 'spoof')),
                category TEXT NOT NULL,
                relative_path TEXT NOT NULL UNIQUE,
                sha256 TEXT NOT NULL UNIQUE,
                label TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                authorized INTEGER NOT NULL DEFAULT 0 CHECK (authorized IN (0, 1)),
                added_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS courses (
                course_id TEXT PRIMARY KEY,
                course_name TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS admin_users (
                admin_id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('admin', 'teacher', 'viewer')),
                is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
                created_at TEXT NOT NULL,
                last_login_at TEXT
            );
            CREATE TABLE IF NOT EXISTS audit_logs (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                actor_admin_id TEXT REFERENCES admin_users(admin_id) ON DELETE SET NULL,
                actor_username TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                relevant_record_type TEXT,
                relevant_record_id TEXT,
                details_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS app_settings (
                setting_key TEXT PRIMARY KEY,
                setting_value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                updated_by TEXT REFERENCES admin_users(admin_id) ON DELETE SET NULL
            );
            CREATE TABLE IF NOT EXISTS consent_records (
                consent_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                policy_version TEXT NOT NULL,
                collected_data TEXT NOT NULL,
                purpose TEXT NOT NULL,
                retention_summary TEXT NOT NULL,
                authorized_access TEXT NOT NULL,
                withdrawal_instructions TEXT NOT NULL,
                consent_reference TEXT NOT NULL,
                retain_raw_images INTEGER NOT NULL DEFAULT 0 CHECK (retain_raw_images IN (0, 1)),
                recorded_at TEXT NOT NULL,
                recorded_by TEXT REFERENCES admin_users(admin_id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_logs_timestamp ON audit_logs(timestamp);
            CREATE INDEX IF NOT EXISTS idx_audit_logs_record ON audit_logs(relevant_record_type, relevant_record_id);
            """
        )
        image_columns = {row[1] for row in db.execute("PRAGMA table_info(image_samples)")}
        if "variation_tags" not in image_columns:
            db.execute("ALTER TABLE image_samples ADD COLUMN variation_tags TEXT NOT NULL DEFAULT ''")
        if "raw_retained" not in image_columns:
            db.execute("ALTER TABLE image_samples ADD COLUMN raw_retained INTEGER NOT NULL DEFAULT 1")
        student_columns = {row[1] for row in db.execute("PRAGMA table_info(students)")}
        if "roll_no" not in student_columns:
            db.execute("ALTER TABLE students ADD COLUMN roll_no TEXT")
        if "enrollment_date" not in student_columns:
            db.execute("ALTER TABLE students ADD COLUMN enrollment_date TEXT NOT NULL DEFAULT ''")
            db.execute("UPDATE students SET enrollment_date = created_at WHERE enrollment_date = ''")
        if "enrollment_status" not in student_columns:
            db.execute("ALTER TABLE students ADD COLUMN enrollment_status TEXT NOT NULL DEFAULT 'active'")
        if "retain_raw_images" not in student_columns:
            db.execute("ALTER TABLE students ADD COLUMN retain_raw_images INTEGER NOT NULL DEFAULT 0")
        db.execute(
            "UPDATE students SET enrollment_status = 'withdrawn' "
            "WHERE withdrawn_at IS NOT NULL AND enrollment_status = 'active'"
        )
        db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_students_roll_no "
            "ON students(roll_no) WHERE roll_no IS NOT NULL AND roll_no != ''"
        )
        # Existing schemas required these metrics; imported legacy images may not
        # have passed the image-quality analyzer yet. Rebuild only when required.
        image_info = {row[1]: row[3] for row in db.execute("PRAGMA table_info(image_samples)")}
        if image_info.get("perceptual_hash", 0) or image_info.get("blur_score", 0):
            db.execute("ALTER TABLE image_samples RENAME TO image_samples_old")
            db.execute(
                """CREATE TABLE image_samples (
                    sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                    relative_path TEXT NOT NULL UNIQUE,
                    sha256 TEXT NOT NULL UNIQUE,
                    perceptual_hash TEXT,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    blur_score REAL,
                    variation_tags TEXT NOT NULL DEFAULT '',
                    captured_at TEXT NOT NULL,
                    raw_retained INTEGER NOT NULL DEFAULT 1 CHECK (raw_retained IN (0, 1))
                )"""
            )
            db.execute(
                """INSERT INTO image_samples
                   (sample_id, student_id, relative_path, sha256, perceptual_hash, width, height, blur_score, variation_tags, captured_at, raw_retained)
                   SELECT sample_id, student_id, relative_path, sha256, perceptual_hash, width, height, blur_score,
                          variation_tags, captured_at, COALESCE(raw_retained, 1) FROM image_samples_old"""
            )
            db.execute("DROP TABLE image_samples_old")
            db.execute("CREATE INDEX IF NOT EXISTS idx_image_samples_student ON image_samples(student_id)")
        dataset_columns = {row[1] for row in db.execute("PRAGMA table_info(dataset_samples)")}
        if "authorized" not in dataset_columns:
            db.execute("ALTER TABLE dataset_samples ADD COLUMN authorized INTEGER NOT NULL DEFAULT 0")
    try:
        os.chmod(Path(database_path), 0o600)
    except OSError:
        # On Windows, filesystem ACLs are the authoritative access control.
        pass


def list_students(database_path: str | Path, include_withdrawn: bool = False) -> list[dict]:
    """Return registered student metadata without biometric content."""
    initialize_database(database_path)
    query = "SELECT * FROM students"
    if not include_withdrawn:
        query += " WHERE withdrawn_at IS NULL"
    query += " ORDER BY student_id"
    with connect(database_path) as db:
        return [dict(row) for row in db.execute(query).fetchall()]


def add_student(student_id: str, name: str, database_path: str | Path,
                *, actor_admin_id: str, consent_given: bool = False,
                consent_reference: str = "", course_section: str = "", roll_no: str = "",
                synthetic: bool = False, retain_raw_images: bool = False) -> None:
    """Register student metadata; biometric enrollment is a separate consented step."""
    student_id, name = student_id.strip(), " ".join(name.split())
    if not student_id or not name:
        raise ValueError("Student ID and name are required.")
    if consent_given and not synthetic and not consent_reference.strip():
        raise ValueError("A secure reference to the signed consent form is required.")
    if retain_raw_images and not consent_given:
        raise ValueError("Retaining raw images requires explicit written biometric consent.")
    now = _now()
    initialize_database(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin"})
        try:
            db.execute("""INSERT INTO students
                (student_id, roll_no, full_name, course_section, consent_given, consent_recorded_at,
                 consent_reference, synthetic, created_at, enrollment_date, enrollment_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active')""",
                (student_id, roll_no.strip() or None, name, course_section.strip(), int(consent_given),
                 now if consent_given else None, consent_reference.strip(), int(synthetic), now, now[:10]))
        except sqlite3.IntegrityError as exc:
            raise ValueError("Student ID or roll number is already registered.") from exc
        _insert_audit(db, "student.add", actor["username"], actor_admin_id, "student", student_id,
                      {"synthetic": bool(synthetic), "consent_given": bool(consent_given)})
        if consent_given and not synthetic:
            _insert_consent_record(db, student_id, consent_reference.strip(), bool(retain_raw_images),
                                   actor_admin_id, now)


def delete_student_data(student_id: str, database_path: str | Path,
                        *, actor_admin_id: str) -> None:
    """Delete student row and cascading templates/attendance; scrub residual references."""
    initialize_database(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin"})
        row = db.execute("SELECT student_id FROM students WHERE student_id = ?", (student_id,)).fetchone()
        if row is None:
            raise ValueError("Student ID was not found.")
        # Optional feature tables are created by their owning modules.
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='attendance_decisions'").fetchone():
            db.execute("DELETE FROM attendance_decisions WHERE candidate_student_id = ?", (student_id,))
        db.execute("DELETE FROM dataset_samples WHERE label = ?", (student_id,))
        db.execute("UPDATE audit_logs SET relevant_record_id = NULL WHERE relevant_record_type = 'student' AND relevant_record_id = ?", (student_id,))
        # Keep the audit event but remove any embedded student identifier from old detail payloads.
        for audit in db.execute("SELECT audit_id, details_json FROM audit_logs").fetchall():
            try:
                details = json.loads(audit["details_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            changed = False
            if isinstance(details, dict):
                for key, value in list(details.items()):
                    if value == student_id:
                        details[key] = "[deleted]"
                        changed = True
            if changed:
                db.execute("UPDATE audit_logs SET details_json = ? WHERE audit_id = ?",
                           (json.dumps(details, ensure_ascii=False), audit["audit_id"]))
        db.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        _insert_audit(db, "student.delete", actor["username"], actor_admin_id, "student", None,
                      {"deletion_completed": True})


def list_images(database_path: str | Path) -> list[dict]:
    """Return enrolled image metadata."""
    initialize_database(database_path)
    with connect(database_path) as db:
        return [dict(row) for row in db.execute("SELECT * FROM image_samples ORDER BY student_id, sample_id")]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_password(password: str) -> str:
    """Return an encoded salted scrypt password hash; never persist plaintext."""
    if not isinstance(password, str) or len(password) < 12:
        raise ValueError("Admin passwords must contain at least 12 characters.")
    salt = secrets.token_bytes(16)
    n, r, p = 1 << 14, 8, 1
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, n_text, r_text, p_text, salt_text, digest_text = encoded.split("$")
        if scheme != "scrypt":
            return False
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=bytes.fromhex(salt_text), n=int(n_text), r=int(r_text),
            p=int(p_text), dklen=len(bytes.fromhex(digest_text)),
        )
        return hmac.compare_digest(actual.hex(), digest_text)
    except (ValueError, TypeError, MemoryError):
        return False


def _public_admin(row: sqlite3.Row) -> dict:
    """Expose account fields except password hashes."""
    return {key: row[key] for key in ("admin_id", "username", "role", "is_active", "created_at", "last_login_at")}


def _require_role(db: sqlite3.Connection, actor_admin_id: str | None,
                  allowed_roles: set[str]) -> sqlite3.Row:
    if not actor_admin_id:
        raise PermissionError("An authenticated admin user is required for this action.")
    row = db.execute(
        "SELECT admin_id, username, role, is_active FROM admin_users WHERE admin_id = ?",
        (actor_admin_id,),
    ).fetchone()
    if row is None or not row["is_active"] or row["role"] not in allowed_roles:
        raise PermissionError("Your admin role is not authorized for this action.")
    return row


def _insert_audit(db: sqlite3.Connection, action: str, actor_username: str,
                  actor_admin_id: str | None = None, record_type: str | None = None,
                  record_id: str | None = None, details: dict | None = None) -> int:
    cursor = db.execute(
        """INSERT INTO audit_logs
           (action, actor_admin_id, actor_username, timestamp, relevant_record_type, relevant_record_id, details_json)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (action, actor_admin_id, actor_username, _now(), record_type, record_id,
         json.dumps(details or {}, ensure_ascii=False, allow_nan=False)),
    )
    return int(cursor.lastrowid)


def _insert_consent_record(db: sqlite3.Connection, student_id: str, consent_reference: str,
                           retain_raw_images: bool, actor_admin_id: str, recorded_at: str,
                           retention_summary: str = "Per student retention date; expired data requires admin cleanup.") -> int:
    """Persist which version and terms the signed consent record acknowledged."""
    cursor = db.execute("""INSERT INTO consent_records
        (student_id, policy_version, collected_data, purpose, retention_summary, authorized_access,
         withdrawal_instructions, consent_reference, retain_raw_images, recorded_at, recorded_by)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (student_id, "attendance-biometric-consent-v1",
         "student identity, consent reference, face images only during enrollment, encrypted SFace templates, attendance metadata",
         "local university attendance verification and documented academic evaluation",
         retention_summary,
         "authorized administrators and assigned teachers; biometric templates are not shown in the dashboard",
         "student contacts the department administrator or privacy contact to withdraw and request deletion",
         consent_reference, int(retain_raw_images), recorded_at, actor_admin_id))
    return int(cursor.lastrowid)


def record_audit_log(action: str, actor_admin_id: str | None = None,
                     record_type: str | None = None, record_id: str | None = None,
                     details: dict | None = None, actor_username: str | None = None,
                     database_path: str | Path = DEFAULT_DATABASE_PATH) -> int:
    """Append an audit event without recording passwords, images, or embeddings."""
    initialize_database(database_path)
    with connect(database_path) as db:
        username = actor_username or "system"
        if actor_admin_id:
            actor = db.execute("SELECT username FROM admin_users WHERE admin_id = ?", (actor_admin_id,)).fetchone()
            if actor is None:
                raise PermissionError("Audit actor was not found.")
            username = actor["username"]
        return _insert_audit(db, action, username, actor_admin_id, record_type, record_id, details)


def create_admin_user(username: str, password: str, role: str = "admin",
                      actor_admin_id: str | None = None,
                      database_path: str | Path = DEFAULT_DATABASE_PATH) -> dict:
    """Create a role-based account; first account is the one-time bootstrap admin."""
    username = " ".join(username.strip().split())
    if not 3 <= len(username) <= 64:
        raise ValueError("Username must be 3–64 characters.")
    if role not in {"admin", "teacher", "viewer"}:
        raise ValueError("Role must be admin, teacher, or viewer.")
    encoded = _hash_password(password)
    initialize_database(database_path)
    with connect(database_path) as db:
        admin_count = db.execute("SELECT COUNT(*) FROM admin_users").fetchone()[0]
        if admin_count:
            actor = _require_role(db, actor_admin_id, {"admin"})
            actor_name = actor["username"]
        else:
            if actor_admin_id is not None:
                raise PermissionError("No active admin exists for the bootstrap operation.")
            actor_name = "bootstrap"
        admin_id = secrets.token_hex(16)
        try:
            db.execute(
                "INSERT INTO admin_users(admin_id, username, password_hash, role, is_active, created_at) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                (admin_id, username, encoded, role, _now()),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("That username is already in use.") from exc
        _insert_audit(db, "admin.create", actor_name, actor_admin_id, "admin_user", admin_id,
                      {"username": username, "role": role})
        row = db.execute("SELECT * FROM admin_users WHERE admin_id = ?", (admin_id,)).fetchone()
    return _public_admin(row)


def authenticate_admin(username: str, password: str,
                       database_path: str | Path = DEFAULT_DATABASE_PATH) -> dict | None:
    """Verify scrypt password; record login outcome and never return the hash."""
    username = username.strip()
    initialize_database(database_path)
    with connect(database_path) as db:
        row = db.execute("SELECT * FROM admin_users WHERE username = ? COLLATE NOCASE", (username,)).fetchone()
        valid = bool(row and row["is_active"] and _verify_password(password, row["password_hash"]))
        if valid:
            db.execute("UPDATE admin_users SET last_login_at = ? WHERE admin_id = ?", (_now(), row["admin_id"]))
            _insert_audit(db, "admin.login", row["username"], row["admin_id"], "admin_user", row["admin_id"])
            updated = db.execute("SELECT * FROM admin_users WHERE admin_id = ?", (row["admin_id"],)).fetchone()
            return _public_admin(updated)
        _insert_audit(db, "admin.login_failed", username or "unknown", None, "admin_user", None)
    return None


def list_admin_users(actor_admin_id: str,
                     database_path: str | Path = DEFAULT_DATABASE_PATH) -> list[dict]:
    initialize_database(database_path)
    with connect(database_path) as db:
        _require_role(db, actor_admin_id, {"admin"})
        rows = db.execute("SELECT * FROM admin_users ORDER BY username COLLATE NOCASE").fetchall()
    return [_public_admin(row) for row in rows]


def set_admin_active(admin_id: str, is_active: bool, actor_admin_id: str,
                     database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
    initialize_database(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin"})
        target = db.execute("SELECT username FROM admin_users WHERE admin_id = ?", (admin_id,)).fetchone()
        if target is None:
            raise ValueError("Admin account was not found.")
        if admin_id == actor_admin_id and not is_active:
            raise PermissionError("An admin cannot deactivate their own active account.")
        db.execute("UPDATE admin_users SET is_active = ? WHERE admin_id = ?", (int(is_active), admin_id))
        _insert_audit(db, "admin.activate" if is_active else "admin.deactivate", actor["username"],
                      actor_admin_id, "admin_user", admin_id, {"username": target["username"]})


def add_course(course_id: str, course_name: str, actor_admin_id: str,
               database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
    course_id, course_name = course_id.strip(), " ".join(course_name.strip().split())
    if not course_id or not course_name:
        raise ValueError("Course ID and course name are required.")
    initialize_database(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin"})
        try:
            db.execute("INSERT INTO courses(course_id, course_name, is_active, created_at) VALUES (?, ?, 1, ?)",
                       (course_id, course_name, _now()))
        except sqlite3.IntegrityError as exc:
            raise ValueError("Course ID is already registered.") from exc
        _insert_audit(db, "course.create", actor["username"], actor_admin_id,
                      "course", course_id, {"course_name": course_name})


def list_courses(database_path: str | Path = DEFAULT_DATABASE_PATH,
                 active_only: bool = True) -> list[dict]:
    initialize_database(database_path)
    query = "SELECT course_id, course_name, is_active, created_at FROM courses"
    if active_only:
        query += " WHERE is_active = 1"
    query += " ORDER BY course_id"
    with connect(database_path) as db:
        return [dict(row) for row in db.execute(query).fetchall()]


def update_course(course_id: str, course_name: str, is_active: bool, actor_admin_id: str,
                  database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
    course_name = " ".join(course_name.strip().split())
    if not course_name:
        raise ValueError("Course name is required.")
    initialize_database(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin"})
        cursor = db.execute("UPDATE courses SET course_name = ?, is_active = ? WHERE course_id = ?",
                            (course_name, int(is_active), course_id))
        if cursor.rowcount != 1:
            raise ValueError("Course ID was not found.")
        _insert_audit(db, "course.update", actor["username"], actor_admin_id, "course", course_id,
                      {"course_name": course_name, "is_active": bool(is_active)})


def get_app_settings(database_path: str | Path = DEFAULT_DATABASE_PATH) -> dict[str, str]:
    """Read non-secret application settings; the biometric key is never stored here."""
    initialize_database(database_path)
    with connect(database_path) as db:
        return {row["setting_key"]: row["setting_value"] for row in db.execute(
            "SELECT setting_key, setting_value FROM app_settings").fetchall()}


def set_app_setting(setting_key: str, setting_value: str, actor_admin_id: str,
                    database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
    """Save allowlisted retention or calibrated-threshold controls as an admin."""
    allowed = {"recognition_threshold_floor", "default_retention_days"}
    if setting_key not in allowed:
        raise ValueError("Unsupported application setting.")
    value = setting_value.strip()
    if setting_key == "recognition_threshold_floor":
        try:
            numeric = float(value)
        except ValueError as exc:
            raise ValueError("Recognition threshold must be numeric.") from exc
        if not -1.0 <= numeric <= 1.0:
            raise ValueError("Recognition threshold must be from -1 to 1.")
        value = str(numeric)
    else:
        try:
            days = int(value)
        except ValueError as exc:
            raise ValueError("Retention days must be a whole number.") from exc
        if not 0 <= days <= 3650:
            raise ValueError("Retention days must be from 0 to 3650; zero means no default expiry.")
        value = str(days)
    initialize_database(database_path)
    with connect(database_path) as db:
        actor = _require_role(db, actor_admin_id, {"admin"})
        if setting_key == "recognition_threshold_floor":
            calibration_path = Path(__file__).resolve().parents[1] / "recognition" / "calibrated_threshold.json"
            if not calibration_path.exists():
                raise ValueError("Calibrate recognition using held-out validation data before configuring its threshold.")
            try:
                calibrated = float(json.loads(calibration_path.read_text(encoding="utf-8"))["threshold"])
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError("The current calibrated threshold file is invalid.") from exc
            if float(value) < calibrated:
                raise ValueError(f"Configured threshold must be at least the calibrated baseline ({calibrated:.4f}).")
        db.execute("""INSERT INTO app_settings(setting_key, setting_value, updated_at, updated_by)
                      VALUES (?, ?, ?, ?) ON CONFLICT(setting_key) DO UPDATE SET
                      setting_value=excluded.setting_value, updated_at=excluded.updated_at,
                      updated_by=excluded.updated_by""", (setting_key, value, _now(), actor_admin_id))
        _insert_audit(db, "settings.update", actor["username"], actor_admin_id, "app_setting", setting_key,
                      {"value": value})


__all__ = [
    "add_course", "add_student", "authenticate_admin", "connect", "create_admin_user", "delete_student_data", "initialize_database",
    "list_admin_users", "list_courses", "list_images", "list_students", "record_audit_log",
    "set_admin_active", "update_course", "get_app_settings", "set_app_setting",
]
