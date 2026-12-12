"""Database service tests using isolated temporary SQLite files."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import tempfile
import unittest

from attendance.manager import (
    AttendanceError, close_session, correct_attendance, export_attendance_csv,
    get_attendance, initialize_attendance, list_audit_logs, mark_present,
    record_decision_event, search_attendance, session_is_open, start_session,
)
from database.operations import (
    add_course, add_student, authenticate_admin, connect, create_admin_user,
    delete_student_data, initialize_database, list_admin_users, list_courses,
    list_images, list_students, record_audit_log, set_admin_active, update_course,
)


class DatabaseOperationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db = self.root / "test.sqlite3"
        initialize_database(self.db)
        initialize_attendance(self.db)
        self.admin = create_admin_user("rootadmin", "a-long-development-password", database_path=self.db)
        self.teacher = create_admin_user("teacher1", "another-long-password", "teacher",
                                         self.admin["admin_id"], self.db)
        self.viewer = create_admin_user("viewer1", "yet-another-password", "viewer",
                                        self.admin["admin_id"], self.db)

    def tearDown(self):
        self.temp.cleanup()

    def add_test_student(self, sid="STU-1"):
        add_student(sid, "Sample Student", self.db, actor_admin_id=self.admin["admin_id"],
                    consent_given=True, consent_reference="signed consent held by supervisor", roll_no="084")

    def evidence(self):
        return {"quality_passed": True, "recognition_status": "recognized", "motion_status": "live",
                "motion_score": .9, "motion_action": "blink", "texture_status": "bona_fide",
                "texture_score": .9, "texture_threshold": .5, "texture_uncertainty_margin": .1,
                "combined_status": "eligible", "recognition_score": .9, "recognition_threshold": .7,
                "reasons": [], "person_processing_ms": 12}

    def test_student_add_list_consent_validation_and_duplicate(self):
        self.add_test_student()
        self.assertEqual(list_students(self.db)[0]["full_name"], "Sample Student")
        self.assertEqual(list_images(self.db), [])
        with self.assertRaises(ValueError):
            add_student("NO-CONSENT", "No Consent", self.db, actor_admin_id=self.admin["admin_id"])
        with self.assertRaises(ValueError):
            self.add_test_student()
        with self.assertRaises(PermissionError):
            add_student("NO-ROLE", "No Role", self.db, actor_admin_id=self.viewer["admin_id"], consent_given=True,
                        consent_reference="consent")

    def test_course_crud_and_audit(self):
        add_course("CS501", "Artificial Intelligence", self.admin["admin_id"], self.db)
        self.assertEqual(list_courses(self.db)[0]["course_name"], "Artificial Intelligence")
        update_course("CS501", "AI", False, self.admin["admin_id"], self.db)
        self.assertEqual(list_courses(self.db), [])
        self.assertEqual(list_courses(self.db, active_only=False)[0]["is_active"], 0)

    def test_admin_hash_auth_role_list_and_deactivate(self):
        self.assertNotIn("password_hash", self.admin)
        self.assertIsNotNone(authenticate_admin("ROOTADMIN", "a-long-development-password", self.db))
        self.assertIsNone(authenticate_admin("rootadmin", "wrong password", self.db))
        self.assertEqual(len(list_admin_users(self.admin["admin_id"], self.db)), 3)
        with self.assertRaises(PermissionError):
            list_admin_users(self.teacher["admin_id"], self.db)
        with self.assertRaises(ValueError):
            create_admin_user("weak", "short", database_path=self.db)
        with self.assertRaises(ValueError):
            create_admin_user("rootadmin", "a-long-development-password", "teacher",
                              self.admin["admin_id"], self.db)
        set_admin_active(self.viewer["admin_id"], False, self.admin["admin_id"], self.db)
        self.assertIsNone(authenticate_admin("viewer1", "yet-another-password", self.db))

    def test_sessions_mark_duplicate_close_and_search(self):
        self.add_test_student()
        add_course("CS501", "Artificial Intelligence", self.admin["admin_id"], self.db)
        start_session("S-1", "BSCS-5", self.db, course_id="CS501", actor_admin_id=self.teacher["admin_id"])
        self.assertTrue(session_is_open("S-1", self.db))
        self.assertTrue(mark_present("S-1", "STU-1", self.evidence(), self.db))
        self.assertFalse(mark_present("S-1", "STU-1", self.evidence(), self.db))
        rows = search_attendance(self.db, course_id="CS501", student_id="STU-1",
                                 actor_admin_id=self.teacher["admin_id"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(get_attendance("S-1", self.db)), 1)
        with self.assertRaises(AttendanceError):
            mark_present("S-1", "STU-1", {"recognition_status": "recognized"}, self.db)
        close_session("S-1", self.db, actor_admin_id=self.teacher["admin_id"])
        self.assertFalse(session_is_open("S-1", self.db))
        with self.assertRaises(AttendanceError):
            mark_present("S-1", "STU-1", self.evidence(), self.db)

    def test_manual_correction_export_and_audit(self):
        self.add_test_student()
        add_course("CS501", "Artificial Intelligence", self.admin["admin_id"], self.db)
        start_session("S-1", "", self.db, course_id="CS501")
        mark_present("S-1", "STU-1", self.evidence(), self.db)
        row = search_attendance(self.db, actor_admin_id=self.teacher["admin_id"])[0]
        correct_attendance(row["attendance_id"], "excused", "Instructor confirmed medical leave",
                           self.teacher["admin_id"], self.db)
        self.assertEqual(search_attendance(self.db, actor_admin_id=self.admin["admin_id"])[0]["attendance_status"], "excused")
        with self.assertRaises(PermissionError):
            correct_attendance(row["attendance_id"], "present", "No role", self.viewer["admin_id"], self.db)
        out = export_attendance_csv(self.root / "attendance.csv", self.db, actor_admin_id=self.viewer["admin_id"])
        with out.open(encoding="utf-8-sig", newline="") as stream:
            exported = list(csv.DictReader(stream))
        self.assertEqual(exported[0]["attendance_status"], "excused")
        self.assertNotIn("evidence_json", exported[0])
        actions = [entry["action"] for entry in list_audit_logs(self.admin["admin_id"], self.db)]
        self.assertIn("attendance.manual_correction", actions)
        self.assertIn("attendance.export", actions)
        record_audit_log("test.explicit_audit", self.admin["admin_id"], "test", "R-1", {},
                         database_path=self.db)
        actions = [entry["action"] for entry in list_audit_logs(self.admin["admin_id"], self.db)]
        self.assertIn("test.explicit_audit", actions)

    def test_decision_event_and_parameterized_date_search(self):
        self.add_test_student()
        add_course("CS501", "Artificial Intelligence", self.admin["admin_id"], self.db)
        start_session("S-1", "", self.db, course_id="CS501")
        decision_id = record_decision_event("S-1", "track-1", "STU-1", "manual_review",
                                            ["quality check"], {"quality_passed": False}, 8.5, 12.0, self.db)
        self.assertGreater(decision_id, 0)
        mark_present("S-1", "STU-1", self.evidence(), self.db)
        date_value = search_attendance(self.db, actor_admin_id=self.admin["admin_id"])[0]["attendance_date"]
        self.assertEqual(len(search_attendance(self.db, attendance_date=date_value,
                                               actor_admin_id=self.admin["admin_id"])), 1)
        with self.assertRaises(ValueError):
            search_attendance(self.db, attendance_date="' OR 1=1 --", actor_admin_id=self.admin["admin_id"])
        with connect(self.db) as db:
            event = db.execute("SELECT * FROM attendance_decisions WHERE decision_id = ?", (decision_id,)).fetchone()
        self.assertEqual(event["decision_status"], "manual_review")

    @unittest.skipUnless(importlib.util.find_spec("cryptography"), "install project requirements to test Fernet storage")
    def test_embedding_ciphertext_is_opaque_and_round_trips(self):
        import numpy as np
        from cryptography.fernet import Fernet
        from security.biometric_store import decrypt_template, encrypt_template

        self.add_test_student()
        key = Fernet.generate_key()
        vector = np.asarray([0.25, -0.5, 0.75], dtype=np.float32)
        encrypted = encrypt_template(vector, key)
        self.assertNotEqual(encrypted, vector.tobytes())
        self.assertTrue(np.array_equal(decrypt_template(encrypted, 3, key), vector))
        with connect(self.db) as db:
            db.execute("""CREATE TABLE test_templates (
                student_id TEXT REFERENCES students(student_id) ON DELETE CASCADE,
                encrypted_embedding BLOB NOT NULL)""")
            db.execute("INSERT INTO test_templates VALUES (?, ?)", ("STU-1", encrypted))
            stored = db.execute("SELECT encrypted_embedding FROM test_templates").fetchone()[0]
        self.assertEqual(stored, encrypted)

    def test_student_deletion_cascades_templates_and_attendance(self):
        self.add_test_student()
        add_course("CS501", "Artificial Intelligence", self.admin["admin_id"], self.db)
        start_session("S-1", "", self.db, course_id="CS501")
        mark_present("S-1", "STU-1", self.evidence(), self.db)
        with connect(self.db) as db:
            db.execute("""CREATE TABLE embedding_templates (
                embedding_id INTEGER PRIMARY KEY, student_id TEXT REFERENCES students(student_id) ON DELETE CASCADE,
                encrypted_embedding BLOB NOT NULL)""")
            db.execute("INSERT INTO embedding_templates VALUES (1, 'STU-1', X'010203')")
            db.execute("INSERT INTO dataset_samples(split, category, relative_path, sha256, label, added_at) "
                       "VALUES ('unknown', 'people', 'x.jpg', 'digest', 'STU-1', ?)" ,
                       (datetime.now(timezone.utc).isoformat(),))
        delete_student_data("STU-1", self.db, actor_admin_id=self.admin["admin_id"])
        self.assertEqual(list_students(self.db), [])
        self.assertEqual(search_attendance(self.db, actor_admin_id=self.admin["admin_id"]), [])
        with connect(self.db) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM embedding_templates").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM dataset_samples WHERE label='STU-1'").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM audit_logs WHERE relevant_record_id='STU-1'").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
