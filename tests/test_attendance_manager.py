"""Persistence gate tests: recognition alone must never create attendance."""

from __future__ import annotations

from datetime import datetime, timezone
import tempfile
from pathlib import Path
import unittest

from attendance.manager import AttendanceError, mark_present, start_session
from database.operations import add_course, connect, create_admin_user, initialize_database


class AttendanceManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.database = Path(self._temp.name) / "attendance.sqlite3"
        initialize_database(self.database)
        admin = create_admin_user("test-admin", "testing-password-is-long", database_path=self.database)
        add_course("TEST-COURSE", "Test Course", admin["admin_id"], self.database)
        with connect(self.database) as db:
            db.execute(
                """INSERT INTO students
                   (student_id, roll_no, full_name, course_section, consent_given,
                    consent_recorded_at, consent_reference, synthetic, created_at)
                   VALUES ('TEST-001', 'T001', 'Test Student', 'Test', 1, ?, 'local test fixture', 0, ?)""",
                (datetime.now(timezone.utc).isoformat(), datetime.now(timezone.utc).isoformat()),
            )
        start_session("TEST-SESSION", "Test", self.database, course_id="TEST-COURSE")

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_recognition_only_is_not_enough_to_mark_attendance(self) -> None:
        with self.assertRaises(AttendanceError):
            mark_present("TEST-SESSION", "TEST-001", {
                "quality_passed": True,
                "recognition_status": "recognized",
                "combined_status": "eligible",
            }, self.database)

    def test_all_checks_allow_one_mark_and_duplicate_is_ignored(self) -> None:
        evidence = {
            "quality_passed": True,
            "recognition_status": "recognized",
            "motion_status": "live",
            "motion_score": 0.9,
            "motion_action": "blink",
            "texture_status": "bona_fide",
            "texture_score": 0.8,
            "texture_threshold": 0.5,
            "texture_uncertainty_margin": 0.1,
            "combined_status": "eligible",
            "recognition_score": 0.9,
            "recognition_threshold": 0.7,
            "reasons": ["test only"],
            "person_processing_ms": 12.0,
        }
        self.assertTrue(mark_present("TEST-SESSION", "TEST-001", evidence, self.database))
        self.assertFalse(mark_present("TEST-SESSION", "TEST-001", evidence, self.database))


if __name__ == "__main__":
    unittest.main()
