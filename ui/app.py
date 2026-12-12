"""Role-aware Streamlit dashboard for local face attendance workflows."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import secrets
from zoneinfo import ZoneInfo

import streamlit as st

from attendance.factory import DEFAULT_LBP_MODEL, DEFAULT_RECOGNITION_CALIBRATION, create_engine
from attendance.manager import (
    close_session, correct_attendance, export_attendance_csv, get_attendance, initialize_attendance,
    list_audit_logs, mark_manual_attendance, search_attendance, start_session,
)
from database.operations import (
    add_course, authenticate_admin, connect, create_admin_user, get_app_settings,
    initialize_database, list_admin_users, list_courses, list_students,
    set_admin_active, set_app_setting, update_course,
)
from detection.face_detector import DEFAULT_MODEL_PATH as DEFAULT_YUNET_MODEL, FaceDetector
from enrollment.service import (
    DATA_ROOT, DATASET_CATEGORIES, DATABASE_PATH, EnrollmentError,
    add_dataset_sample, add_enrollment_images, dataset_summary, export_metadata_csv,
    inspect_image, process_expired_retention, register_student, withdraw_and_delete_student,
)
from liveness.challenge import ChallengeGenerator
from liveness.landmarks import DEFAULT_LBF_MODEL, FacialLandmarkTracker
from liveness.service import LivenessChallengeService
from recognition.embeddings import DEFAULT_SFACE_MODEL_PATH
from security.paths import STORAGE_ROOT, is_cloud_synced
from security.redacted_logging import install_redacted_logging


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = STORAGE_ROOT / "outputs"
st.set_page_config(page_title="Campus Attendance", page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")


def _now_local() -> date:
    return datetime.now(ZoneInfo("Asia/Karachi")).date()


def _admin_id() -> str:
    return st.session_state.admin["admin_id"]


def _role() -> str:
    return st.session_state.admin["role"]


def _style(theme: str) -> None:
    dark = theme == "Dark"
    bg = "#0b1220" if dark else "#f3f6fb"
    card = "#131e30" if dark else "#ffffff"
    fg = "#e7eef9" if dark else "#182337"
    muted = "#96a8c0" if dark else "#65748b"
    accent = "#4f8cff"
    st.markdown(f"""
    <style>
      :root {{ --app-bg:{bg}; --card-bg:{card}; --text-main:{fg}; --text-muted:{muted}; --accent:{accent}; }}
      .stApp {{ background:var(--app-bg); color:var(--text-main); }}
      [data-testid="stSidebar"] {{ background:var(--card-bg); border-right:1px solid rgba(120,140,170,.18); }}
      h1,h2,h3,p,label {{ color:var(--text-main); }}
      .block-container {{ padding-top:1.8rem; max-width:1500px; }}
      [data-testid="stMetric"] {{ background:var(--card-bg); border:1px solid rgba(120,140,170,.18);
        border-radius:14px; padding:16px 18px; box-shadow:0 4px 18px rgba(8,20,40,.06); }}
      [data-testid="stMetricLabel"] p {{ color:var(--text-muted); font-size:.88rem; }}
      div.stButton > button, div.stFormSubmitButton > button {{ border-radius:9px; font-weight:600; }}
      .eyebrow {{ text-transform:uppercase; letter-spacing:.12em; color:var(--accent); font-size:.75rem; font-weight:700; }}
      .page-title {{ font-size:2rem; line-height:1.15; font-weight:750; margin:.2rem 0 .25rem; }}
      .page-subtitle {{ color:var(--text-muted); margin-bottom:1.35rem; }}
      .status-note {{ padding:12px 15px; border-radius:10px; background:var(--card-bg); border:1px solid rgba(120,140,170,.18); }}
      [data-testid="stDataFrame"] {{ border-radius:10px; overflow:hidden; }}
    </style>
    """, unsafe_allow_html=True)


def _page_heading(title: str, subtitle: str) -> None:
    st.markdown('<div class="eyebrow">Campus AI · Attendance</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def _login() -> bool:
    initialize_database(DATABASE_PATH)
    with connect(DATABASE_PATH) as db:
        count = db.execute("SELECT COUNT(*) FROM admin_users").fetchone()[0]
    if st.session_state.get("admin"):
        return True
    st.markdown("<div class='eyebrow'>Campus AI · Secure access</div>", unsafe_allow_html=True)
    st.title("Attendance management")
    st.caption("Local access for authorized university staff. Face images and embeddings stay on this machine.")
    if count == 0:
        st.info("First run: create the bootstrap administrator. Use a unique password with at least 12 characters.")
        with st.form("bootstrap_account"):
            username = st.text_input("Admin username")
            password = st.text_input("Admin password", type="password")
            submit = st.form_submit_button("Create administrator", type="primary")
        if submit:
            try:
                st.session_state.admin = create_admin_user(username, password, database_path=DATABASE_PATH)
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))
    else:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Sign in", type="primary")
        if submit:
            user = authenticate_admin(username, password, DATABASE_PATH)
            if user:
                st.session_state.admin = user
                st.rerun()
            st.error("Sign-in failed. Check the username, password, or account status.")
    return False


def _legacy_synced_data() -> tuple[bool, int]:
    """Detect sensitive legacy files under the OneDrive project tree."""
    legacy_db = ROOT / "database" / "attendance.sqlite3"
    candidates = []
    data = ROOT / "data"
    for folder_name in ("enrollment", "test", "unknown", "validation", "spoof"):
        folder = data / folder_name
        if folder.exists():
            candidates.extend(path for path in folder.rglob("*") if path.is_file() and path.name != ".gitkeep")
    for folder in (data / "liveness" / "train", data / "liveness" / "validation", data / "liveness" / "test"):
        if folder.exists():
            candidates.extend(path for path in folder.rglob("*") if path.is_file() and path.name != ".gitkeep")
    for filename in ("manifest.csv", "metadata_export.csv", "attendance_export.csv"):
        item = data / "liveness" / filename if filename == "manifest.csv" else data / filename
        if item.is_file():
            candidates.append(item)
    legacy_model = ROOT / "outputs" / "lbp_pad.joblib"
    return legacy_db.is_file() or bool(candidates) or legacy_model.is_file(), len(candidates) + int(legacy_db.is_file()) + int(legacy_model.is_file())


def _dashboard_data() -> dict:
    initialize_database(DATABASE_PATH)
    initialize_attendance(DATABASE_PATH)
    today = _now_local().isoformat()
    with connect(DATABASE_PATH) as db:
        students = db.execute("SELECT COUNT(*) FROM students WHERE synthetic=0 AND withdrawn_at IS NULL AND enrollment_status='active'").fetchone()[0]
        courses = db.execute("SELECT COUNT(*) FROM courses WHERE is_active=1").fetchone()[0]
        present = db.execute("SELECT COUNT(DISTINCT student_id) FROM attendance WHERE attendance_date=? AND attendance_status='present'", (today,)).fetchone()[0]
        recent = db.execute("""SELECT a.timestamp, a.student_id, s.full_name, a.course_id, c.course_name,
                    a.attendance_status, a.recognition_confidence, a.liveness_decision
                    FROM attendance a JOIN students s ON s.student_id=a.student_id
                    LEFT JOIN courses c ON c.course_id=a.course_id
                    ORDER BY a.timestamp DESC LIMIT 10""").fetchall()
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        unknown = spoof = 0
        if "attendance_decisions" in tables:
            unknown = db.execute("SELECT COUNT(*) FROM attendance_decisions WHERE date(datetime(created_at, '+5 hours'))=? AND decision_status='rejected_unknown'", (today,)).fetchone()[0]
            spoof = db.execute("SELECT COUNT(*) FROM attendance_decisions WHERE date(datetime(created_at, '+5 hours'))=? AND decision_status='rejected_spoof'", (today,)).fetchone()[0]
    percentage = (100.0 * present / students) if students else 0.0
    return {"students": students, "courses": courses, "present": present,
            "percentage": percentage, "recent": [dict(row) for row in recent],
            "unknown": unknown, "spoof": spoof}


def page_dashboard() -> None:
    _page_heading("Dashboard", "A current view of enrollment, class attendance, and decision activity.")
    data = _dashboard_data()
    columns = st.columns(4)
    columns[0].metric("Active students", f"{data['students']:,}")
    columns[1].metric("Active courses", f"{data['courses']:,}")
    columns[2].metric("Present today", f"{data['present']:,}")
    columns[3].metric("Attendance rate", f"{data['percentage']:.1f}%", help="Unique students present today divided by active real student records.")
    st.markdown("### Decision activity today")
    left, right = st.columns(2)
    left.metric("Unknown identity attempts", data["unknown"], help="Counted from stored decision transitions.")
    right.metric("Suspected spoof attempts", data["spoof"], help="Counted from stored rejected-spoof decisions.")
    st.markdown("### Recent attendance activity")
    if data["recent"]:
        st.dataframe(data["recent"], use_container_width=True, hide_index=True)
    else:
        st.info("No attendance records have been stored yet.")
    st.caption("Counts come directly from the local SQLite database. A zero means no matching records exist.")


def page_students() -> None:
    _page_heading("Student management", "Register consented participants, capture enrollment samples, and manage stored records.")
    tab_add, tab_capture, tab_list = st.tabs(["Register", "Capture images", "Student directory"])
    if _role() not in {"admin", "teacher"}:
        st.info("Your role is read-only for student management.")
        tab_add, tab_capture = None, None
    if tab_add:
        with tab_add:
            if _role() != "admin":
                st.info("Only administrators can register student records. Teachers may capture images for existing consented students.")
            else:
                with st.form("register_student"):
                    cols = st.columns(2)
                    sid = cols[0].text_input("Student ID")
                    roll = cols[1].text_input("Roll number")
                    name = cols[0].text_input("Full name")
                    section = cols[1].text_input("Course / section")
                    consent = st.checkbox("Student signed informed consent for biometric enrollment (leave unchecked for manual-only attendance)")
                    consent_ref = st.text_input("Secure consent reference (do not upload the form)")
                    retention = st.text_input("Retention date YYYY-MM-DD (optional)")
                    retain_raw = st.checkbox("The signed consent explicitly permits retaining original enrollment images after encrypted embeddings are created", value=False)
                    with st.expander("What the participant must be told"):
                        st.markdown("""
                        - Data collected: name and student ID, consent reference, face images during enrollment, encrypted face templates, and attendance decisions.
                        - Purpose: local attendance verification and this university project’s evaluation.
                        - Retention: the stated end date; expired data is removed through the admin retention cleanup.
                        - Access: authorized administrators and assigned teachers; embeddings and keys are not displayed.
                        - Withdrawal: contact the department administrator or supervisor using the consent form’s contact details.
                        - Deletion: request removal of templates, retained images, metadata, and linked attendance records.
                        - Camera images are processed locally. Original enrollment images are discarded after embedding unless the separate opt-in above is checked.
                        """)
                    submitted = st.form_submit_button("Register student", type="primary")
                if submitted:
                    try:
                        register_student(sid, name, section, consent, consent_ref, retention, roll_no=roll,
                                         actor_admin_id=_admin_id(), retain_raw_images=retain_raw)
                        if consent:
                            st.success(f"Registered {sid}. Collect varied face captures in Capture images.")
                        else:
                            st.success(f"Registered {sid} for roster and manual attendance only; no face data can be enrolled.")
                    except (EnrollmentError, ValueError, PermissionError) as exc:
                        st.error(str(exc))
    if tab_capture:
        with tab_capture:
            students = [s for s in list_students(DATABASE_PATH) if s["consent_given"] and not s["synthetic"]]
            if not students:
                st.info("Register a consenting student first.")
            else:
                sid = st.selectbox("Consented student", [s["student_id"] for s in students], key="enroll_sid")
                variation = st.multiselect("Capture variation", ["front", "left_angle", "right_angle", "up_down_angle", "bright_light", "low_light", "neutral_expression", "smile_expression", "near_distance", "far_distance", "glasses", "other_normal_appearance"])
                image = st.camera_input("Capture an enrollment image", key=f"enroll_camera_{st.session_state.get('enroll_camera_n', 0)}")
                if image and st.button("Add captured image to queue"):
                    st.session_state.setdefault("enroll_queue", []).append(("webcam.jpg", image.getvalue(), variation))
                    st.session_state.enroll_student_id = sid
                    st.session_state.enroll_camera_n = st.session_state.get("enroll_camera_n", 0) + 1
                    st.rerun()
                uploads = st.file_uploader("Or upload consented images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
                if uploads and st.button("Add uploads to queue"):
                    st.session_state.setdefault("enroll_queue", []).extend((f.name, f.getvalue(), variation) for f in uploads)
                    st.session_state.enroll_student_id = sid
                    st.rerun()
                queue = st.session_state.get("enroll_queue", [])
                if queue:
                    st.write(f"Queued: {len(queue)} · selected student: {st.session_state.get('enroll_student_id')}")
                    for filename, raw, _ in queue:
                        try:
                            q = inspect_image(raw)
                            st.caption(f"{filename}: {q['width']}×{q['height']} · blur score {q['blur_score']:.1f}")
                        except EnrollmentError as exc:
                            st.error(f"{filename}: {exc}")
                    if st.button("Save image queue", type="primary"):
                        try:
                            saved = add_enrollment_images(st.session_state.enroll_student_id, queue,
                                                          actor_admin_id=_admin_id())
                            retained = sum(bool(item["raw_retained"]) for item in saved)
                            st.success(f"Created encrypted templates for {len(saved)} samples. Retained original images: {retained} (consent opt-in).")
                            st.session_state.enroll_queue = []
                            st.rerun()
                        except (EnrollmentError, PermissionError) as exc:
                            st.error(str(exc))
                    if st.button("Clear image queue"):
                        st.session_state.enroll_queue = []
                        st.rerun()
    with tab_list:
        rows = list_students(DATABASE_PATH)
        safe_rows = [{k: row.get(k) for k in ("student_id", "roll_no", "full_name", "course_section", "enrollment_date", "enrollment_status", "retention_until", "retain_raw_images", "synthetic")} for row in rows]
        st.dataframe(safe_rows, use_container_width=True, hide_index=True)
        if _role() == "admin" and rows:
            target = st.selectbox("Deletion request", [r["student_id"] for r in rows if not r["synthetic"]], key="student_delete_id")
            confirmed = st.checkbox(f"Permanently delete {target} and linked biometric and attendance data", key="student_delete_confirm")
            if st.button("Process deletion request", type="secondary", disabled=not confirmed):
                try:
                    withdraw_and_delete_student(target, confirm=confirmed, actor_admin_id=_admin_id())
                    st.success("Linked database records and project-local data were deleted.")
                    st.rerun()
                except (EnrollmentError, PermissionError, ValueError) as exc:
                    st.error(str(exc))


def page_live_attendance() -> None:
    _page_heading("Live attendance", "Run the calibrated recognition and two-signal liveness decision on camera captures.")
    if _role() not in {"admin", "teacher"}:
        st.warning("Your role cannot start an attendance session.")
        return
    courses = list_courses(DATABASE_PATH)
    if not courses:
        st.info("Add an active course in Admin panel before starting attendance.")
        return
    selected = st.selectbox("Course", courses, format_func=lambda row: f"{row['course_id']} · {row['course_name']}")
    active_id = st.session_state.get("live_session_id")
    if not active_id:
        if st.button("Start attendance session", type="primary"):
            try:
                engine = create_engine(DATABASE_PATH)
                session_id = f"{selected['course_id']}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
                start_session(session_id, course_id=selected["course_id"], actor_admin_id=_admin_id(), database_path=DATABASE_PATH)
                st.session_state.live_engine = engine
                st.session_state.live_session_id = session_id
                st.session_state.live_course_id = selected["course_id"]
                st.session_state.live_capture_n = 0
                st.rerun()
            except (OSError, RuntimeError, ValueError, PermissionError) as exc:
                st.error(f"Could not start live attendance: {exc}")
        _show_model_readiness()
        return
    st.success(f"Session {active_id} is open for course {st.session_state.live_course_id}.")
    st.caption("The browser camera captures a fresh frame on each capture. Keep the same person centered through the requested challenge; this is not continuous video streaming.")
    frame_upload = st.camera_input("Capture classroom frame", key=f"live_camera_{st.session_state.live_capture_n}")
    if frame_upload:
        try:
            import cv2
            import numpy as np
            frame = cv2.imdecode(np.frombuffer(frame_upload.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
            result = st.session_state.live_engine.process_frame(frame, active_id, allow_attendance=True)
            canvas = frame.copy()
            names = {s["student_id"]: s["full_name"] for s in list_students(DATABASE_PATH)}
            rendered = []
            for person in result.faces:
                x, y, w, h = person.bbox
                cv2.rectangle(canvas, (x, y), (x+w, y+h), (45, 190, 110) if person.attendance_marked else (240, 165, 50), 2)
                sid = person.student_id or person.candidate_student_id
                label = names.get(sid, sid or person.status)
                cv2.putText(canvas, f"{label}: {person.status}", (x, max(18, y-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 2)
                rendered.append({"student": label, "decision": person.status, "recognition": person.recognition_status,
                                 "challenge": person.motion_action, "motion liveness": person.motion_status, "texture liveness": person.texture_status,
                                 "reason": "; ".join(person.reasons), "processing ms": round(person.person_processing_ms, 1)})
            st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), caption=f"{len(result.faces)} face(s) · frame {result.frame_index} · {result.frame_processing_ms:.1f} ms")
            if rendered:
                st.dataframe(rendered, use_container_width=True, hide_index=True)
            else:
                st.info("No usable faces were detected in this capture.")
            st.session_state.live_capture_n += 1
        except Exception as exc:
            st.error(f"Frame could not be processed: {exc}")
    if st.button("End session", type="secondary"):
        try:
            st.session_state.live_engine.finalize(active_id)
            close_session(active_id, DATABASE_PATH, actor_admin_id=_admin_id())
            del st.session_state.live_engine
            del st.session_state.live_session_id
            st.success("Session closed.")
            st.rerun()
        except Exception as exc:
            st.error(f"Session close failed: {exc}")
    st.dataframe(get_attendance(active_id, DATABASE_PATH), use_container_width=True, hide_index=True)


def _show_model_readiness() -> None:
    paths = [("YuNet detector", DEFAULT_YUNET_MODEL), ("SFace recognizer", DEFAULT_SFACE_MODEL_PATH),
             ("Facial landmark model", DEFAULT_LBF_MODEL), ("LBP/SVM model", DEFAULT_LBP_MODEL),
             ("Recognition calibration", DEFAULT_RECOGNITION_CALIBRATION)]
    st.markdown("#### Local runtime readiness")
    st.dataframe([{"component": name, "path": str(path), "ready": Path(path).is_file()} for name, path in paths], hide_index=True, use_container_width=True)


def page_attendance_records() -> None:
    _page_heading("Attendance records", "Search and review persisted attendance. Corrections require an authorized role and reason.")
    a, b, c = st.columns(3)
    date_value = a.date_input("Date", value=None)
    courses = list_courses(DATABASE_PATH, active_only=False)
    course_id = b.selectbox("Course", [""] + [x["course_id"] for x in courses])
    students = list_students(DATABASE_PATH)
    student_id = c.selectbox("Student", [""] + [x["student_id"] for x in students])
    try:
        rows = search_attendance(DATABASE_PATH, attendance_date=date_value.isoformat() if date_value else None,
                                 course_id=course_id or None, student_id=student_id or None,
                                 actor_admin_id=_admin_id())
        st.dataframe(rows, use_container_width=True, hide_index=True)
    except (ValueError, PermissionError) as exc:
        st.error(str(exc))
        rows = []
    if rows and _role() in {"admin", "teacher"}:
        row_id = st.selectbox("Record for review", [r["attendance_id"] for r in rows])
        with st.form("correct_record"):
            new_status = st.selectbox("Corrected status", ["present", "absent", "excused", "manual_review"])
            reason = st.text_input("Reason for correction")
            submitted = st.form_submit_button("Save correction")
        if submitted:
            try:
                correct_attendance(row_id, new_status, reason, _admin_id(), DATABASE_PATH)
                st.success("Correction saved to the audit log.")
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))
    if _role() in {"admin", "teacher"}:
        with st.expander("Manual attendance fallback · no face data used"):
            st.caption("Use for camera/model failure, non-consenting students, or an approved accommodation. The action and reason are audited.")
            available_courses = list_courses(DATABASE_PATH, active_only=False)
            roster = [r for r in list_students(DATABASE_PATH) if not r["synthetic"]]
            if available_courses and roster:
                with st.form("manual_attendance_fallback"):
                    manual_course = st.selectbox("Course", available_courses,
                        format_func=lambda row: f"{row['course_id']} · {row['course_name']}", key="manual_course")
                    manual_student = st.selectbox("Student", roster,
                        format_func=lambda row: f"{row['student_id']} · {row['full_name']}", key="manual_student")
                    manual_date = st.date_input("Attendance date", value=_now_local(), key="manual_date")
                    manual_reason = st.text_input("Reason / reference")
                    manual_submit = st.form_submit_button("Record manual attendance")
                if manual_submit:
                    try:
                        mark_manual_attendance(manual_course["course_id"], manual_student["student_id"],
                                               manual_date.isoformat(), manual_reason, _admin_id(), DATABASE_PATH)
                        st.success("Manual attendance recorded and audited.")
                        st.rerun()
                    except (ValueError, PermissionError) as exc:
                        st.error(str(exc))
            else:
                st.info("Add a course and student roster record first.")
    if st.button("Prepare filtered CSV"):
        try:
            export = export_attendance_csv(DATA_ROOT / "attendance_export.csv", DATABASE_PATH,
                actor_admin_id=_admin_id(), attendance_date=date_value.isoformat() if date_value else None,
                course_id=course_id or None, student_id=student_id or None)
            st.session_state.record_export = str(export)
        except (ValueError, PermissionError) as exc:
            st.error(str(exc))
    export_path = st.session_state.get("record_export")
    if export_path and Path(export_path).is_file():
        st.download_button("Download attendance CSV", Path(export_path).read_bytes(), "attendance.csv", "text/csv")


def page_liveness() -> None:
    _page_heading("Liveness testing", "Demonstrate temporal blink/head challenges and validation-trained LBP texture decisions.")
    tab_motion, tab_texture = st.tabs(["Blink and head movement", "LBP texture"])
    with tab_motion:
        st.write("Capture repeated fresh frames. A single still image cannot pass the temporal challenge.")
        if not st.session_state.get("pad_service"):
            if st.button("Start a new motion challenge"):
                try:
                    detector = FaceDetector(DEFAULT_YUNET_MODEL, skip_duplicate_frames=False)
                    tracker = FacialLandmarkTracker(DEFAULT_LBF_MODEL)
                    service = LivenessChallengeService(tracker, ChallengeGenerator(timeout_seconds=8))
                    challenge = service.begin()
                    st.session_state.pad_detector, st.session_state.pad_service = detector, service
                    st.session_state.pad_challenge = challenge
                    st.session_state.pad_capture_n = 0
                    st.rerun()
                except Exception as exc:
                    st.error(f"Motion challenge could not start: {exc}")
        if st.session_state.get("pad_service"):
            challenge = st.session_state.pad_challenge
            st.info(f"Challenge: **{challenge.action.value.replace('_', ' ').upper()}** · limited time window")
            snap = st.camera_input("Capture challenge frame", key=f"pad_cam_{st.session_state.pad_capture_n}")
            if snap:
                try:
                    import cv2
                    import numpy as np
                    frame = cv2.imdecode(np.frombuffer(snap.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
                    detections = st.session_state.pad_detector.detect(frame).faces
                    result = st.session_state.pad_service.update(frame, detections)
                    st.session_state.pad_capture_n += 1
                    st.write({"faces": len(detections), "decision": result.status if result else "pending",
                              "score": result.score if result else None,
                              "elapsed_ms": round(result.elapsed_ms, 1) if result else None,
                              "reason": result.reason if result else "Continue the requested action."})
                except Exception as exc:
                    st.error(f"Challenge frame failed safely: {exc}")
            if st.button("Reset motion challenge"):
                st.session_state.pop("pad_service", None)
                st.session_state.pop("pad_detector", None)
                st.rerun()
    with tab_texture:
        st.caption("LBP operates on the face crop and requires the locally trained, validation-calibrated SVM artifact.")
        texture_file = st.file_uploader("Choose a face image for a local texture check", type=["jpg", "jpeg", "png"], key="lbp_upload")
        if texture_file:
            if not Path(DEFAULT_LBP_MODEL).is_file():
                st.warning(f"No trained model at {DEFAULT_LBP_MODEL}. Train from authorized train/validation data first; no example result is substituted.")
            else:
                try:
                    import cv2
                    import numpy as np
                    from liveness.lbp_texture import LBPSpoofClassifier
                    image = cv2.imdecode(np.frombuffer(texture_file.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
                    faces = FaceDetector(DEFAULT_YUNET_MODEL).detect(image).faces
                    if len(faces) != 1:
                        st.warning(f"Expected exactly one face crop; detector found {len(faces)}.")
                    else:
                        decision = LBPSpoofClassifier.load(DEFAULT_LBP_MODEL).classify(faces[0])
                        st.write({"decision": decision.status, "bona_fide_score": decision.bona_fide_score,
                                  "reason": decision.reason})
                except Exception as exc:
                    st.error(f"Texture analysis unavailable: {exc}")
        st.warning("Blink/head movement and LBP are limited presentation-attack defenses. They do not guarantee resistance to advanced spoofs.")


def page_admin() -> None:
    _page_heading("Admin panel", "Manage courses, access, audit history, recognition strictness, and retention settings.")
    if _role() != "admin":
        st.info("Admin role is required for this panel.")
        return
    courses_tab, users_tab, audit_tab, settings_tab = st.tabs(["Courses", "Accounts", "Audit log", "Configuration"])
    with courses_tab:
        with st.form("new_course"):
            cid = st.text_input("Course ID")
            cname = st.text_input("Course name")
            submitted = st.form_submit_button("Add course")
        if submitted:
            try:
                add_course(cid, cname, _admin_id(), DATABASE_PATH)
                st.success("Course created.")
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))
        course_rows = list_courses(DATABASE_PATH, active_only=False)
        st.dataframe(course_rows, use_container_width=True, hide_index=True)
        if course_rows:
            selected = st.selectbox("Edit course", course_rows, format_func=lambda x: f"{x['course_id']} · {x['course_name']}")
            with st.form("edit_course"):
                cname_edit = st.text_input("Course name", value=selected["course_name"])
                active = st.checkbox("Course active", value=bool(selected["is_active"]))
                save_course = st.form_submit_button("Save course")
            if save_course:
                try:
                    update_course(selected["course_id"], cname_edit, active, _admin_id(), DATABASE_PATH)
                    st.success("Course updated.")
                    st.rerun()
                except (ValueError, PermissionError) as exc:
                    st.error(str(exc))
    with users_tab:
        with st.form("create_admin_user"):
            uname = st.text_input("Username")
            password = st.text_input("Password · 12+ characters", type="password")
            role = st.selectbox("Role", ["admin", "teacher", "viewer"])
            create = st.form_submit_button("Create account")
        if create:
            try:
                create_admin_user(uname, password, role, _admin_id(), DATABASE_PATH)
                st.success("Account created.")
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))
        accounts = list_admin_users(_admin_id(), DATABASE_PATH)
        st.dataframe(accounts, use_container_width=True, hide_index=True)
        others = [x for x in accounts if x["admin_id"] != _admin_id()]
        if others:
            target = st.selectbox("Account access", others, format_func=lambda x: f"{x['username']} ({x['role']})")
            if st.button("Deactivate account" if target["is_active"] else "Reactivate account"):
                set_admin_active(target["admin_id"], not bool(target["is_active"]), _admin_id(), DATABASE_PATH)
                st.rerun()
    with audit_tab:
        st.dataframe(list_audit_logs(_admin_id(), DATABASE_PATH), use_container_width=True, hide_index=True)
    with settings_tab:
        settings = get_app_settings(DATABASE_PATH)
        try:
            calibrated = json.loads(Path(DEFAULT_RECOGNITION_CALIBRATION).read_text(encoding="utf-8"))
            baseline = float(calibrated["threshold"])
            st.metric("Validation-calibrated recognition baseline", f"{baseline:.4f}")
            current_floor = float(settings.get("recognition_threshold_floor", baseline))
            with st.form("recognition_settings"):
                floor = st.number_input("Recognition threshold floor (may only be stricter)", min_value=baseline,
                                        max_value=1.0, value=max(baseline, current_floor), step=0.005, format="%.4f")
                save_floor = st.form_submit_button("Save threshold floor")
            if save_floor:
                set_app_setting("recognition_threshold_floor", str(floor), _admin_id(), DATABASE_PATH)
                st.success("Saved. New attendance engines will apply this stricter threshold.")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            st.warning("Recognition threshold configuration is locked until held-out validation calibration exists.")
        retention = int(settings.get("default_retention_days", "0"))
        with st.form("retention_settings"):
            retention_days = st.number_input("Default retention period for new enrollments (days; 0 means no default)",
                                             min_value=0, max_value=3650, value=retention, step=30)
            save_retention = st.form_submit_button("Save retention policy")
        if save_retention:
            set_app_setting("default_retention_days", str(int(retention_days)), _admin_id(), DATABASE_PATH)
            st.success("Retention default saved for future student registrations.")
        st.caption("The biometric encryption key stays in FACE_EMBEDDING_FERNET_KEY, outside this database.")


def page_evaluation() -> None:
    _page_heading("Evaluation", "Only measured reports and locally stored runtime events are shown here.")
    recognition_path = Path(DEFAULT_RECOGNITION_CALIBRATION)
    if recognition_path.is_file():
        report = json.loads(recognition_path.read_text(encoding="utf-8"))
        st.markdown("### Recognition validation calibration")
        st.json({k: report[k] for k in ("threshold", "target_far", "observed_far", "observed_frr", "observed_tar", "known_validation_probes", "unknown_validation_probes") if k in report})
    else:
        st.info("Recognition calibration report is not present. Run the validation calibration workflow before reporting recognition metrics or ROC curves.")
    pad_report = OUTPUTS / "lbp_evaluation" / "report.json"
    if pad_report.is_file():
        report = json.loads(pad_report.read_text(encoding="utf-8"))
        st.markdown("### LBP held-out test report")
        st.json(report)
        for graph in (OUTPUTS / "lbp_evaluation").glob("*.png"):
            st.image(str(graph), caption=graph.stem.replace("_", " ").title())
    else:
        st.info("No LBP held-out test report exists yet; no test metrics or confusion matrix are fabricated.")
    initialize_attendance(DATABASE_PATH)
    with connect(DATABASE_PATH) as db:
        events = db.execute("SELECT person_processing_ms, frame_processing_ms, created_at, decision_status FROM attendance_decisions ORDER BY decision_id DESC LIMIT 1000").fetchall()
    if events:
        import pandas as pd
        import matplotlib.pyplot as plt
        frame = pd.DataFrame([dict(x) for x in events]).sort_values("created_at")
        st.markdown("### Observed runtime · latest stored decision events")
        figure, axis = plt.subplots(figsize=(10, 3.5))
        axis.plot(frame["created_at"], frame["person_processing_ms"], label="Per-person processing")
        axis.plot(frame["created_at"], frame["frame_processing_ms"], label="Per-frame processing", alpha=.75)
        axis.set_ylabel("Milliseconds")
        axis.tick_params(axis="x", labelrotation=35)
        axis.legend()
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)
    else:
        st.info("Runtime graph will appear after the attendance engine stores decision events.")
    fairness = OUTPUTS / "fairness_report.json"
    robustness = OUTPUTS / "robustness_report.json"
    st.markdown("### Fairness and robustness")
    for title, path in (("Fairness", fairness), ("Robustness", robustness)):
        if path.is_file():
            st.write(title)
            st.json(json.loads(path.read_text(encoding="utf-8")))
        else:
            st.caption(f"{title} result: no measured report file found.")
    roc_files = list(OUTPUTS.glob("**/*roc*.png"))
    if roc_files:
        st.markdown("### ROC curves")
        for file in roc_files:
            st.image(str(file), caption=file.stem)
    else:
        st.caption("ROC curve: no saved curve artifact found. Calibration summary metrics are not a ROC curve.")


def page_privacy() -> None:
    _page_heading("Privacy management", "Review personal-data retention and process documented withdrawal/deletion requests.")
    if _role() != "admin":
        st.info("Administrator access is required to view retention records or process deletion requests.")
        return
    rows = list_students(DATABASE_PATH)
    today = _now_local().isoformat()
    local_old_images = list((ROOT / "data" / "enrollment").glob("**/*")) if (ROOT / "data" / "enrollment").exists() else []
    local_old_images = [path for path in local_old_images if path.is_file()]
    legacy_db = ROOT / "database" / "attendance.sqlite3"
    if local_old_images or legacy_db.is_file():
        st.error("Legacy project-folder data detected. This project folder is under OneDrive; these legacy files may already be synchronized. New storage uses local app data, but this old copy has not been moved or erased.")
        st.caption(f"Legacy enrollment files detected: {len(local_old_images)} · legacy database present: {legacy_db.is_file()}")
        st.code("FACE_ATTENDANCE_STORAGE_DIR=%LOCALAPPDATA%\\CampusAttendance", language="powershell")
    view = []
    for row in rows:
        expiry = row.get("retention_until")
        view.append({"student_id": row["student_id"], "name": row["full_name"],
                     "enrollment_status": row.get("enrollment_status"), "retention_until": expiry,
                     "retention_state": "not set" if not expiry else ("expired" if expiry < today else "active"),
                     "consent_recorded": bool(row.get("consent_given")), "synthetic": bool(row.get("synthetic"))})
    st.dataframe(view, use_container_width=True, hide_index=True)
    expired_count = sum(1 for item in view if item["retention_state"] == "expired")
    st.metric("Expired records awaiting cleanup", expired_count)
    if expired_count and st.button("Delete all expired student data now", type="secondary"):
        try:
            count = process_expired_retention(_admin_id(), date.fromisoformat(today))
            st.success(f"Deleted {count} expired record(s) and associated data according to the configured policy.")
            st.rerun()
        except (ValueError, PermissionError, EnrollmentError) as exc:
            st.error(str(exc))
    stats = dataset_summary()
    st.caption(f"Stored enrolled images: {stats['enrollment_images']}. Images are local; do not copy them to external services.")
    if _role() == "admin" and rows:
        targets = [r for r in rows if not r["synthetic"]]
        if targets:
            sid = st.selectbox("Student withdrawal request", [r["student_id"] for r in targets])
            confirm = st.checkbox(f"Confirm permanent deletion of {sid} and related records")
            if st.button("Process deletion", disabled=not confirm):
                try:
                    withdraw_and_delete_student(sid, confirm=True, actor_admin_id=_admin_id())
                    st.success("Deletion request processed; the action is audited without retaining the student ID.")
                    st.rerun()
                except (EnrollmentError, ValueError, PermissionError) as exc:
                    st.error(str(exc))
    else:
        st.info("An administrator must process deletion requests.")
    st.markdown("### Stored biometric data")
    st.write("Face embeddings are encrypted in SQLite. Raw enrollment images are retained only in local project storage according to the consent and retention record.")
    st.write("The UI does not query or display embedding vectors or encryption keys.")


def main() -> None:
    install_redacted_logging()
    legacy_present, legacy_count = _legacy_synced_data()
    if legacy_present:
        st.title("Secure storage migration required")
        st.error("Sensitive legacy data remains under the OneDrive project folder. The app is paused so it does not continue using or adding biometric data there.")
        st.write(f"Detected legacy database or sensitive files: **{legacy_count}**")
        st.write("Back up the project first. Then migrate to protected local app storage and remove the synchronized copies:")
        st.code("python -m security.migrate_storage --delete-source", language="powershell")
        st.caption("The migration checks SQLite integrity and verifies copied file hashes before deleting the legacy database and sensitive dataset files. If you need to preserve the legacy source, move it to an approved offline backup first.")
        st.stop()
    initialize_database(DATABASE_PATH)
    if not _login():
        return
    # Re-check every rerun so deactivated accounts lose access without waiting for a new login.
    with connect(DATABASE_PATH) as db:
        current_user = db.execute("SELECT role, is_active, username FROM admin_users WHERE admin_id=?", (_admin_id(),)).fetchone()
    if not current_user or not current_user["is_active"]:
        st.session_state.pop("admin", None)
        st.error("This account is inactive. Sign in with an active account.")
        st.stop()
    st.session_state.admin = {**st.session_state.admin, "role": current_user["role"], "username": current_user["username"]}
    theme = st.session_state.get("theme", "Light")
    _style(theme)
    if is_cloud_synced(STORAGE_ROOT):
        st.error("Biometric storage is inside a cloud-synced folder. Collection and attendance are disabled until FACE_ATTENDANCE_STORAGE_DIR points to a protected local folder.")
        st.stop()
    with st.sidebar:
        st.markdown("## 🎓 Campus AI")
        st.caption("Attendance management")
        theme = st.selectbox("Appearance", ["Light", "Dark"], index=["Light", "Dark"].index(theme))
        st.session_state.theme = theme
        _style(theme)
        st.markdown(f"**{st.session_state.admin['username']}** · {st.session_state.admin['role'].title()}")
        if st.button("Sign out", use_container_width=True):
            for key in ("admin", "live_engine", "live_session_id", "live_course_id", "pad_service", "pad_detector"):
                st.session_state.pop(key, None)
            st.rerun()
        choices = ["Dashboard", "Student management", "Live attendance", "Attendance records",
                   "Liveness testing", "Admin panel", "Evaluation", "Privacy management"]
        if _role() == "teacher":
            choices.remove("Admin panel")
            choices.remove("Privacy management")
        if _role() == "viewer":
            choices = ["Dashboard", "Attendance records", "Evaluation"]
        page = st.radio("Navigation", choices, label_visibility="collapsed")
        st.caption("Local-only biometric processing")
    routes = {
        "Dashboard": page_dashboard,
        "Student management": page_students,
        "Live attendance": page_live_attendance,
        "Attendance records": page_attendance_records,
        "Liveness testing": page_liveness,
        "Admin panel": page_admin,
        "Evaluation": page_evaluation,
        "Privacy management": page_privacy,
    }
    routes[page]()


if __name__ == "__main__":
    main()
