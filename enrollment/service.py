"""Local enrollment and dataset management services.

Images are only stored after explicit consent is recorded. Duplicate checks use
an exact SHA-256 digest and a simple perceptual hash; the latter is a screening
aid, not proof that two images depict the same person.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
from pathlib import Path
import re
import secrets
import tempfile

import cv2
import numpy as np

from database.operations import (
    _insert_audit, _insert_consent_record, _require_role, connect, delete_student_data,
    get_app_settings, initialize_database,
)
from security.paths import DATA_ROOT, DATABASE_PATH, prepare_private_storage

MIN_IMAGES_PER_STUDENT = 10
MIN_STUDENTS = 30
MAX_STUDENTS = 50
MIN_UNKNOWN_IDENTITIES = 10
MIN_SPOOF_SAMPLES = 100
BLUR_THRESHOLD = 50.0
PHASH_DISTANCE_THRESHOLD = 4

DATASET_CATEGORIES = {
    "test": ("classroom", "corridor", "low_light", "partial_occlusion"),
    "unknown": ("identities",),
    "spoof": ("printed_photographs", "phone_screen_photographs", "video_replays"),
}


class EnrollmentError(ValueError):
    """Raised when enrollment or dataset validation fails."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_student_id(student_id: str) -> str:
    """Validate IDs used in directory names; disallow path separators."""
    value = student_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", value):
        raise EnrollmentError("Student ID must be 1–40 letters, numbers, _ or -.")
    return value


def ensure_dataset_folders() -> None:
    """Create the documented local dataset directory layout."""
    prepare_private_storage()
    (DATA_ROOT / "enrollment").mkdir(parents=True, exist_ok=True)
    for split, categories in DATASET_CATEGORIES.items():
        for category in categories:
            (DATA_ROOT / split / category).mkdir(parents=True, exist_ok=True)


def register_student(
    student_id: str,
    full_name: str,
    course_section: str,
    consent_given: bool,
    consent_reference: str,
    retention_until: str = "",
    synthetic: bool = False,
    roll_no: str = "",
    actor_admin_id: str | None = None,
    retain_raw_images: bool = False,
) -> None:
    """Register a student only when written consent has been confirmed."""
    student_id = safe_student_id(student_id)
    full_name = " ".join(full_name.strip().split())
    if not full_name:
        raise EnrollmentError("Student name is required.")
    roll_no = roll_no.strip()
    if roll_no and not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", roll_no):
        raise EnrollmentError("Roll number must contain only letters, numbers, _ or -.")
    if consent_given and not synthetic and not consent_reference.strip():
        raise EnrollmentError("Enter where the signed consent form is securely held (reference only).")
    if retain_raw_images and not consent_given:
        raise EnrollmentError("Retaining raw images requires explicit written biometric consent.")
    if retention_until.strip():
        try:
            datetime.strptime(retention_until.strip(), "%Y-%m-%d")
        except ValueError as exc:
            raise EnrollmentError("Retention date must use YYYY-MM-DD format.") from exc
    elif not synthetic:
        retention_days = int(get_app_settings(DATABASE_PATH).get("default_retention_days", "0"))
        if retention_days:
            from datetime import timedelta
            retention_until = (datetime.now(timezone.utc).date() + timedelta(days=retention_days)).isoformat()

    initialize_database(DATABASE_PATH)
    with connect(DATABASE_PATH) as db:
        actor = _require_role(db, actor_admin_id, {"admin"})
        actor_name = actor["username"]
        existing = db.execute(
            "SELECT COUNT(*) FROM students WHERE withdrawn_at IS NULL AND synthetic = 0"
        ).fetchone()[0]
        if not synthetic and existing >= MAX_STUDENTS:
            raise EnrollmentError(f"The project dataset is limited to {MAX_STUDENTS} active students.")
        try:
            db.execute(
                """INSERT INTO students
                   (student_id, roll_no, full_name, course_section, consent_given,
                    consent_recorded_at, consent_reference, retention_until, synthetic, created_at,
                    enrollment_date, enrollment_status, retain_raw_images)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
                (student_id, roll_no or None, full_name, course_section.strip(), int(consent_given),
                 _now() if consent_given else None, consent_reference.strip(),
                 retention_until.strip() or None, int(synthetic), _now(), _now()[:10], int(retain_raw_images)),
            )
        except Exception as exc:
            if "UNIQUE" in str(exc).upper():
                raise EnrollmentError("That student ID is already registered.") from exc
            raise
        _insert_audit(db, "student.enroll", actor_name, actor_admin_id, "student", student_id,
                      {"synthetic": bool(synthetic), "consent_given": bool(consent_given)})
        if not synthetic and consent_given:
            retention_summary = (f"Until {retention_until}" if retention_until else
                                 "No expiry is configured; administrator must review retention.")
            _insert_consent_record(db, student_id, consent_reference.strip(), retain_raw_images,
                                   actor_admin_id, _now(), retention_summary)


def inspect_image(image_bytes: bytes) -> dict:
    """Decode an image and return dimensions, blur score and duplicate hashes."""
    if not image_bytes:
        raise EnrollmentError("An image is required.")
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise EnrollmentError("The selected file is not a readable image.")
    height, width = image.shape[:2]
    if min(width, height) < 160:
        raise EnrollmentError("Image is too small; capture a face at least 160 pixels across.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))[:8, :8]
    values = dct.flatten()[1:]
    median = float(np.median(values))
    bits = values > median
    perceptual_hash = "".join("1" if bit else "0" for bit in bits)
    return {
        "image": image,
        "width": width,
        "height": height,
        "blur_score": blur_score,
        "sha256": hashlib.sha256(image_bytes).hexdigest(),
        "perceptual_hash": perceptual_hash,
    }


def _hamming_distance(first: str, second: str) -> int:
    return sum(a != b for a, b in zip(first, second))


def find_duplicate(database_path: str | Path, digest: str, perceptual_hash: str) -> dict | None:
    """Check exact and near duplicates against all registered dataset images."""
    with connect(database_path) as db:
        exact = db.execute(
            "SELECT student_id, relative_path FROM image_samples WHERE sha256 = ? "
            "UNION ALL SELECT split || '/' || category, relative_path FROM dataset_samples WHERE sha256 = ? LIMIT 1",
            (digest, digest),
        ).fetchone()
        if exact:
            return {"kind": "exact", "owner": exact[0], "path": exact[1]}
        existing = db.execute(
            "SELECT student_id, relative_path, perceptual_hash FROM image_samples WHERE perceptual_hash IS NOT NULL"
        ).fetchall()
    for row in existing:
        if _hamming_distance(perceptual_hash, row["perceptual_hash"]) <= PHASH_DISTANCE_THRESHOLD:
            return {"kind": "near", "owner": row["student_id"], "path": row["relative_path"]}
    return None


def add_enrollment_images(student_id: str, images: list[tuple], allow_blurry: bool = False,
                          actor_admin_id: str | None = None) -> list[dict]:
    """Validate and save multiple images for a consented enrolled student."""
    student_id = safe_student_id(student_id)
    if not images:
        raise EnrollmentError("Capture or select at least one image.")
    initialize_database(DATABASE_PATH)
    ensure_dataset_folders()
    with connect(DATABASE_PATH) as db:
        actor = _require_role(db, actor_admin_id, {"admin", "teacher"})
        student = db.execute(
            "SELECT consent_given, synthetic, withdrawn_at, retain_raw_images FROM students WHERE student_id = ?", (student_id,)
        ).fetchone()
        if not student or not student["consent_given"] or student["withdrawn_at"]:
            raise EnrollmentError("No active consented enrollment exists for this student ID.")
        if student["synthetic"]:
            raise EnrollmentError("Synthetic development records cannot receive real biometric images.")
        retain_raw = bool(student["retain_raw_images"])

    prepared: list[tuple[str, bytes, dict, str]] = []
    batch_hashes: set[str] = set()
    batch_phashes: list[str] = []
    allowed_tags = {"front", "left_angle", "right_angle", "up_down_angle", "bright_light", "low_light",
                    "neutral_expression", "smile_expression", "other_expression", "near_distance", "far_distance",
                    "glasses", "other_normal_appearance"}
    for item in images:
        original_name, image_bytes = item[0], item[1]
        tags = item[2] if len(item) > 2 else []
        invalid_tags = set(tags) - allowed_tags
        if invalid_tags:
            raise EnrollmentError(f"Unsupported variation labels: {', '.join(sorted(invalid_tags))}.")
        details = inspect_image(image_bytes)
        if details["blur_score"] < BLUR_THRESHOLD and not allow_blurry:
            raise EnrollmentError(f"{original_name}: image appears blurry; retake it or explicitly allow it.")
        duplicate = find_duplicate(DATABASE_PATH, details["sha256"], details["perceptual_hash"])
        if duplicate:
            raise EnrollmentError(
                f"{original_name}: {duplicate['kind']} duplicate of {duplicate['owner']} at {duplicate['path']}."
            )
        if details["sha256"] in batch_hashes or any(
            _hamming_distance(details["perceptual_hash"], old) <= PHASH_DISTANCE_THRESHOLD
            for old in batch_phashes
        ):
            raise EnrollmentError(f"{original_name}: duplicate or near duplicate in the current image queue.")
        batch_hashes.add(details["sha256"])
        batch_phashes.append(details["perceptual_hash"])
        prepared.append((original_name, image_bytes, details, ",".join(sorted(set(tags)))))

    # Extract templates locally and encrypt them before deciding whether raw photos
    # need to be retained. Missing models or keys fail closed without saving photos.
    try:
        from detection.face_detector import DEFAULT_MODEL_PATH, FaceDetector
        from recognition.embeddings import DEFAULT_SFACE_MODEL_PATH, SFaceEmbedder
        from recognition.service import FaceRecognitionService
        detector = FaceDetector(DEFAULT_MODEL_PATH)
        embedder = SFaceEmbedder(DEFAULT_SFACE_MODEL_PATH)
        recognition = FaceRecognitionService(embedder, DATABASE_PATH)
        detected: list[tuple[str, bytes, dict, str, object]] = []
        for original_name, image_bytes, details, tags in prepared:
            faces = detector.detect(details["image"]).faces
            if len(faces) != 1:
                raise EnrollmentError(f"{original_name}: expected one detected face; found {len(faces)}.")
            quality_problem = recognition._quality_problem(faces[0])
            if quality_problem:
                raise EnrollmentError(f"{original_name}: {quality_problem}")
            detected.append((original_name, image_bytes, details, tags, faces[0]))
    except EnrollmentError:
        raise
    except Exception as exc:
        raise EnrollmentError(f"Encrypted embedding enrollment is unavailable: {exc}") from exc

    target = DATA_ROOT / "enrollment" / student_id
    if retain_raw:
        target.mkdir(parents=True, exist_ok=True)
    stored: list[dict] = []
    written_paths: list[Path] = []
    template_id_before = 0
    try:
        from recognition.store import initialize_embedding_store
        initialize_embedding_store(DATABASE_PATH)
        with connect(DATABASE_PATH) as db:
            template_id_before = db.execute(
                "SELECT COALESCE(MAX(embedding_id), 0) FROM embedding_templates WHERE student_id = ?",
                (student_id,),
            ).fetchone()[0]
        for original_name, _, _, _, face in detected:
            result = recognition.enroll(student_id, face)
            if not result.added:
                raise EnrollmentError(f"{original_name}: enrollment embedding already exists; duplicate image not added.")
        with connect(DATABASE_PATH) as db:
            for original_name, _, details, variation_tags, _ in detected:
                if retain_raw:
                    filename = f"face_{details['sha256'][:16]}.jpg"
                    destination = target / filename
                    ok, encoded = cv2.imencode(".jpg", details["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not ok:
                        raise EnrollmentError(f"Could not encode {original_name} as JPEG.")
                    destination.write_bytes(encoded.tobytes())
                    written_paths.append(destination)
                    relative_path = destination.relative_to(DATA_ROOT).as_posix()
                    sample_digest = details["sha256"]
                    sample_phash = details["perceptual_hash"]
                else:
                    # Do not retain a stable hash or perceptual signature of deleted pixels.
                    sample_key = secrets.token_hex(24)
                    relative_path = f"enrollment/{student_id}/not_retained/{sample_key}"
                    sample_digest = secrets.token_hex(32)
                    sample_phash = None
                db.execute(
                    """INSERT INTO image_samples
                       (student_id, relative_path, sha256, perceptual_hash, width, height, blur_score,
                        variation_tags, captured_at, raw_retained)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (student_id, relative_path, sample_digest, sample_phash, details["width"],
                     details["height"], details["blur_score"], variation_tags, _now(), int(retain_raw)),
                )
                stored.append({"file": original_name if not retain_raw else Path(relative_path).name,
                               "width": details["width"], "height": details["height"],
                               "blur_score": round(details["blur_score"], 1), "raw_retained": retain_raw})
            _insert_audit(db, "student.images_added", actor["username"], actor_admin_id,
                          "student", student_id, {"image_count": len(stored), "raw_retained": retain_raw})
    except Exception:
        for path in written_paths:
            path.unlink(missing_ok=True)
        # A failed batch must not leave usable facial templates behind.
        try:
            with connect(DATABASE_PATH) as db:
                db.execute("DELETE FROM embedding_templates WHERE student_id = ? AND embedding_id > ?",
                           (student_id, template_id_before))
        except Exception:
            pass
        raise
    return stored


def add_dataset_sample(split: str, category: str, filename: str, image_bytes: bytes,
                       label: str = "", notes: str = "", authorized: bool = False,
                       actor_admin_id: str | None = None) -> str:
    """Save an authorized test, unknown, or spoof sample into its category."""
    if not authorized:
        raise EnrollmentError("Confirm documented permission for the sample before adding it.")
    initialize_database(DATABASE_PATH)
    with connect(DATABASE_PATH) as db:
        actor = _require_role(db, actor_admin_id, {"admin", "teacher"})
    if split not in DATASET_CATEGORIES or category not in DATASET_CATEGORIES[split]:
        raise EnrollmentError("Unknown dataset split or category.")
    if split == "unknown" and not label.strip():
        raise EnrollmentError("Assign a consistent non-identifying label (for example U-01) to count unknown identities.")
    suffix = Path(filename).suffix.lower()
    is_video = split == "spoof" and category == "video_replays" and suffix in {".mp4", ".mov", ".avi", ".webm"}
    if is_video:
        digest = hashlib.sha256(image_bytes).hexdigest()
        ensure_dataset_folders()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False, dir=DATA_ROOT / "spoof" / category) as temp:
            temp.write(image_bytes)
            temp_path = Path(temp.name)
        capture = cv2.VideoCapture(str(temp_path))
        ok, first_frame = capture.read()
        capture.release()
        temp_path.unlink(missing_ok=True)
        if not ok or first_frame is None:
            raise EnrollmentError("The video replay sample could not be decoded.")
        height, width = first_frame.shape[:2]
        if min(width, height) < 160:
            raise EnrollmentError("Video resolution is too small; use at least 160 pixels on the short side.")
        with connect(DATABASE_PATH) as db:
            duplicate_row = db.execute("SELECT relative_path FROM dataset_samples WHERE sha256 = ?", (digest,)).fetchone()
            duplicate_enrollment = db.execute("SELECT relative_path FROM image_samples WHERE sha256 = ?", (digest,)).fetchone()
        if duplicate_row or duplicate_enrollment:
            prior = duplicate_row or duplicate_enrollment
            raise EnrollmentError(f"Exact duplicate sample already exists at {prior[0]}.")
        details = {"sha256": digest}
    else:
        details = inspect_image(image_bytes)
        duplicate = find_duplicate(DATABASE_PATH, details["sha256"], details["perceptual_hash"])
        if duplicate:
            raise EnrollmentError(f"Duplicate sample already exists at {duplicate['path']}.")
    ensure_dataset_folders()
    if is_video:
        suffix = suffix
    elif suffix not in {".jpg", ".jpeg", ".png"}:
        suffix = ".jpg"
    dest_name = f"{details['sha256'][:16]}{suffix}"
    destination = DATA_ROOT / split / category / dest_name
    if is_video:
        destination.write_bytes(image_bytes)
    else:
        ok, encoded = cv2.imencode(".jpg", details["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise EnrollmentError("Could not encode image.")
        destination.write_bytes(encoded.tobytes())
    relative = destination.relative_to(DATA_ROOT).as_posix()
    initialize_database(DATABASE_PATH)
    try:
        with connect(DATABASE_PATH) as db:
            db.execute(
                "INSERT INTO dataset_samples (split, category, relative_path, sha256, label, notes, authorized, added_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                (split, category, relative, details["sha256"], label.strip(), notes.strip(), _now()),
            )
            _insert_audit(db, "dataset.sample_added", actor["username"], actor_admin_id,
                          "dataset_sample", relative, {"split": split, "category": category})
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return relative


def withdraw_and_delete_student(student_id: str, confirm: bool = False,
                                actor_admin_id: str | None = None) -> None:
    """Withdraw a student and permanently remove their enrollment images/metadata."""
    if not confirm:
        raise EnrollmentError("Explicit deletion confirmation is required.")
    student_id = safe_student_id(student_id)
    initialize_database(DATABASE_PATH)
    if not actor_admin_id:
        raise EnrollmentError("An authenticated administrator is required to delete student data.")
    with connect(DATABASE_PATH) as db:
        row = db.execute("SELECT student_id FROM students WHERE student_id = ?", (student_id,)).fetchone()
        if not row:
            raise EnrollmentError("Student ID was not found.")
        paths = [r[0] for r in db.execute("SELECT relative_path FROM image_samples WHERE student_id = ?", (student_id,))]
        paths.extend(r[0] for r in db.execute("SELECT relative_path FROM dataset_samples WHERE label = ?", (student_id,)))
    delete_student_data(student_id, DATABASE_PATH, actor_admin_id=actor_admin_id)
    with connect(DATABASE_PATH) as db:
        db.execute("VACUUM")
    (DATA_ROOT / "metadata_export.csv").unlink(missing_ok=True)
    (DATA_ROOT / "attendance_export.csv").unlink(missing_ok=True)
    for relative in paths:
        path = (DATA_ROOT / relative).resolve()
        if path.is_relative_to(DATA_ROOT.resolve()):
            path.unlink(missing_ok=True)
    folder = (DATA_ROOT / "enrollment" / student_id).resolve()
    if folder.is_relative_to((DATA_ROOT / "enrollment").resolve()) and folder.exists():
        for child in folder.iterdir():
            if child.is_file():
                child.unlink()
        folder.rmdir()
    manifest = DATA_ROOT / "liveness" / "manifest.csv"
    if manifest.is_file():
        import csv
        with manifest.open("r", newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
            columns = list(rows[0]) if rows else []
        if "identity_id" in columns:
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(row for row in rows if row.get("identity_id") != student_id)


def process_expired_retention(actor_admin_id: str, as_of: date | None = None) -> int:
    """Permanently remove expired students and linked data; deletion events omit their IDs."""
    initialize_database(DATABASE_PATH)
    reference_date = (as_of or datetime.now(timezone.utc).date()).isoformat()
    with connect(DATABASE_PATH) as db:
        _require_role(db, actor_admin_id, {"admin"})
        expired = [row[0] for row in db.execute(
            "SELECT student_id FROM students WHERE synthetic=0 AND withdrawn_at IS NULL "
            "AND retention_until IS NOT NULL AND retention_until <= ? ORDER BY retention_until",
            (reference_date,),
        ).fetchall()]
    for student_id in expired:
        withdraw_and_delete_student(student_id, confirm=True, actor_admin_id=actor_admin_id)
    return len(expired)


def dataset_summary() -> dict:
    """Report coverage, image quality counts, and assignment target progress."""
    initialize_database(DATABASE_PATH)
    with connect(DATABASE_PATH) as db:
        students = db.execute(
            "SELECT s.student_id, s.synthetic, COUNT(i.sample_id) AS images "
            "FROM students s LEFT JOIN image_samples i ON i.student_id = s.student_id "
            "WHERE s.withdrawn_at IS NULL GROUP BY s.student_id"
        ).fetchall()
        dataset = db.execute("SELECT split, category, COUNT(*) AS count FROM dataset_samples GROUP BY split, category").fetchall()
        unknown_identities = db.execute(
            "SELECT COUNT(DISTINCT label) FROM dataset_samples WHERE split = 'unknown' AND label != ''"
        ).fetchone()[0]
        spoof_samples = db.execute("SELECT COUNT(*) FROM dataset_samples WHERE split = 'spoof'").fetchone()[0]
        blurry = db.execute("SELECT COUNT(*) FROM image_samples WHERE blur_score < ?", (BLUR_THRESHOLD,)).fetchone()[0]
        unmeasured_quality = db.execute(
            "SELECT COUNT(*) FROM image_samples WHERE blur_score IS NULL OR perceptual_hash IS NULL"
        ).fetchone()[0]
    real = [s for s in students if not s["synthetic"]]
    return {
        "active_students": len(real),
        "synthetic_records": sum(1 for s in students if s["synthetic"]),
        "students_with_10_images": sum(1 for s in real if s["images"] >= MIN_IMAGES_PER_STUDENT),
        "enrollment_images": sum(s["images"] for s in real),
        "students_missing_images": sum(1 for s in real if s["images"] < MIN_IMAGES_PER_STUDENT),
        "incomplete_students": [
            {"student_id": s["student_id"], "image_count": s["images"],
             "images_needed": max(0, MIN_IMAGES_PER_STUDENT - s["images"])}
            for s in real if s["images"] < MIN_IMAGES_PER_STUDENT
        ],
        "blurry_images": blurry,
        "unmeasured_quality_images": unmeasured_quality,
        "dataset_categories": {f"{r['split']}/{r['category']}": r["count"] for r in dataset},
        "unknown_identities": unknown_identities,
        "spoof_samples": spoof_samples,
        "targets": {"students": f"{MIN_STUDENTS}–{MAX_STUDENTS}", "images_per_student": MIN_IMAGES_PER_STUDENT,
                    "unknown_identities": MIN_UNKNOWN_IDENTITIES, "spoof_samples": MIN_SPOOF_SAMPLES},
    }


def export_metadata_csv(destination: str | Path, actor_admin_id: str | None = None) -> Path:
    """Export student, image, and test-sample metadata (no images or embeddings)."""
    import csv

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    initialize_database(DATABASE_PATH)
    with connect(DATABASE_PATH) as db, target.open("w", newline="", encoding="utf-8") as stream:
        actor = _require_role(db, actor_admin_id, {"admin", "teacher"})
        writer = csv.writer(stream)
        writer.writerow(["record_type", "student_id", "roll_no", "full_name", "course_section", "consent_given", "synthetic",
                         "image_count", "relative_path", "split", "category", "label", "notes", "authorized", "width", "height",
                         "blur_score", "variation_tags", "retention_until", "captured_or_added_at"])
        students = db.execute(
            "SELECT s.*, COUNT(i.sample_id) AS image_count FROM students s LEFT JOIN image_samples i "
            "ON s.student_id = i.student_id WHERE s.withdrawn_at IS NULL GROUP BY s.student_id ORDER BY s.student_id"
        ).fetchall()
        for student in students:
            images = db.execute("SELECT * FROM image_samples WHERE student_id = ? ORDER BY sample_id", (student["student_id"],)).fetchall()
            if images:
                for image in images:
                    writer.writerow(["enrollment_image", student["student_id"], student["roll_no"], student["full_name"],
                                     student["course_section"], student["consent_given"], student["synthetic"],
                                     student["image_count"], image["relative_path"], "enrollment", "", "", "",
                                     1, image["width"], image["height"], image["blur_score"], image["variation_tags"],
                                     student["retention_until"], image["captured_at"]])
            else:
                writer.writerow(["student", student["student_id"], student["roll_no"], student["full_name"], student["course_section"],
                                 student["consent_given"], student["synthetic"], 0, "", "", "", "", "", "", "", "", "", "",
                                 student["retention_until"], student["created_at"]])
        samples = db.execute("SELECT * FROM dataset_samples ORDER BY split, category, sample_id").fetchall()
        for sample in samples:
            writer.writerow(["dataset_sample", "", "", "", "", "", "", "", sample["relative_path"], sample["split"],
                             sample["category"], sample["label"], sample["notes"], sample["authorized"], "", "", "", "",
                             "", sample["added_at"]])
        _insert_audit(db, "dataset.metadata_export", actor["username"], actor_admin_id,
                      "dataset_export", target.name)
    return target


def create_synthetic_sample_records(count: int = 3, actor_admin_id: str | None = None) -> int:
    """Create clearly labeled synthetic metadata records only; never creates faces."""
    if not 1 <= count <= 50:
        raise EnrollmentError("Synthetic record count must be between 1 and 50.")
    initialize_database(DATABASE_PATH)
    created = 0
    with connect(DATABASE_PATH) as db:
        actor = _require_role(db, actor_admin_id, {"admin"})
        for index in range(1, count + 1):
            student_id = f"SYNTH-{index:03d}"
            cursor = db.execute(
                """INSERT OR IGNORE INTO students
                   (student_id, full_name, course_section, consent_given, synthetic, created_at)
                   VALUES (?, ?, '', 0, 1, ?)""",
                (student_id, f"Synthetic Student {index:03d}", _now()),
            )
            created += cursor.rowcount
        _insert_audit(db, "student.synthetic_records_created", actor["username"], actor_admin_id,
                      "student", None, {"count": created})
    return created
