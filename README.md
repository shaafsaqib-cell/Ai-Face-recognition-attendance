# Automated Attendance via Face Recognition

Beginner-friendly project structure for a BSCS AI project. Student enrollment,
dataset management, YuNet detection, pretrained SFace matching, and blink/head
movement challenge-response are implemented. Texture anti-spoofing and
automatic attendance decisions remain to be implemented.

## Quick start

Use Python 3.10 or newer.

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Download the YuNet model for detection; download SFace before extracting or matching embeddings.
4. Launch the local enrollment and dataset interface with `python main.py` (or `streamlit run ui/app.py`).

## Module map

- `detection/face_detector.py`: multi-face YuNet detection, boxes, confidence, crops, timing, and duplicate-frame skipping.
- `detection/preprocessing.py`: clipped crops, focus/exposure checks, and optional resize.
- `detection/image_test.py`, `detection/webcam_test.py`, `detection/video_test.py`: command-line demos.
- `detection/demo_app.py`: Streamlit webcam snapshot, image upload, and video upload demo.
- `recognition/embeddings.py`: extract normalized SFace features from aligned YuNet face crops.
- `recognition/matcher.py`: create per-student centroids and compare with cosine similarity.
- `recognition/store.py`: encrypt and store one template per enrollment image in SQLite.
- `recognition/service.py`: enrollment, latency measurement, conservative decisions, and calibrated matching.
- `recognition/unknown_rejection.py`: unknown, uncertain, recognized, and manual-review decisions.
- `recognition/calibration.py`, `recognition/calibrate_threshold.py`: derive a cosine threshold from held-out known and unknown validation faces.
- `recognition/enroll_embeddings.py`, `recognition/test_known.py`, `recognition/test_unknown.py`: local template creation and known/unknown verification scripts.
- `liveness/blink_detection.py`: EAR calculation and temporal open-close-open blink checks.
- `liveness/head_movement.py`: neutral-baseline head turn checks using YuNet landmarks.
- `liveness/challenge.py`, `liveness/service.py`, `liveness/decision.py`: random timed challenges, one-use IDs, frame-sequence tracking, and liveness decisions.
- `liveness/landmarks.py`, `liveness/webcam_demo.py`: OpenCV LBF eye landmarks and local webcam demonstration.
- `liveness/lbp_texture.py`: spatial LBP histograms and trained SVM inference.
- `liveness/lbp_dataset.py`, `liveness/train_lbp.py`, `liveness/evaluate_lbp.py`: leakage-checked manifest loading, validation calibration, and per-attack test reports/graphs.
- `attendance/engine.py`: per-frame multi-face recognition plus both liveness decisions, fail-closed attendance gates, per-person/per-frame timing, and reason audits.
- `attendance/manager.py`: create/close class sessions, enforce all evidence before marking, and store attendance/audit metadata without biometric images.
- `attendance/factory.py`, `attendance/webcam_demo.py`, `attendance/video_test.py`: load calibrated local modules, run live webcam attendance, or test saved videos in dry-run mode.
- `database/operations.py`: SQLite persistence for enrollment and dataset metadata.
- `enrollment/service.py`: consent-gated registration, capture checks, duplicate screening, deletion, statistics, and CSV export.
- `security/biometric_store.py`: Fernet encryption/decryption for biometric templates and an explicit deletion helper.
- `evaluation/metrics.py`: compute recognition, liveness, and timing metrics.
- `ui/app.py`: Streamlit enrollment, dataset ingestion, statistics, export, and deletion interface.
- `experiments/`: record reproducible experiment notes and configurations.
- `tests/`: includes persistence-gate checks proving recognition alone cannot mark attendance.
- `data/`: local enrollment, test, and spoof samples; do not commit personal data.
- `models/`: model files; obtain and document their source and license separately.
- `outputs/`: generated reports and plots; do not commit sensitive outputs.

## Data and privacy

Only use consented data. Keep student images, embeddings, databases, encryption
keys, and generated reports out of version control. Prefer storing encrypted
templates over retaining source face images, and define a retention/deletion
policy before collecting data.

## Current status

Enrollment, dataset management, YuNet face detection, SFace feature matching,
and blink/head-turn challenge response plus the LBP/SVM anti-spoof pipeline are
available. The attendance decision engine and SQLite record gate are implemented.
The LBP model still requires a labeled dataset and has no measured project
results. Teacher authentication and the full attendance dashboard remain
unimplemented. The app currently has no login;
restrict access to the machine and project folder while using it.

See `docs/consent_form_template.md` for the written consent template and
`data/README.md` for collection targets and folder organization.

## YuNet face detection

YuNet is a small convolutional face detector. OpenCV's `FaceDetectorYN` API runs
the ONNX model on each BGR frame and returns face rectangles, five facial
landmark points, and a confidence score. It can find multiple faces at once.
The detector filters low-confidence, very small, blurry, and near-black or
washed-out face crops. Angled faces and varied lighting can still reduce recall;
evaluate thresholds with your own consented classroom data. This module only
detects faces; it does not identify people.

Download the **actual** `face_detection_yunet_2023mar.onnx` model from the
[OpenCV Zoo model page](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
or the [OpenCV Zoo model files](https://huggingface.co/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
Save it as `models/face_detection_yunet_2023mar.onnx`. For a PowerShell download
from the OpenCV Zoo mirror, run this from the project root:

```powershell
Invoke-WebRequest -Uri "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile "models/face_detection_yunet_2023mar.onnx"
```

The detector checks for a missing, tiny, or Git LFS pointer file and reports an
actionable error. The current OpenCV Zoo README identifies `2023mar` as the
fixed-shape export suited to the OpenCV 4 DNN backend used here. Its newer
`2026may` dynamic-shape export is documented for OpenCV 5.x with the ONNX Runtime
engine, so use the model matching your OpenCV backend.

Run the demos from the project root:

```powershell
python -m detection.webcam_test
python -m detection.image_test .\path\to\image.jpg --show
python -m detection.video_test .\path\to\video.mp4 --frame-step 2
streamlit run detection/demo_app.py
```

The webcam and video runners show boxes, confidence, and detection time. The
video runner can skip frames with `--frame-step`; the detector also avoids
rerunning on an exactly repeated frame. Run the unit tests with:

```powershell
python -m unittest discover -s tests -p "test_face_detector.py"
```

## SFace recognition

SFace is a pretrained feature extractor. It turns a face into a normalized
numeric vector (an embedding); this project does not train or fine-tune the
model. YuNet's five landmarks align the face before SFace extracts features.
Each consented enrollment image contributes one encrypted vector. The system
averages and renormalizes a student's vectors into one centroid, then computes
cosine similarity against each student's centroid. Similarity is a score, not a
probability.

There is no baked-in match cutoff. Without validation calibration, the system
will not automatically return a student ID. See
[docs/recognition.md](docs/recognition.md) for SFace model download, encryption
key setup, template enrollment, validation layout, threshold calibration, and
known/unknown verification commands. Calibration is tied to the exact SFace
model hash; recalibrate after changing the model.

See [docs/liveness.md](docs/liveness.md) for the LBF landmark model setup, webcam
challenge flow, evaluation guidance, and limitations against print, screen, and
replay attacks.

See [docs/lbp_antispoof.md](docs/lbp_antispoof.md) for the LBP/SVM dataset
manifest, split validation, training, calibration, test metrics, generated
figures, and method limitations.

For the combined engine, first add an active course in the admin dashboard, then
run `python -m attendance.webcam_demo --session-id <unique-id> --course-id <course-id>`
after all models, calibrated recognition threshold, encrypted student templates,
and trained LBP model are ready. Use `python -m attendance.video_test <video>`
for a saved-video dry run; it never marks attendance.

See [docs/attendance_engine.md](docs/attendance_engine.md) for the decision
policy, required calibration artifacts, run commands, and current test limits.

## SQLite attendance and admin access

The local SQLite database lives at `database/attendance.sqlite3`. Existing
enrollment data is migrated as tables are initialized. The schema stores student
and course records, encrypted `embedding_templates`, sessions, attendance,
decision events, admin accounts, and audit logs. Attendance is unique per
student per session; persistence rechecks recognition, image quality, motion
challenge, and LBP evidence before writing a present record.

Run `streamlit run ui/app.py`. On first launch, create the bootstrap admin with
a password of at least 12 characters. Admins manage users, courses, enrollment,
and deletion; teachers can manage capture and review attendance; viewers can
search and export attendance. Passwords use salted scrypt hashes. Embeddings
remain encrypted with the externally supplied `FACE_EMBEDDING_FERNET_KEY` and
are never sent to the UI. Keep the database directory restricted to authorized
local users and keep the encryption key outside the project folder.

Attendance search, corrections, and exports are audited. Manual corrections
require an admin or teacher role and a reason. Student deletion removes linked
templates, attendance, test labels, local image files, generated project CSVs,
and matching LBP manifest rows while retaining an anonymized deletion audit
event. Run database tests with `python -m unittest discover -s tests -p "test_database_operations.py"`
and attendance persistence tests with `python -m unittest discover -s tests -p "test_attendance_manager.py"`.
