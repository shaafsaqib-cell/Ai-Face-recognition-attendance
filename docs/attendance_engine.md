# Integrated attendance decision engine

`attendance.engine.AttendanceDecisionEngine.process_frame()` is the single
frame entry point. It runs YuNet detection, per-face quality checks, calibrated
SFace recognition, a per-track randomized blink/head-turn challenge, and the
trained LBP/SVM texture decision. Each face receives a decision, reason list,
recognition/liveness evidence, person-processing time, and frame-processing
time. A transition-level SQLite audit event stores the reason and scores; it
does not store face images or embeddings.

## Attendance policy

| Conditions | Decision |
|---|---|
| Poor quality or face tracking/identity is ambiguous | `manual_review` |
| SFace says unknown | `rejected_unknown` |
| SFace is uncertain or below its validation threshold | `manual_review` |
| Either liveness check detects a spoof and neither contradicts it | `rejected_spoof` |
| Motion and texture checks conflict | `manual_review` |
| Motion is pending and LBP says bona fide | `pending_liveness` |
| SFace recognized, motion challenge is live, and LBP says bona fide | `eligible` |
| All checks pass and an open session is selected | `attendance_marked` (or `already_marked`) |

The SQLite `mark_present()` function independently checks quality, recognition
status and score/cutoff, motion status/action, texture status and calibrated
cutoff/band, open session, and active consenting student before inserting a
record. A recognition match alone cannot satisfy it. One student can be marked
only once per session. Incomplete motion challenges are failed when a stream
ends.

## Prerequisites

Install the project requirements, including `opencv-contrib-python` and
`scikit-learn`. Add the YuNet ONNX, SFace ONNX, and LBF landmark model to
`models/`. The model sources and encryption-key setup are documented in
`README.md`, `docs/recognition.md`, and `docs/liveness.md`.

Before attendance can be enabled, the local database needs encrypted SFace
templates for active consented students, `recognition/calibrated_threshold.json`
from held-out known and unknown validation faces, and a locally trained
`outputs/lbp_pad.joblib` from the independent LBP training/validation dataset.
The project currently has one photo per student; it is insufficient for the
assignment's 10-image target and for reliable threshold calibration. LBP
training/testing also requires the labeled dataset described in
`docs/lbp_antispoof.md`. If any required file, key, or calibration is missing,
engine initialization fails or recognition/liveness returns a non-passing
decision; it never invents a pass threshold.

## Live webcam attendance

Use one unique class-session ID and a course/section label:

```powershell
python -m attendance.webcam_demo --session-id AI-2026-12-12-01 --course-section "BSCS-5 AI"
```

The window displays all detected faces, current decision states, challenge
prompts, and frame time. Press Q to close and close the attendance session. Use
`--camera`, `--challenge-timeout`, `--ambiguity-margin`, `--blink-open-ear`, and
`--head-turn-threshold` to configure camera and liveness/matching behavior. The
SFace similarity threshold and LBP cutoff/band come from validation calibration.

## Saved-video dry run

Run a labeled classroom recording without recording attendance:

```powershell
python -m attendance.video_test .\path\to\authorized_test_video.mp4 --show
```

This processes each frame, reports per-face decision counts and latency, and
writes an aggregate JSON summary under `outputs/`. The default challenge is
random. For repeatable challenge-response clips, use
`--challenge-action blink|turn_left|turn_right`; this option exists only on the
no-attendance video runner. End-of-stream finalizes any incomplete challenge
as rejected. Keep all clips consented/authorized and never use a dry run to
alter the class attendance record.

## Testing status

The SQLite gate tests verify that recognition alone is rejected and that
complete evidence can mark a student only once. Webcam and saved-video runners
are provided for end-to-end testing. The current workspace lacks YuNet/SFace/LBF
model files, a calibrated SFace threshold, encrypted SFace templates, a trained
LBP model, and an LBP manifest/test set, so no end-to-end camera/video result or
performance claim has been produced.
