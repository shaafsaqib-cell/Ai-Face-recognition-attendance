# SFace enrollment, matching, and threshold calibration

## Model files

Download the pretrained `face_recognition_sface_2021dec.onnx` file from the
[OpenCV Zoo SFace directory](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
or the [OpenCV Zoo model files](https://huggingface.co/opencv/opencv_zoo/tree/main/models/face_recognition_sface).
Save it as `models/face_recognition_sface_2021dec.onnx`. It is an inference
model: this project extracts its features and does not train or fine-tune it.

The loader verifies that the file exists, is not a Git LFS pointer, and is a
plausible model size. It also records the file's SHA-256 digest so a threshold
calibration cannot silently be reused with different SFace weights. OpenCV's
`FaceRecognizerSF` loads the ONNX model on CPU.

PowerShell download from the OpenCV Zoo mirror (run from the project root):

```powershell
Invoke-WebRequest -Uri "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" -OutFile "models/face_recognition_sface_2021dec.onnx"
```

## Create the encryption key

Before adding or matching templates, set a Fernet key in the current PowerShell
session. Keep a secure backup outside the repository. If it is lost, the stored
embeddings cannot be decrypted.

```powershell
$key = python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
$env:FACE_EMBEDDING_FERNET_KEY = $key
```

The program never creates a default key and never writes the key to the database.
The environment variable must be set again in each new terminal session.

## Enroll SFace templates

After the student has written consent and at least 10 varied images in
`data/enrollment/<student_id>/`, run:

```powershell
python -m recognition.enroll_embeddings <student-id>
```

In the current workspace, there is only one enrollment photo per student. That
is enough to exercise template extraction once the model and local dependencies
are installed, but it does not satisfy the assignment's 10-image-per-student
dataset target or provide a reliable estimate of within-student variation.

The script expects one acceptable face per image. Each distinct image becomes a
separate encrypted embedding row in SQLite. Exact source crops and near-identical
embedding vectors are skipped. During matching, each student's rows are averaged
and the average is normalized, giving one centroid per identity.

An embedding is a list of numbers describing facial features. Both query and
student-centroid vectors are normalized to length 1. Cosine similarity is then
their dot product (equivalently, the cosine of the angle between the vectors):
closer directions produce a higher score. A high score is evidence of
similarity, not a probability that the person is a particular student.

## Calibrate the match threshold

Use directories with one identity folder per student/person and still images
inside. `data/enrollment/` is the enrollment gallery. Create `data/validation/`
with held-out images from enrolled students and authorized unknown people, for
example:

```text
data/validation/
├── <enrolled-student-id>/
│   └── held-out images from a separate capture session
└── unknown_U01/
    └── authorized images of a person absent from enrollment
```

Do not reuse enrollment images as validation images. Unknown people must not
appear in the enrollment folders. All faces must be collected with permission.
With one image per identity, create additional, separately captured and
consented images for both the enrollment gallery and held-out known validation
probes. Keep the validation images out of `data/enrollment/`.
Then run:

```powershell
python -m recognition.calibrate_threshold `
  --enrollment-dir data/enrollment `
  --validation-dir data/validation `
  --target-far 0.01
```

The script extracts embeddings locally, evaluates identity centroids on held-out
known and unknown probes, and writes `recognition/calibrated_threshold.json`.
It selects the lowest cosine threshold whose observed validation false-accept
rate meets the requested target. If the validation data cannot meet the target,
calibration fails instead of inventing a threshold. Recalibrate when the SFace
model or representative camera conditions change. The calibration output is
ignored by Git and contains metrics/model hashes, not images or face embeddings.

The `--ambiguity-margin` setting controls how close the top two identity scores
may be before a teacher must review them. It is configurable separately from the
calibrated identity threshold. Check manual-review volume on validation data.

Decision behavior is conservative: low-quality crops return `uncertain`; an
ambiguous top-two score returns `uncertain` with `manual_review_required=True`;
missing calibration returns `manual_review`; a below-threshold face returns
`unknown`; only a score above threshold with a clear margin returns `recognized`
and populates `student_id`. A manual-review candidate is kept separate from the
final student ID.

## Verify known and unknown probes

After enrollment and calibration, use consented held-out samples:

```powershell
python -m recognition.test_known <student-id> data/validation/<student-id>/held-out.jpg
python -m recognition.test_unknown data/validation/unknown_U01/unknown.jpg
```

The known probe passes only when the expected ID is recognized. The unknown
probe passes when the system returns no student ID, including uncertain or
manual-review outcomes.
