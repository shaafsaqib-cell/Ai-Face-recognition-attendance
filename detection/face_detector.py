"""CPU-friendly multi-face detection with OpenCV's YuNet FaceDetectorYN API.

This module detects faces only. It does not identify people or compare faces.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
import cv2
import numpy as np

from detection.preprocessing import assess_face_quality, crop_face

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_detection_yunet_2023mar.onnx"


class FaceDetectorError(RuntimeError):
    """Raised when YuNet cannot be loaded or an input frame is invalid."""


@dataclass
class FaceDetection:
    """One accepted face detection, in original-frame pixel coordinates."""

    bbox: tuple[int, int, int, int]
    confidence: float
    landmarks: tuple[tuple[int, int], ...]
    crop: np.ndarray
    blur_score: float
    brightness: float
    crop_origin: tuple[int, int] = (0, 0)


@dataclass
class DetectionBatch:
    """Face detections and timing information for one input frame."""

    faces: list[FaceDetection]
    elapsed_ms: float
    skipped_duplicate: bool = False


def _clone_batch(batch: DetectionBatch) -> DetectionBatch:
    """Copy cached data so callers cannot mutate the detector's cache."""
    faces = [
        FaceDetection(face.bbox, face.confidence, face.landmarks, face.crop.copy(), face.blur_score,
                      face.brightness, face.crop_origin)
        for face in batch.faces
    ]
    return DetectionBatch(faces, 0.0, skipped_duplicate=True)


class FaceDetector:
    """YuNet wrapper for webcam, image, and video frames.

    The default is OpenCV's 2023mar YuNet ONNX file. Put it in ``models/`` or
    pass ``model_path`` explicitly. Detection runs with OpenCV DNN on CPU.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.30,
        min_face_size: tuple[int, int] = (40, 40),
        min_blur_score: float = 3.0,
        max_processing_width: int = 1280,
        top_k: int = 5000,
        skip_duplicate_frames: bool = True,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.min_face_size = min_face_size
        self.min_blur_score = float(min_blur_score)
        self.max_processing_width = int(max_processing_width)
        self.skip_duplicate_frames = skip_duplicate_frames
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("score_threshold must be between 0 and 1.")
        if not 0.0 < self.nms_threshold <= 1.0:
            raise ValueError("nms_threshold must be greater than 0 and at most 1.")
        if len(min_face_size) != 2 or min_face_size[0] < 1 or min_face_size[1] < 1:
            raise ValueError("min_face_size must contain two positive pixel dimensions.")
        if not self.model_path.is_file():
            raise FaceDetectorError(
                f"YuNet model not found: {self.model_path}. Download the official "
                "face_detection_yunet_2023mar.onnx file; see README.md."
            )
        if self.model_path.stat().st_size < 10_000:
            raise FaceDetectorError(
                f"Model file is unexpectedly small: {self.model_path}. It may be a Git LFS pointer, not the ONNX model."
            )
        try:
            # A Git LFS pointer can be several hundred bytes and is not a usable ONNX model.
            with self.model_path.open("rb") as model_file:
                if model_file.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise FaceDetectorError("The model path contains a Git LFS pointer. Download the actual ONNX file.")
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (320, 320),
                self.score_threshold,
                self.nms_threshold,
                top_k,
                cv2.dnn.DNN_BACKEND_OPENCV,
                cv2.dnn.DNN_TARGET_CPU,
            )
            if self._detector is None:
                raise FaceDetectorError("OpenCV returned no YuNet detector. Check that the ONNX file is valid.")
        except FaceDetectorError:
            raise
        except (AttributeError, cv2.error) as exc:
            raise FaceDetectorError(
                "Could not initialize YuNet. Install a recent opencv-python build "
                "(4.10 or newer) and check that the ONNX model is valid."
            ) from exc

        self._input_size: tuple[int, int] | None = None
        self._last_frame_key: bytes | None = None
        self._last_frame: np.ndarray | None = None
        self._last_batch: DetectionBatch | None = None
        self.last_process_ms = 0.0

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise FaceDetectorError("Input frame is empty or is not a NumPy image.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise FaceDetectorError("Input frame must be a 3-channel BGR image.")

    @staticmethod
    def _frame_key(frame: np.ndarray) -> bytes:
        """Create a cheap content key to skip exactly repeated video frames."""
        tiny = cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY)
        return hashlib.blake2b(gray.tobytes(), digest_size=12).digest()

    def _set_input_size(self, width: int, height: int) -> None:
        size = (width, height)
        if size != self._input_size:
            self._detector.setInputSize(size)
            self._input_size = size

    def detect(self, frame: np.ndarray) -> DetectionBatch:
        """Detect all qualifying faces in a BGR frame and return their crops.

        ``elapsed_ms`` measures the current YuNet run. An exact duplicate frame
        reuses cached detections and reports ``skipped_duplicate=True``.
        """
        self._validate_frame(frame)
        frame_key = self._frame_key(frame) if self.skip_duplicate_frames else None
        if (
            frame_key is not None
            and frame_key == self._last_frame_key
            and self._last_batch is not None
            and self._last_frame is not None
            and frame.shape == self._last_frame.shape
            and np.array_equal(frame, self._last_frame)
        ):
            self.last_process_ms = 0.0
            return _clone_batch(self._last_batch)

        original_height, original_width = frame.shape[:2]
        scale = 1.0
        work_frame = frame
        if self.max_processing_width > 0 and original_width > self.max_processing_width:
            scale = self.max_processing_width / original_width
            work_frame = cv2.resize(
                frame,
                (self.max_processing_width, max(1, int(round(original_height * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        height, width = work_frame.shape[:2]
        self._set_input_size(width, height)
        start = time.perf_counter()
        try:
            _, raw_faces = self._detector.detect(work_frame)
        except cv2.error as exc:
            raise FaceDetectorError(f"YuNet failed to process the frame: {exc}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        faces: list[FaceDetection] = []
        if raw_faces is not None:
            for row in np.asarray(raw_faces):
                x, y, box_width, box_height = (float(value) for value in row[:4])
                if float(row[-1]) < self.score_threshold:
                    continue
                if box_width < self.min_face_size[0] or box_height < self.min_face_size[1]:
                    continue
                # Convert detections from the optional resized image back to the source frame.
                x0 = max(0, int(round(x / scale)))
                y0 = max(0, int(round(y / scale)))
                x1 = min(original_width, int(round((x + box_width) / scale)))
                y1 = min(original_height, int(round((y + box_height) / scale)))
                if x1 <= x0 or y1 <= y0:
                    continue
                bbox = (x0, y0, x1 - x0, y1 - y0)
                crop = crop_face(frame, bbox, padding=0.08)
                padding_x = int(round(bbox[2] * 0.08))
                padding_y = int(round(bbox[3] * 0.08))
                crop_origin = (max(0, x0 - padding_x), max(0, y0 - padding_y))
                quality = assess_face_quality(crop)
                if crop.size == 0 or quality.blur_score < self.min_blur_score or quality.is_extreme_exposure:
                    continue
                points: list[tuple[int, int]] = []
                if len(row) >= 15:
                    for point_x, point_y in np.asarray(row[4:14]).reshape(5, 2):
                        points.append((int(round(float(point_x) / scale)), int(round(float(point_y) / scale))))
                faces.append(
                    FaceDetection(
                        bbox=bbox,
                        confidence=float(row[-1]),
                        landmarks=tuple(points),
                        crop=crop,
                        blur_score=quality.blur_score,
                        brightness=quality.brightness,
                        crop_origin=crop_origin,
                    )
                )

        batch = DetectionBatch(faces=faces, elapsed_ms=elapsed_ms)
        self.last_process_ms = elapsed_ms
        self._last_frame_key = frame_key
        self._last_frame = frame.copy() if frame_key is not None else None
        self._last_batch = batch if frame_key is not None else None
        return batch


def draw_detections(
    frame: np.ndarray,
    batch: DetectionBatch,
    color: tuple[int, int, int] = (0, 220, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Return a copy of the frame with face boxes and confidence labels."""
    FaceDetector._validate_frame(frame)
    output = frame.copy()
    for index, face in enumerate(batch.faces, start=1):
        x, y, width, height = face.bbox
        cv2.rectangle(output, (x, y), (x + width, y + height), color, thickness)
        cv2.putText(
            output,
            f"Face {index}: {face.confidence:.2f}",
            (x, max(18, y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return output
