"""Unit tests for YuNet wrapper behavior using a mocked OpenCV detector."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from detection.face_detector import FaceDetector, FaceDetectorError, DetectionBatch, FaceDetection, draw_detections
from detection.preprocessing import assess_face_quality, crop_face, preprocess_face


def fake_detection(x: float, y: float, width: float, height: float, score: float = 0.95) -> np.ndarray:
    """Create one YuNet output row: box, five landmark pairs, confidence."""
    landmarks = [x + width * 0.30, y + height * 0.35,
                 x + width * 0.70, y + height * 0.35,
                 x + width * 0.50, y + height * 0.55,
                 x + width * 0.35, y + height * 0.75,
                 x + width * 0.65, y + height * 0.75]
    return np.array([x, y, width, height, *landmarks, score], dtype=np.float32)


class FaceDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.model = Path(self.temp_dir.name) / "yunet.onnx"
        self.model.write_bytes(b"0" * 20_000)
        self.mock_yunet = Mock()
        self.create_patcher = patch("cv2.FaceDetectorYN.create", return_value=self.mock_yunet)
        self.create_patcher.start()
        self.addCleanup(self.create_patcher.stop)
        self.addCleanup(self.temp_dir.cleanup)
        rng = np.random.default_rng(24)
        self.frame = rng.integers(20, 235, size=(160, 180, 3), dtype=np.uint8)

    def make_detector(self, **kwargs) -> FaceDetector:
        return FaceDetector(model_path=self.model, min_face_size=(30, 30), **kwargs)

    def test_detects_multiple_faces_and_returns_crops_and_confidence(self) -> None:
        self.mock_yunet.detect.return_value = (
            1,
            np.vstack([fake_detection(10, 10, 70, 70, 0.91), fake_detection(95, 20, 60, 70, 0.88)]),
        )
        result = self.make_detector().detect(self.frame)
        self.assertEqual(len(result.faces), 2)
        self.assertAlmostEqual(result.faces[0].confidence, 0.91, places=5)
        self.assertEqual(result.faces[0].bbox, (10, 10, 70, 70))
        self.assertEqual(result.faces[0].crop.shape[2], 3)
        self.assertGreaterEqual(result.elapsed_ms, 0.0)
        self.mock_yunet.setInputSize.assert_called_once_with((180, 160))

    def test_rejects_too_small_and_low_confidence_faces(self) -> None:
        self.mock_yunet.detect.return_value = (
            1,
            np.vstack([fake_detection(10, 10, 20, 25, 0.99), fake_detection(60, 40, 70, 70, 0.30)]),
        )
        detector = self.make_detector(score_threshold=0.75)
        self.assertEqual(detector.detect(self.frame).faces, [])

    def test_skips_identical_duplicate_frame(self) -> None:
        self.mock_yunet.detect.return_value = (1, np.vstack([fake_detection(20, 20, 60, 60)]))
        detector = self.make_detector()
        first = detector.detect(self.frame)
        second = detector.detect(self.frame.copy())
        self.assertEqual(len(first.faces), 1)
        self.assertTrue(second.skipped_duplicate)
        self.assertEqual(second.elapsed_ms, 0.0)
        self.mock_yunet.detect.assert_called_once()

    def test_does_not_skip_different_frame_with_same_downsampled_key(self) -> None:
        self.mock_yunet.detect.return_value = (1, np.vstack([fake_detection(20, 20, 60, 60)]))
        detector = self.make_detector()
        detector.detect(self.frame)
        changed = self.frame.copy()
        changed[0, 0, 0] = 0 if changed[0, 0, 0] != 0 else 1
        detector.detect(changed)
        self.assertEqual(self.mock_yunet.detect.call_count, 2)

    def test_rejects_invalid_frame(self) -> None:
        detector = self.make_detector()
        with self.assertRaises(FaceDetectorError):
            detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))

    def test_missing_model_reports_helpful_error(self) -> None:
        with self.assertRaisesRegex(FaceDetectorError, "Download"):
            FaceDetector(Path(self.temp_dir.name) / "missing.onnx")

    def test_draw_detections_returns_annotated_copy(self) -> None:
        face = FaceDetection((10, 12, 50, 60), 0.9, (), self.frame[12:72, 10:60], 10.0, 120.0)
        batch = DetectionBatch([face], 2.0)
        result = draw_detections(self.frame, batch)
        self.assertEqual(result.shape, self.frame.shape)
        self.assertFalse(np.array_equal(result, self.frame))


class PreprocessingTests(unittest.TestCase):
    def test_crop_clips_at_frame_edges(self) -> None:
        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        crop = crop_face(frame, (-5, -4, 20, 18), padding=0.1)
        self.assertEqual(crop.shape[:2], (16, 17))

    def test_quality_reports_blur_and_exposure(self) -> None:
        black = np.zeros((50, 50, 3), dtype=np.uint8)
        quality = assess_face_quality(black)
        self.assertTrue(quality.is_extreme_exposure)
        self.assertEqual(quality.blur_score, 0.0)

    def test_preprocess_can_resize_crop(self) -> None:
        rng = np.random.default_rng(10)
        frame = rng.integers(0, 255, size=(100, 120, 3), dtype=np.uint8)
        result = preprocess_face(frame, (20, 20, 50, 50), padding=0, output_size=(64, 64))
        self.assertEqual(result.shape, (64, 64, 3))


if __name__ == "__main__":
    unittest.main()
