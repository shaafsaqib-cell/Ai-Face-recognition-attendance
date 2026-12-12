"""Streamlit demo for webcam snapshots, uploaded images, and uploaded videos.

Run from the project root: ``streamlit run detection/demo_app.py``.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st

from detection.face_detector import DEFAULT_MODEL_PATH, FaceDetector, FaceDetectorError, draw_detections


def load_detector(model_path: str) -> FaceDetector:
    """Create one detector per Streamlit session (the detector has mutable frame state)."""
    return FaceDetector(model_path=model_path)


def decode_image(image_bytes: bytes) -> np.ndarray | None:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def main() -> None:
    st.set_page_config(page_title="YuNet Face Detection Demo", layout="wide")
    st.title("YuNet Face Detection Demo")
    st.caption("Face detection only. This demo does not recognize or identify people.")
    model_path = st.text_input("YuNet ONNX model path", str(DEFAULT_MODEL_PATH))
    try:
        if st.session_state.get("yunet_model_path") != model_path:
            st.session_state["yunet_detector"] = load_detector(model_path)
            st.session_state["yunet_model_path"] = model_path
        detector = st.session_state["yunet_detector"]
    except FaceDetectorError as exc:
        st.error(str(exc))
        st.info("Download the 2023mar ONNX file into models/; see the YuNet section in README.md.")
        return

    webcam_tab, image_tab, video_tab = st.tabs(["Webcam snapshot", "Upload image", "Upload video"])
    with webcam_tab:
        capture = st.camera_input("Take a webcam snapshot")
        if capture:
            frame = decode_image(capture.getvalue())
            if frame is None:
                st.error("Could not decode the camera image.")
            else:
                try:
                    result = detector.detect(frame)
                    st.image(cv2.cvtColor(draw_detections(frame, result), cv2.COLOR_BGR2RGB),
                             caption=f"{len(result.faces)} face(s), {result.elapsed_ms:.2f} ms")
                    for index, face in enumerate(result.faces, start=1):
                        st.caption(f"Face {index}: confidence {face.confidence:.3f}, box {face.bbox}")
                except FaceDetectorError as exc:
                    st.error(str(exc))

    with image_tab:
        image_file = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"], key="yunet_image")
        if image_file:
            frame = decode_image(image_file.getvalue())
            if frame is None:
                st.error("Could not decode the uploaded image.")
            else:
                try:
                    result = detector.detect(frame)
                    st.image(cv2.cvtColor(draw_detections(frame, result), cv2.COLOR_BGR2RGB),
                             caption=f"{len(result.faces)} face(s), {result.elapsed_ms:.2f} ms")
                    for index, face in enumerate(result.faces, start=1):
                        st.image(cv2.cvtColor(face.crop, cv2.COLOR_BGR2RGB), caption=f"Face {index}, confidence {face.confidence:.3f}", width=220)
                except FaceDetectorError as exc:
                    st.error(str(exc))

    with video_tab:
        video_file = st.file_uploader("Choose an MP4, MOV, AVI, or WebM video", type=["mp4", "mov", "avi", "webm"], key="yunet_video")
        if video_file:
            frame_step = st.number_input("Detect every Nth frame", min_value=1, max_value=30, value=3)
            max_frames = st.number_input("Maximum frames to inspect", min_value=1, max_value=3000, value=300)
            if st.button("Process video"):
                suffix = Path(video_file.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
                    temp.write(video_file.getvalue())
                    temp_path = Path(temp.name)
                capture = cv2.VideoCapture(str(temp_path))
                frames_read = 0
                inference_ms = 0.0
                face_detections = 0
                previews: list[np.ndarray] = []
                progress = st.progress(0.0)
                try:
                    if not capture.isOpened():
                        st.error("Could not open the uploaded video with OpenCV.")
                    else:
                        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                        while frames_read < int(max_frames):
                            ok, frame = capture.read()
                            if not ok or frame is None:
                                break
                            if frames_read % int(frame_step) == 0:
                                result = detector.detect(frame)
                                inference_ms += result.elapsed_ms
                                face_detections += len(result.faces)
                                if len(previews) < 12:
                                    previews.append(cv2.cvtColor(draw_detections(frame, result), cv2.COLOR_BGR2RGB))
                            frames_read += 1
                            progress.progress(min(1.0, frames_read / total) if total > 0 else 0.0)
                        progress.empty()
                        st.success(f"Read {frames_read} frame(s); {face_detections} face detections; {inference_ms:.2f} ms total detector time.")
                        for index, preview in enumerate(previews, start=1):
                            st.image(preview, caption=f"Sampled frame {index}")
                except FaceDetectorError as exc:
                    st.error(f"Video detection failed: {exc}")
                finally:
                    capture.release()
                    temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
