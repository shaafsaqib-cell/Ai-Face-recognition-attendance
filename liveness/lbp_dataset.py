"""Strict manifest loading and leakage checks for LBP PAD experiments."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from liveness.lbp_texture import LABELS, LBPConfig, LBPError, extract_lbp_features


REQUIRED_COLUMNS = {"relative_path", "label", "identity_id", "session_id", "split"}
SPLITS = ("train", "validation", "test")


class DatasetError(ValueError):
    """Raised when manifest fields, files, labels, or split isolation are invalid."""


def load_manifest(manifest_path: str | Path, project_root: str | Path) -> list[dict[str, str]]:
    """Load a CSV manifest and ensure every sample resolves inside the project."""
    manifest = Path(manifest_path).expanduser().resolve()
    root = Path(project_root).expanduser().resolve()
    if not manifest.is_file():
        raise DatasetError(f"Manifest CSV not found: {manifest}")
    try:
        with manifest.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or ())
            missing = REQUIRED_COLUMNS - fields
            if missing:
                raise DatasetError(f"Manifest is missing columns: {', '.join(sorted(missing))}.")
            rows = [dict(row) for row in reader]
    except OSError as exc:
        raise DatasetError(f"Could not read manifest: {exc}") from exc
    if not rows:
        raise DatasetError("Manifest has no labeled samples; results will not be fabricated.")

    seen_paths: set[str] = set()
    for index, row in enumerate(rows, start=2):
        relative = (row.get("relative_path") or "").strip()
        label = (row.get("label") or "").strip()
        identity = (row.get("identity_id") or "").strip()
        session = (row.get("session_id") or "").strip()
        split = (row.get("split") or "").strip().lower()
        if not all((relative, label, identity, session, split)):
            raise DatasetError(f"Manifest row {index} has a blank required value.")
        if label not in LABELS:
            raise DatasetError(f"Manifest row {index} has unsupported label {label!r}; expected {LABELS}.")
        if split not in SPLITS:
            raise DatasetError(f"Manifest row {index} split must be one of {SPLITS}.")
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise DatasetError(f"Manifest row {index} path escapes the project root.")
        if not path.is_file():
            raise DatasetError(f"Manifest row {index} file does not exist: {relative}")
        key = path.as_posix().casefold()
        if key in seen_paths:
            raise DatasetError(f"Manifest repeats the same sample path: {relative}")
        seen_paths.add(key)
        row["relative_path"] = relative
        row["label"] = label
        row["identity_id"] = identity
        row["session_id"] = session
        row["split"] = split
    validate_group_splits(rows)
    return rows


def validate_group_splits(rows: list[dict[str, str]]) -> None:
    """Require identity and capture-session groups to belong to one split only."""
    identity_split: dict[str, str] = {}
    session_split: dict[str, str] = {}
    for row in rows:
        identity, session, split = row["identity_id"], row["session_id"], row["split"]
        prior = identity_split.setdefault(identity, split)
        if prior != split:
            raise DatasetError(f"Identity {identity!r} occurs in both {prior!r} and {split!r}; split by identity.")
        # Session IDs are expected to be globally unique capture-session labels.
        prior_session = session_split.setdefault(session, split)
        if prior_session != split:
            raise DatasetError(f"Capture session {session!r} occurs in multiple splits; split by session.")
    for split in SPLITS:
        part = [row for row in rows if row["split"] == split]
        if not part:
            raise DatasetError(f"No samples are assigned to the {split} split.")
        labels = {row["label"] for row in part}
        missing = set(LABELS) - labels
        if missing:
            raise DatasetError(f"The {split} split lacks required categories: {', '.join(sorted(missing))}.")


def extract_manifest_features(rows: list[dict[str, str]], project_root: str | Path,
                              split: str, config: LBPConfig | None = None) -> tuple[np.ndarray, list[str], list[dict[str, str]]]:
    """Extract features from face crops or optional image-frame boxes.

    Optional CSV columns x,y,width,height crop a face from a full image frame.
    Without them, each path must already be a single-face crop. Rows with
    malformed images fail explicitly instead of being silently discarded.
    """
    root = Path(project_root).expanduser().resolve()
    selected = [row for row in rows if row["split"] == split]
    vectors: list[np.ndarray] = []
    labels: list[str] = []
    included: list[dict[str, str]] = []
    for row in selected:
        image_path = (root / row["relative_path"]).resolve()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise DatasetError(f"Could not decode image sample: {row['relative_path']}")
        bbox = None
        bbox_fields = ("x", "y", "width", "height")
        if any((row.get(field) or "").strip() for field in bbox_fields):
            if not all((row.get(field) or "").strip() for field in bbox_fields):
                raise DatasetError(f"Sample {row['relative_path']} needs all of x,y,width,height or none.")
            try:
                bbox = tuple(int(row[field]) for field in bbox_fields)
            except ValueError as exc:
                raise DatasetError(f"Sample {row['relative_path']} has invalid face-box coordinates.") from exc
        try:
            vector = extract_lbp_features(image, bbox=bbox, config=config)
        except (LBPError, cv2.error) as exc:
            raise DatasetError(f"Could not extract LBP features for {row['relative_path']}: {exc}") from exc
        vectors.append(vector)
        labels.append(row["label"])
        included.append(row)
    if not vectors:
        raise DatasetError(f"No usable samples in the {split} split.")
    return np.vstack(vectors), labels, included


__all__ = ["DatasetError", "LABELS", "REQUIRED_COLUMNS", "SPLITS", "extract_manifest_features",
           "load_manifest", "validate_group_splits"]
