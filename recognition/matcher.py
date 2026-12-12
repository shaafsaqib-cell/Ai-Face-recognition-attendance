"""Cosine-similarity utilities for normalized SFace embeddings."""

from __future__ import annotations

import numpy as np

from recognition.embeddings import normalize_embedding


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Return cosine similarity in [-1, 1]. Unit vectors reduce cosine to a dot product."""
    first_unit = normalize_embedding(first)
    second_unit = normalize_embedding(second)
    if first_unit.shape != second_unit.shape:
        raise ValueError("Embeddings must have the same length.")
    return float(np.clip(np.dot(first_unit, second_unit), -1.0, 1.0))


def template_centroid(templates: list[np.ndarray]) -> np.ndarray:
    """Average one student's per-image templates and renormalize the centroid."""
    if not templates:
        raise ValueError("At least one embedding template is required.")
    normalized = [normalize_embedding(item) for item in templates]
    dimensions = {item.shape for item in normalized}
    if len(dimensions) != 1:
        raise ValueError("All templates for a student must have the same embedding length.")
    return normalize_embedding(np.mean(np.vstack(normalized), axis=0))


def rank_students(query: np.ndarray, templates_by_student: dict[str, list[np.ndarray]]) -> list[tuple[str, float]]:
    """Score each identity once using its normalized multi-image centroid."""
    query_unit = normalize_embedding(query)
    scores: list[tuple[str, float]] = []
    for student_id, templates in templates_by_student.items():
        if not templates:
            continue
        centroid = template_centroid(templates)
        if centroid.shape != query_unit.shape:
            raise ValueError(f"Embedding size mismatch for student {student_id}.")
        scores.append((student_id, float(np.clip(np.dot(query_unit, centroid), -1.0, 1.0))))
    return sorted(scores, key=lambda item: item[1], reverse=True)


def compare_embeddings(first: np.ndarray, second: np.ndarray) -> float:
    """Backward-compatible short name for cosine similarity."""
    return cosine_similarity(first, second)
