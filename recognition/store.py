"""SQLite storage for encrypted SFace templates; embeddings stay encrypted at rest."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from database.operations import connect, initialize_database
from security.paths import DATABASE_PATH as DEFAULT_DATABASE_PATH
from recognition.embeddings import normalize_embedding
from security.biometric_store import decrypt_template, encrypt_template

DUPLICATE_EMBEDDING_SIMILARITY = 0.9999


class EmbeddingStoreError(RuntimeError):
    """Raised when enrollment embedding storage or retrieval fails."""


def initialize_embedding_store(database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
    """Create the table for encrypted per-image templates."""
    initialize_database(database_path)
    with connect(database_path) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS embedding_templates (
                embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
                encrypted_embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                source_sha256 TEXT UNIQUE,
                model_version TEXT NOT NULL,
                model_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        db.execute("CREATE INDEX IF NOT EXISTS idx_embedding_templates_student ON embedding_templates(student_id)")


def _source_hash(source_face: np.ndarray | None) -> str | None:
    if source_face is None:
        return None
    image = np.ascontiguousarray(source_face)
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode("ascii"))
    digest.update(image.dtype.str.encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def save_embedding(
    student_id: str,
    embedding: np.ndarray,
    model_version: str,
    model_sha256: str,
    source_face: np.ndarray | None = None,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
    duplicate_similarity: float = DUPLICATE_EMBEDDING_SIMILARITY,
) -> bool:
    """Store one consented student's encrypted embedding; False means duplicate.

    Each unique enrollment image gets one encrypted template. At matching time,
    a normalized centroid of a student's templates is used so the student with
    more images does not get an unfair advantage from simply having more rows.
    """
    if not 0.0 <= duplicate_similarity <= 1.0:
        raise ValueError("duplicate_similarity must be between 0 and 1.")
    vector = normalize_embedding(embedding)
    source_sha256 = _source_hash(source_face)
    initialize_embedding_store(database_path)
    with connect(database_path) as db:
        student = db.execute(
            "SELECT consent_given, synthetic, withdrawn_at FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        if not student or not student["consent_given"] or student["synthetic"] or student["withdrawn_at"]:
            raise EmbeddingStoreError("An active, consented, non-synthetic student record is required.")
        if source_sha256 is not None:
            existing_source = db.execute(
                "SELECT student_id FROM embedding_templates WHERE source_sha256 = ?", (source_sha256,)
            ).fetchone()
            if existing_source:
                if existing_source["student_id"] != student_id:
                    raise EmbeddingStoreError("This exact face crop is already assigned to a different student ID.")
                return False

        existing_rows = db.execute(
            "SELECT encrypted_embedding, embedding_dim FROM embedding_templates "
            "WHERE student_id = ? AND model_version = ? AND model_sha256 = ?",
            (student_id, model_version, model_sha256),
        ).fetchall()
        for row in existing_rows:
            if row["embedding_dim"] == vector.size:
                prior = normalize_embedding(decrypt_template(row["encrypted_embedding"], row["embedding_dim"]))
                if float(np.dot(vector, prior)) >= duplicate_similarity:
                    return False

        encrypted = encrypt_template(vector)
        db.execute(
            """INSERT INTO embedding_templates
               (student_id, encrypted_embedding, embedding_dim, source_sha256, model_version, model_sha256)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (student_id, encrypted, int(vector.size), source_sha256, model_version, model_sha256),
        )
    return True


def load_embeddings(
    database_path: str | Path = DEFAULT_DATABASE_PATH,
    model_version: str | None = None,
    model_sha256: str | None = None,
) -> dict[str, list[np.ndarray]]:
    """Load/decrypt active templates; optionally select one exact model revision."""
    initialize_embedding_store(database_path)
    with connect(database_path) as db:
        rows = db.execute(
            """SELECT e.student_id, e.encrypted_embedding, e.embedding_dim
               FROM embedding_templates e JOIN students s ON s.student_id = e.student_id
               WHERE s.consent_given = 1 AND s.synthetic = 0 AND s.withdrawn_at IS NULL
                 AND (? IS NULL OR e.model_version = ?) AND (? IS NULL OR e.model_sha256 = ?)
               ORDER BY e.student_id, e.embedding_id""",
            (model_version, model_version, model_sha256, model_sha256),
        ).fetchall()
    result: dict[str, list[np.ndarray]] = {}
    for row in rows:
        vector = normalize_embedding(decrypt_template(row["encrypted_embedding"], row["embedding_dim"]))
        result.setdefault(row["student_id"], []).append(vector)
    return result


def count_embeddings(database_path: str | Path = DEFAULT_DATABASE_PATH) -> dict[str, int]:
    """Return template counts per active student without decrypting vectors."""
    initialize_embedding_store(database_path)
    with connect(database_path) as db:
        rows = db.execute(
            """SELECT e.student_id, COUNT(*) AS template_count
               FROM embedding_templates e JOIN students s ON s.student_id = e.student_id
               WHERE s.consent_given = 1 AND s.synthetic = 0 AND s.withdrawn_at IS NULL
               GROUP BY e.student_id ORDER BY e.student_id"""
        ).fetchall()
    return {row["student_id"]: row["template_count"] for row in rows}


def delete_student_embeddings(student_id: str, database_path: str | Path = DEFAULT_DATABASE_PATH) -> int:
    """Delete a student's encrypted templates; return the number of rows removed."""
    initialize_embedding_store(database_path)
    with connect(database_path) as db:
        cursor = db.execute("DELETE FROM embedding_templates WHERE student_id = ?", (student_id,))
        return cursor.rowcount
