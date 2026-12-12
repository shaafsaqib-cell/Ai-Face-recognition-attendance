"""Encrypt biometric embeddings with a key supplied outside the project files."""

from __future__ import annotations

import os
import binascii

from cryptography.fernet import Fernet, InvalidToken
import numpy as np

KEY_ENV_VAR = "FACE_EMBEDDING_FERNET_KEY"


class BiometricStoreError(RuntimeError):
    """Raised when the biometric encryption key or ciphertext is invalid."""


def _fernet(key: bytes | str | None = None) -> Fernet:
    """Build Fernet from an explicit key or the environment; never invent a key."""
    supplied = key if key is not None else os.environ.get(KEY_ENV_VAR)
    if not supplied:
        raise BiometricStoreError(
            f"Set {KEY_ENV_VAR} before enrolling or matching embeddings. "
            "Keep the key outside the repository and back it up securely."
        )
    if isinstance(supplied, str):
        supplied = supplied.encode("ascii")
    try:
        return Fernet(supplied)
    except (binascii.Error, TypeError, ValueError) as exc:
        raise BiometricStoreError(f"{KEY_ENV_VAR} is not a valid Fernet key.") from exc


def encrypt_template(template: np.ndarray, key: bytes | str | None = None) -> bytes:
    """Encrypt a normalized numeric embedding and return opaque ciphertext."""
    array = np.asarray(template, dtype=np.float32).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise BiometricStoreError("Cannot encrypt an empty or non-finite embedding.")
    return _fernet(key).encrypt(array.tobytes())


def decrypt_template(
    ciphertext: bytes,
    embedding_dim: int,
    key: bytes | str | None = None,
) -> np.ndarray:
    """Decrypt float32 embedding bytes and validate the expected dimension."""
    try:
        raw = _fernet(key).decrypt(ciphertext)
    except InvalidToken as exc:
        raise BiometricStoreError("Embedding could not be decrypted; the key may not match this database.") from exc
    if embedding_dim < 1 or len(raw) != embedding_dim * np.dtype(np.float32).itemsize:
        raise BiometricStoreError("Decrypted embedding has an unexpected length.")
    array = np.frombuffer(raw, dtype=np.float32).copy()
    if not np.isfinite(array).all():
        raise BiometricStoreError("Decrypted embedding contains invalid numeric values.")
    return array


def delete_template(student_id: str, database_path: str | None = None) -> int:
    """Delete every stored embedding for a student; return the rows removed."""
    from recognition.store import delete_student_embeddings

    if database_path is None:
        return delete_student_embeddings(student_id)
    return delete_student_embeddings(student_id, database_path=database_path)
