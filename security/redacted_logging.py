"""Opt-in logging filter that removes common secret and biometric payloads."""

from __future__ import annotations

import logging
import re


_SENSITIVE = re.compile(
    r"(?i)(password|passphrase|embedding|face[_ -]?(image|crop|vector|template)|"
    r"biometric[_ -]?(data|template)|fernet[_ -]?key|authorization|access[_ -]?token)"
    r"(\s*[:=]\s*)([^\s,;]+)"
)


class RedactedLogFilter(logging.Filter):
    """Redact key/value secrets and avoid formatting array-like binary payloads."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            record.msg, record.args = "[log message omitted]", ()
            return True
        message = _SENSITIVE.sub(r"\1\2[REDACTED]", message)
        if any(token in message.casefold() for token in ("numpy.ndarray", "base64,", "face crop array")):
            message = "[biometric payload omitted from logs]"
        record.msg, record.args = message, ()
        return True


def install_redacted_logging() -> None:
    """Attach redaction to currently configured root handlers."""
    root = logging.getLogger()
    guard = RedactedLogFilter()
    for handler in root.handlers:
        if not any(isinstance(item, RedactedLogFilter) for item in handler.filters):
            handler.addFilter(guard)


__all__ = ["RedactedLogFilter", "install_redacted_logging"]
