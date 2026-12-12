"""Default private storage locations, outside cloud-synced project folders."""

from __future__ import annotations

import os
from pathlib import Path
import getpass
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_APP_DATA = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
STORAGE_ROOT = Path(os.environ.get("FACE_ATTENDANCE_STORAGE_DIR", _LOCAL_APP_DATA / "CampusAttendance")).expanduser().resolve()
DATABASE_PATH = Path(os.environ.get("FACE_ATTENDANCE_DB", STORAGE_ROOT / "database" / "attendance.sqlite3")).expanduser().resolve()
DATA_ROOT = Path(os.environ.get("FACE_ATTENDANCE_DATA_DIR", STORAGE_ROOT / "data")).expanduser().resolve()


def is_cloud_synced(path: str | Path) -> bool:
    """Conservative path check for common synced folders; not an OS attestation."""
    value = str(Path(path).expanduser().resolve()).replace("\\", "/").casefold()
    markers = ("/onedrive/", "/dropbox/", "/google drive/", "/icloud drive/", "/box/" )
    return any(marker in f"{value.rstrip('/')}/" for marker in markers)


if not DATABASE_PATH.is_relative_to(STORAGE_ROOT) or not DATA_ROOT.is_relative_to(STORAGE_ROOT):
    raise ValueError("Database and data paths must remain inside FACE_ATTENDANCE_STORAGE_DIR.")
if is_cloud_synced(STORAGE_ROOT):
    raise ValueError("Biometric storage cannot be configured inside a recognized cloud-synced folder.")


_prepared = False


def prepare_private_storage() -> None:
    """Create private local storage and apply restrictive OS ACLs on Windows."""
    global _prepared
    if _prepared:
        return
    STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        identity = getpass.getuser()
        domain = os.environ.get("USERDOMAIN")
        if domain:
            identity = f"{domain}\\{identity}"
        command = ["icacls", str(STORAGE_ROOT), "/inheritance:r", "/grant:r",
                   f"{identity}:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F",
                   "*S-1-5-32-544:(OI)(CI)F", "/T", "/C"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise PermissionError("Could not restrict local biometric storage ACLs with icacls.")
    else:
        STORAGE_ROOT.chmod(0o700)
        DATABASE_PATH.parent.chmod(0o700)
        DATA_ROOT.chmod(0o700)
    _prepared = True


__all__ = ["DATA_ROOT", "DATABASE_PATH", "PROJECT_ROOT", "STORAGE_ROOT", "is_cloud_synced", "prepare_private_storage"]
