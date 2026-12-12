"""Move legacy project-folder attendance data into protected local app storage."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sqlite3

from security.paths import DATA_ROOT, DATABASE_PATH, PROJECT_ROOT, prepare_private_storage


PRIVATE_ENTRIES = (
    "enrollment", "test", "unknown", "validation", "spoof",
    "liveness/train", "liveness/validation", "liveness/test", "liveness/manifest.csv",
    "metadata_export.csv", "attendance_export.csv",
)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def migrate(delete_source: bool = False) -> tuple[Path, Path]:
    source_db = PROJECT_ROOT / "database" / "attendance.sqlite3"
    source_data = PROJECT_ROOT / "data"
    if DATABASE_PATH == source_db or DATA_ROOT == source_data:
        raise RuntimeError("Private storage paths still point to the project folder; check FACE_ATTENDANCE_STORAGE_DIR.")
    if not source_db.is_file() and not source_data.exists():
        raise FileNotFoundError("No legacy project-folder database or data directory was found.")
    if DATABASE_PATH.exists() or (source_data.is_dir() and DATA_ROOT.exists()):
        raise FileExistsError("Private destination already contains data. Back it up and merge manually; migration will not overwrite it.")
    prepare_private_storage()

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.parent.mkdir(parents=True, exist_ok=True)
    db_temp = DATABASE_PATH.with_suffix(DATABASE_PATH.suffix + ".migration-tmp")
    data_temp = DATA_ROOT.with_name(DATA_ROOT.name + ".migration-tmp")
    try:
        if source_db.is_file():
            source = sqlite3.connect(source_db)
            destination = sqlite3.connect(db_temp)
            try:
                source.backup(destination)
                for table in ("image_samples", "dataset_samples"):
                    exists = destination.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
                    ).fetchone()
                    if exists:
                        destination.execute(
                            f"UPDATE {table} SET relative_path=substr(relative_path, 6) "
                            "WHERE relative_path LIKE 'data/%'"
                        )
                destination.commit()
            finally:
                destination.close()
                source.close()
            check = sqlite3.connect(db_temp)
            try:
                result = check.execute("PRAGMA integrity_check").fetchone()[0]
                if result != "ok":
                    raise RuntimeError(f"Migrated SQLite integrity check failed: {result}")
            finally:
                check.close()
        if source_data.is_dir():
            shutil.copytree(source_data, data_temp)
            if _tree_hashes(source_data) != _tree_hashes(data_temp):
                raise RuntimeError("Data copy verification failed; source has been left in place.")
        if db_temp.exists():
            db_temp.replace(DATABASE_PATH)
        if data_temp.exists():
            if DATA_ROOT.exists():
                DATA_ROOT.rmdir()  # prepare_private_storage created this empty private placeholder.
            data_temp.replace(DATA_ROOT)
        if delete_source:
            # Re-verify the new copies before deleting the synced source tree.
            if source_data.is_dir() and _tree_hashes(source_data) != _tree_hashes(DATA_ROOT):
                raise RuntimeError("Destination verification changed; legacy source was not deleted.")
            if source_db.is_file():
                source_db.unlink()
            for suffix in ("-wal", "-shm", "-journal"):
                Path(str(source_db) + suffix).unlink(missing_ok=True)
            if source_data.is_dir():
                for relative in PRIVATE_ENTRIES:
                    target = source_data / relative
                    if target.is_dir():
                        for child in target.rglob("*"):
                            if child.is_file() and child.name != ".gitkeep":
                                child.unlink(missing_ok=True)
                        for directory in sorted((p for p in target.rglob("*") if p.is_dir()), reverse=True):
                            if not any(directory.iterdir()):
                                directory.rmdir()
                    elif target.is_file():
                        target.unlink(missing_ok=True)
        return DATABASE_PATH, DATA_ROOT
    except Exception:
        db_temp.unlink(missing_ok=True)
        if data_temp.exists():
            shutil.rmtree(data_temp, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delete-source", action="store_true",
                        help="After verification, remove copied enrollment, evaluation and export data from the project folder.")
    args = parser.parse_args()
    db_path, data_path = migrate(delete_source=args.delete_source)
    print(f"Private database: {db_path}")
    print(f"Private data: {data_path}")
    if not args.delete_source:
        print("Legacy sources were kept. Review the private destination and backups, then rerun with --delete-source to remove copied sensitive files from the project folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
