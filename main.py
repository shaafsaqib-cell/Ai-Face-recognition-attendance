"""Launch the Streamlit enrollment and dataset manager."""

from pathlib import Path
import subprocess
import sys


def main() -> int:
    """Run the local Streamlit user interface."""
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path)], cwd=app_path.parent.parent)


if __name__ == "__main__":
    raise SystemExit(main())
