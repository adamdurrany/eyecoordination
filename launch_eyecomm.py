"""Start the EyeComm patient app and caregiver dashboard together.

Run this file with:
    python launch_eyecomm.py

The patient app owns the webcam. The caregiver dashboard uses the shared
SQLite database and does not open the webcam.
"""
from pathlib import Path
import os
import subprocess
import sys
import time

PROJECT_DIR = Path(__file__).resolve().parent
CAREGIVER_SCRIPT = PROJECT_DIR / "caregiver_dashboard.py"
PATIENT_SCRIPT = PROJECT_DIR / "patient_app.py"


def main():
    missing = [
        path.name for path in (CAREGIVER_SCRIPT, PATIENT_SCRIPT)
        if not path.is_file()
    ]
    if missing:
        print("Missing required file(s): " + ", ".join(missing))
        print("Place launch_eyecomm.py beside caregiver_dashboard.py and patient_app.py.")
        input("Press Enter to close...")
        return

    # On Windows, give each Python application its own console so errors
    # from one process do not block or hide the other process.
    creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if os.name == "nt" else 0

    caregiver_process = subprocess.Popen(
        [sys.executable, str(CAREGIVER_SCRIPT)],
        cwd=str(PROJECT_DIR),
        creationflags=creationflags,
    )

    # Allow the caregiver dashboard to initialise the shared SQLite store.
    time.sleep(1.0)

    patient_process = subprocess.Popen(
        [sys.executable, str(PATIENT_SCRIPT)],
        cwd=str(PROJECT_DIR),
        creationflags=creationflags,
    )

    print("EyeComm caregiver dashboard and patient application have been launched.")
    print("Close each application normally when you finish.")
    print(f"Caregiver process ID: {caregiver_process.pid}")
    print(f"Patient process ID: {patient_process.pid}")


if __name__ == "__main__":
    main()
