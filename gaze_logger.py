"""EyeComm research data logger and optional Random Forest inference wrapper.

The current Step 3 gaze pipeline supplies one horizontal iris ratio plus
left/right EAR values. This module therefore uses seven real features and does
not invent a vertical gaze feature.

Dataset schema v2 is written to new filenames so older CSV files are preserved.
"""
from __future__ import annotations

import csv
import math
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
LOG_DIR = PROJECT_DIR / "logs"
MODEL_PATH = PROJECT_DIR / "models" / "als_gaze_rf.joblib"
SCHEMA_VERSION = 2
VALID_DIRECTIONS = {"LEFT", "CENTER", "RIGHT"}


class EyeCommMLLogger:
    """Collect labelled gaze samples and optionally record model predictions."""

    FEATURE_COLS = [
        "ratio_x",
        "ear_left",
        "ear_right",
        "ear_mean",
        "ear_diff",
        "rel_ear_left",
        "rel_ear_right",
    ]

    CSV_HEADERS = [
        "schema_version",
        "timestamp",
        "participant_id",
        "cohort",
        "glasses",
        "lighting",
        *FEATURE_COLS,
        "target_direction",
        "rule_direction",
        "ml_direction",
        "rule_correct",
        "ml_correct",
        "frame_processing_ms",
        "ml_inference_ms",
        "latency_ms",
    ]

    def __init__(
        self,
        participant_id: str,
        cohort: str = "ALS_PATIENT",
        glasses: str = "unknown",
        lighting: str = "unknown",
        log_dir: str | Path = LOG_DIR,
        model_path: str | Path = MODEL_PATH,
    ):
        participant_id = str(participant_id).strip()
        if not participant_id:
            raise ValueError("participant_id must be a non-empty pseudonymous ID")

        cohort = str(cohort).strip().upper()
        if cohort not in {"ALS_PATIENT", "HEALTHY_STUDENT"}:
            raise ValueError("cohort must be ALS_PATIENT or HEALTHY_STUDENT")

        self.participant_id = participant_id
        self.cohort = cohort
        self.glasses = str(glasses).strip() or "unknown"
        self.lighting = str(lighting).strip() or "unknown"
        self.log_dir = Path(log_dir)
        self.model_path = Path(model_path)
        if not self.log_dir.is_absolute():
            self.log_dir = PROJECT_DIR / self.log_dir
        if not self.model_path.is_absolute():
            self.model_path = PROJECT_DIR / self.model_path

        self.log_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            "als_core_dataset_v2.csv"
            if cohort == "ALS_PATIENT"
            else "students_generality_eval_v2.csv"
        )
        self.filepath = self.log_dir / filename
        self._ensure_compatible_csv()

        self.file = self.filepath.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.CSV_HEADERS)
        if self.filepath.stat().st_size == 0:
            self.writer.writeheader()
            self.file.flush()

        self.model = None
        self.model_warning = ""
        self._load_compatible_model()

    def _ensure_compatible_csv(self) -> None:
        """Refuse to append rows if an existing v2 file has an unexpected schema."""
        if not self.filepath.exists() or self.filepath.stat().st_size == 0:
            return
        with self.filepath.open("r", newline="", encoding="utf-8-sig") as existing:
            header = next(csv.reader(existing), [])
        if header != self.CSV_HEADERS:
            raise RuntimeError(
                f"CSV schema mismatch in {self.filepath}. Do not overwrite it. "
                "Back it up and use a fresh v2 dataset file."
            )

    def _load_compatible_model(self) -> None:
        if not self.model_path.is_file():
            return
        try:
            bundle = joblib.load(self.model_path)
            model_features = bundle.get("feature_cols") if isinstance(bundle, dict) else None
            if model_features != self.FEATURE_COLS:
                self.model_warning = (
                    "Saved model feature schema does not match this logger; "
                    "ML predictions are disabled until the model is retrained."
                )
                return
            self.model = bundle["model"]
        except Exception as exc:  # A stale/corrupt optional model must not stop data logging.
            self.model_warning = f"Could not load optional ML model: {exc}"

    @staticmethod
    def extract_features(sample: dict, profile: dict | None = None) -> list[float]:
        """Extract seven features available from EyeComm's current Step 3 sample."""
        ratio = sample.get("ratio")
        if ratio is None:
            raise ValueError("sample has no valid horizontal iris ratio")
        if isinstance(ratio, (tuple, list)):
            ratio = ratio[0]
        ratio_x = float(ratio)
        ear_l = float(sample["ear_left"])
        ear_r = float(sample["ear_right"])

        if not all(math.isfinite(value) for value in (ratio_x, ear_l, ear_r)):
            raise ValueError("sample contains a non-finite eye measurement")

        ear_mean = (ear_l + ear_r) / 2.0
        ear_diff = ear_l - ear_r

        open_l = float(profile["open_ear_left"]) if profile and profile.get("open_ear_left") else ear_l
        open_r = float(profile["open_ear_right"]) if profile and profile.get("open_ear_right") else ear_r
        rel_ear_l = ear_l / max(open_l, 1e-6)
        rel_ear_r = ear_r / max(open_r, 1e-6)

        return [
            round(ratio_x, 6),
            round(ear_l, 6),
            round(ear_r, 6),
            round(ear_mean, 6),
            round(ear_diff, 6),
            round(rel_ear_l, 6),
            round(rel_ear_r, 6),
        ]

    def predict(self, sample: dict, profile: dict | None = None) -> str | None:
        """Return LEFT/CENTER/RIGHT if a compatible trained model is available."""
        if self.model is None or sample is None or sample.get("ratio") is None:
            return None
        features = self.extract_features(sample, profile)
        frame = pd.DataFrame([features], columns=self.FEATURE_COLS)
        prediction = str(self.model.predict(frame)[0]).upper()
        return prediction if prediction in VALID_DIRECTIONS else None

    def log_frame(
        self,
        sample: dict,
        target_direction: str,
        rule_direction: str,
        frame_start: float,
        profile: dict | None = None,
    ) -> bool:
        """Append one labelled frame; target_direction must come from the trial prompt."""
        if sample is None or sample.get("ratio") is None:
            return False

        target = str(target_direction).strip().upper()
        rule = str(rule_direction).strip().upper()
        if target not in VALID_DIRECTIONS:
            raise ValueError(f"Invalid ground-truth target direction: {target_direction!r}")
        if rule not in VALID_DIRECTIONS:
            return False

        features = self.extract_features(sample, profile)
        inference_start = time.perf_counter()
        ml_direction = self.predict(sample, profile)
        ml_inference_ms = (
            round((time.perf_counter() - inference_start) * 1000, 3)
            if self.model is not None else ""
        )
        frame_processing_ms = round((time.perf_counter() - frame_start) * 1000, 3)

        row = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "participant_id": self.participant_id,
            "cohort": self.cohort,
            "glasses": self.glasses,
            "lighting": self.lighting,
            **dict(zip(self.FEATURE_COLS, features)),
            "target_direction": target,
            "rule_direction": rule,
            "ml_direction": ml_direction or "",
            "rule_correct": int(rule == target),
            # Leave this blank when no trained model exists; do not count UNTRAINED as wrong.
            "ml_correct": int(ml_direction == target) if ml_direction else "",
            "frame_processing_ms": frame_processing_ms,
            "ml_inference_ms": ml_inference_ms,
        }
        self.writer.writerow(row)
        self.file.flush()
        return True

    def close(self) -> None:
        if getattr(self, "file", None) and not self.file.closed:
            self.file.flush()
            self.file.close()
        participant_id="ALS-P01",
        cohort="ALS_PATIENT",
        glasses="none",
        lighting="bright",
        log_dir="logs",
        model_path="models/als_gaze_rf.joblib",
    ):
        """
        cohort:
          - 'ALS_PATIENT'     -> logs to logs/als_core_dataset.csv (5 patients)
          - 'HEALTHY_STUDENT' -> logs to logs/students_generality_eval.csv (20 UIA students)
        """
        os.makedirs(log_dir, exist_ok=True)
        self.participant_id = participant_id
        self.cohort = cohort.upper()
        self.glasses = glasses
        self.lighting = lighting

        filename = (
            "als_core_dataset.csv"
            if self.cohort == "ALS_PATIENT"
            else "students_generality_eval.csv"
        )
        self.filepath = os.path.join(log_dir, filename)
        file_exists = os.path.isfile(self.filepath)

        self.file = open(self.filepath, mode="a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if not file_exists:
            self.writer.writerow(self.CSV_HEADERS)
            self.file.flush()

        # Load trained Random Forest model if available
        self.model = None
        if os.path.isfile(model_path):
            bundle = joblib.load(model_path)
            self.model = bundle["model"]

    @staticmethod
    def extract_features(sample, profile=None):
        """Converts EyeComm's sample dict into a fixed numeric feature vector."""
        ratio = sample.get("ratio")
        if isinstance(ratio, (tuple, list, np.ndarray)):
            ratio_x = float(ratio[0])
            ratio_y = float(ratio[1]) if len(ratio) > 1 else 0.0
        else:
            ratio_x = float(ratio)
            ratio_y = 0.0

        ear_l = float(sample["ear_left"])
        ear_r = float(sample["ear_right"])
        ear_mean = (ear_l + ear_r) / 2.0
        ear_diff = ear_l - ear_r

        # Normalize against calibrated open-eye baseline when profile is loaded
        open_l = float(profile["open_ear_left"]) if profile and "open_ear_left" in profile else ear_l
        open_r = float(profile["open_ear_right"]) if profile and "open_ear_right" in profile else ear_r
        rel_ear_l = ear_l / (open_l + 1e-6)
        rel_ear_r = ear_r / (open_r + 1e-6)

        return [
            round(ratio_x, 5),
            round(ratio_y, 5),
            round(ear_l, 5),
            round(ear_r, 5),
            round(ear_mean, 5),
            round(ear_diff, 5),
            round(rel_ear_l, 5),
            round(rel_ear_r, 5),
        ]

    def predict(self, sample, profile=None):
        """Returns Random Forest prediction ('LEFT', 'CENTER', 'RIGHT') or None if untrained."""
        if self.model is None or sample is None or sample.get("ratio") is None:
            return None
        feats = self.extract_features(sample, profile)
        df = pd.DataFrame([feats], columns=self.FEATURE_COLS)
        return str(self.model.predict(df)[0])

    def log_frame(
        self,
        sample,
        target_direction,
        rule_direction,
        frame_start,
        profile=None,
    ):
        """Logs one labeled frame to CSV for ML training or generality evaluation."""
        if sample is None or sample.get("ratio") is None:
            return

        feats = self.extract_features(sample, profile)
        ml_dir = self.predict(sample, profile) or "UNTRAINED"
        target = target_direction.upper()
        rule = str(rule_direction).upper()

        rule_ok = 1 if rule == target else 0
        ml_ok = 1 if ml_dir == target else 0
        latency_ms = round((time.perf_counter() - frame_start) * 1000, 2)

        row = [
            datetime.now().isoformat(timespec="milliseconds"),
            self.participant_id,
            self.cohort,
            self.glasses,
            self.lighting,
            *feats,
            target,
            rule,
            ml_dir,
            rule_ok,
            ml_ok,
            latency_ms,
        ]
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        if self.file and not self.file.closed:
            self.file.close()
