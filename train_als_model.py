"""Train and evaluate EyeComm's Random Forest gaze-direction classifier.

The script trains on ALS participant data and evaluates cross-cohort
performance on a separate healthy-student dataset. It never mixes the two
cohorts during training.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneGroupOut

from gaze_logger import EyeCommMLLogger, VALID_DIRECTIONS

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
ALS_CSV_PATH = LOG_DIR / "als_core_dataset_v2.csv"
STUDENTS_CSV_PATH = LOG_DIR / "students_generality_eval_v2.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "als_gaze_rf.joblib"
REPORT_PATH = LOG_DIR / "ml_evaluation_summary_v2.txt"

FEATURE_COLS = EyeCommMLLogger.FEATURE_COLS
LABELS = ["LEFT", "CENTER", "RIGHT"]
MIN_SAMPLES_PER_CLASS = 30


def load_dataset(path: Path, dataset_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{dataset_name} not found: {path}")
    df = pd.read_csv(path)
    required = set(FEATURE_COLS + ["target_direction", "participant_id"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")

    df = df.dropna(subset=FEATURE_COLS + ["target_direction", "participant_id"]).copy()
    df["target_direction"] = df["target_direction"].astype(str).str.upper().str.strip()
    df["participant_id"] = df["participant_id"].astype(str).str.strip()
    df = df[df["target_direction"].isin(VALID_DIRECTIONS)]
    for column in FEATURE_COLS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=FEATURE_COLS)
    if df.empty:
        raise ValueError(f"{dataset_name} contains no valid labelled rows")
    return df


def make_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )


def grouped_validation(df: pd.DataFrame) -> tuple[list[str] | None, str]:
    """Run LOSO only when there are independent participants and valid folds."""
    participants = df["participant_id"].nunique()
    class_counts = df["target_direction"].value_counts().to_dict()
    if participants < 2:
        return None, (
            "LOSO validation NOT performed: only one participant is present. "
            "A frame-random split would risk participant/session leakage."
        )

    predictions = pd.Series(index=df.index, dtype="object")
    splitter = LeaveOneGroupOut()
    X = df[FEATURE_COLS]
    y = df["target_direction"]
    groups = df["participant_id"]

    for fold_number, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        train_labels = set(y.iloc[train_idx])
        if not set(LABELS).issubset(train_labels):
            held_out = sorted(set(groups.iloc[test_idx]))
            return None, (
                "LOSO validation cannot be completed reliably: training fold "
                f"{fold_number} (holding out {held_out}) does not contain all three "
                f"directions. Training-fold labels: {sorted(train_labels)}. "
                "Collect LEFT, CENTER and RIGHT samples from each participant."
            )
        fold_model = make_classifier()
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions.iloc[test_idx] = fold_model.predict(X.iloc[test_idx])

    return predictions.tolist(), f"Leave-One-Subject-Out validation across {participants} participants"


def describe_metrics(y_true, y_pred, title: str) -> list[str]:
    lines = [title]
    lines.append(f"Accuracy          : {accuracy_score(y_true, y_pred) * 100:.2f}%")
    lines.append(f"Balanced accuracy : {balanced_accuracy_score(y_true, y_pred) * 100:.2f}%")
    lines.append(f"Macro F1-score    : {f1_score(y_true, y_pred, labels=LABELS, average='macro', zero_division=0) * 100:.2f}%")
    lines.append("Classification report:")
    lines.append(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))
    lines.append("Confusion matrix (rows=actual, columns=predicted; LEFT, CENTER, RIGHT):")
    lines.append(str(confusion_matrix(y_true, y_pred, labels=LABELS)))
    return lines


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        als_df = load_dataset(ALS_CSV_PATH, "ALS core dataset")
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1

    counts = als_df["target_direction"].value_counts().reindex(LABELS, fill_value=0)
    if (counts < MIN_SAMPLES_PER_CLASS).any():
        print("[ERROR] Insufficient ALS samples per gaze direction.")
        print(counts.to_string())
        print(f"Collect at least {MIN_SAMPLES_PER_CLASS} valid frames for EACH direction.")
        return 1

    if set(als_df["target_direction"].unique()) != set(LABELS):
        print("[ERROR] ALS dataset must contain LEFT, CENTER and RIGHT labels.")
        return 1

    lines = [
        "=" * 68,
        "EYECOMM MACHINE LEARNING EVALUATION REPORT (SCHEMA V2)",
        "=" * 68,
        f"Generated : {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"ALS samples : {len(als_df)} frames",
        f"ALS participants : {als_df['participant_id'].nunique()}",
        "ALS class distribution:",
        counts.to_string(),
        "",
    ]

    y_pred_cv, cv_description = grouped_validation(als_df)
    lines.append("--- 1. ALS PARTICIPANT-LEVEL VALIDATION ---")
    lines.append(cv_description)
    if y_pred_cv is not None:
        lines.extend(describe_metrics(als_df["target_direction"], y_pred_cv, "LOSO performance"))
    lines.append("")

    # Fit final model on the complete ALS cohort after validation has been reported.
    model = make_classifier()
    model.fit(als_df[FEATURE_COLS], als_df["target_direction"])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": 2,
        "model": model,
        "feature_cols": FEATURE_COLS,
        "classes": LABELS,
        "training_participant_ids": sorted(als_df["participant_id"].unique().tolist()),
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, MODEL_PATH)

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    lines.append("--- 2. RANDOM FOREST FEATURE IMPORTANCE ---")
    for feature, score in importances.items():
        lines.append(f"{feature:<18}: {score * 100:.2f}%")
    lines.append(f"Saved model: {MODEL_PATH}")
    lines.append("")

    # External cohort evaluation: students are never used to fit the ALS model.
    if STUDENTS_CSV_PATH.is_file():
        try:
            students = load_dataset(STUDENTS_CSV_PATH, "Healthy-student evaluation dataset")
            overlap = set(students["participant_id"]) & set(als_df["participant_id"])
            if overlap:
                lines.append(
                    "WARNING: participant IDs overlap between ALS training and student "
                    f"evaluation datasets: {sorted(overlap)}"
                )
            student_pred = model.predict(students[FEATURE_COLS])
            lines.append("")
            lines.extend(describe_metrics(
                students["target_direction"], student_pred,
                f"--- 3. CROSS-COHORT EVALUATION ({students['participant_id'].nunique()} student participants) ---",
            ))

            if "rule_direction" in students.columns:
                rule_valid = students["rule_direction"].astype(str).str.upper().isin(VALID_DIRECTIONS)
                if rule_valid.any():
                    y_rule = students.loc[rule_valid, "rule_direction"].astype(str).str.upper()
                    y_true_rule = students.loc[rule_valid, "target_direction"]
                    lines.append("")
                    lines.extend(describe_metrics(y_true_rule, y_rule, "Rule-based baseline on the same valid student frames"))

            if "participant_id" in students.columns:
                students = students.assign(rf_prediction=student_pred)
                participant_scores = students.assign(
                    correct=(students["rf_prediction"] == students["target_direction"]).astype(int)
                ).groupby("participant_id")["correct"].mean() * 100
                lines.append("\nStudent participant-level RF accuracy:")
                lines.append(participant_scores.round(2).to_string())

            for condition in ("glasses", "lighting"):
                if condition in students.columns:
                    lines.append(f"\nRF accuracy by {condition}:")
                    grouped = students.assign(
                        correct=(students["rf_prediction"] == students["target_direction"]).astype(int)
                    ).groupby(condition)["correct"].mean() * 100
                    lines.append(grouped.round(2).to_string())

            if "frame_processing_ms" in students.columns:
                values = pd.to_numeric(students["frame_processing_ms"], errors="coerce").dropna()
                if not values.empty:
                    lines.append(f"\nMean frame processing time: {values.mean():.2f} ms")
            if "ml_inference_ms" in students.columns:
                values = pd.to_numeric(students["ml_inference_ms"], errors="coerce").dropna()
                if not values.empty:
                    lines.append(f"Mean recorded ML inference time: {values.mean():.3f} ms")
        except Exception as exc:
            lines.append(f"\nStudent evaluation could not be completed: {exc}")
    else:
        lines.append("--- 3. CROSS-COHORT EVALUATION ---")
        lines.append(f"Pending: collect separate student data at {STUDENTS_CSV_PATH}")

    report_text = "\n".join(lines)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"\n[SAVED] {REPORT_PATH}")
    print(f"[SAVED] {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
