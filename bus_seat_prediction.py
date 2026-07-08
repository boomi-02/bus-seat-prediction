import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MODEL_VERSION = "1.1.0"
DATA_DIR = Path("data")
MODEL_DIR = Path("models")
METADATA_PATH = MODEL_DIR / "model_metadata.json"

FEATURE_COLS = [
    "day_of_week",
    "route",
    "bus_type",
    "departure_hour",
    "departure_minute",
    "ticket_price",
    "holiday",
    "total_seats",
    "month",
    "day",
    "is_weekend",
]

CATEGORICAL_COLS = ["day_of_week", "route", "bus_type"]
NUMERIC_COLS = [
    "departure_hour",
    "departure_minute",
    "ticket_price",
    "holiday",
    "total_seats",
    "month",
    "day",
    "is_weekend",
]


def generate_sample_data(output_path: Path, n_rows: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    routes = [
        "Chennai-Madurai",
        "Chennai-Coimbatore",
        "Bengaluru-Chennai",
        "Madurai-Trichy",
        "Salem-Chennai",
    ]
    bus_types = ["AC", "Non-AC", "Sleeper"]

    date_range = pd.date_range(start="2024-01-01", end="2025-12-31", freq="D")

    records = []
    for _ in range(n_rows):
        travel_date = rng.choice(date_range)
        route = rng.choice(routes)
        bus_type = rng.choice(bus_types, p=[0.35, 0.4, 0.25])

        departure_hour = int(rng.choice([5, 6, 7, 8, 9, 12, 15, 18, 20, 21, 22, 23]))
        departure_minute = int(rng.choice([0, 15, 30, 45]))
        departure_time = f"{departure_hour:02d}:{departure_minute:02d}"

        total_seats = int(rng.choice([36, 40, 45, 49]))

        base_price = {
            "Chennai-Madurai": 850,
            "Chennai-Coimbatore": 900,
            "Bengaluru-Chennai": 950,
            "Madurai-Trichy": 500,
            "Salem-Chennai": 650,
        }[route]

        type_multiplier = {"AC": 1.25, "Non-AC": 1.0, "Sleeper": 1.4}[bus_type]
        ticket_price = int(np.clip(base_price * type_multiplier + rng.normal(0, 70), 350, 1800))

        day_of_week = pd.Timestamp(travel_date).day_name()
        weekend = int(day_of_week in ["Saturday", "Sunday"])
        holiday = int((pd.Timestamp(travel_date).month in [1, 4, 10, 12]) and rng.random() < 0.22)

        route_popularity = {
            "Chennai-Madurai": 0.86,
            "Chennai-Coimbatore": 0.8,
            "Bengaluru-Chennai": 0.84,
            "Madurai-Trichy": 0.65,
            "Salem-Chennai": 0.7,
        }[route]

        time_factor = 1.15 if departure_hour in [20, 21, 22, 23] else 1.0
        weekend_factor = 1.18 if weekend else 1.0
        holiday_factor = 1.22 if holiday else 1.0
        type_factor = 1.05 if bus_type in ["AC", "Sleeper"] else 0.98
        price_factor = max(0.78, 1.12 - (ticket_price / 2200))

        demand_ratio = route_popularity * time_factor * weekend_factor * holiday_factor * type_factor * price_factor
        demand_ratio += rng.normal(0, 0.08)
        demand_ratio = float(np.clip(demand_ratio, 0.25, 1.05))

        booked_seats = int(np.clip(round(total_seats * demand_ratio), 0, total_seats))

        records.append(
            {
                "date": pd.Timestamp(travel_date).date().isoformat(),
                "day_of_week": day_of_week,
                "departure_time": departure_time,
                "route": route,
                "bus_type": bus_type,
                "total_seats": total_seats,
                "ticket_price": ticket_price,
                "holiday": holiday,
                "booked_seats": booked_seats,
            }
        )

    df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)

    df["departure_hour"] = df["departure_time"].str.split(":").str[0].astype(int)
    df["departure_minute"] = df["departure_time"].str.split(":").str[1].astype(int)

    return df


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", "passthrough", NUMERIC_COLS),
        ]
    )


def _choose_threshold(y_true: pd.Series, y_scores: np.ndarray) -> tuple[float, float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    if len(thresholds) == 0:
        return 0.5, 0.0, 0.0

    f1_vals = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-8)
    best_idx = int(np.argmax(f1_vals))
    best_threshold = float(thresholds[best_idx])

    y_pred = (y_scores >= best_threshold).astype(int)
    best_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    best_recall = float(recall_score(y_true, y_pred, zero_division=0))
    return best_threshold, best_f1, best_recall


def _get_metrics_report(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_full": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall_full": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
    }


def train_models(data_path: Path):
    df = pd.read_csv(data_path)
    df = _prepare_features(df)

    X = df[FEATURE_COLS]
    y_reg = df["booked_seats"]
    y_cls = (df["booked_seats"] >= df["total_seats"]).astype(int)

    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
        X,
        y_reg,
        y_cls,
        test_size=0.2,
        random_state=42,
        stratify=y_cls,
    )

    preprocessor_reg = _build_preprocessor()
    preprocessor_cls = _build_preprocessor()

    reg_model = Pipeline(
        steps=[
            ("preprocess", preprocessor_reg),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=400,
                    random_state=42,
                    min_samples_leaf=2,
                ),
            ),
        ]
    )

    cls_model = Pipeline(
        steps=[
            ("preprocess", preprocessor_cls),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    random_state=42,
                    class_weight="balanced_subsample",
                    min_samples_leaf=2,
                ),
            ),
        ]
    )

    reg_model.fit(X_train, y_reg_train)
    cls_model.fit(X_train, y_cls_train)

    reg_preds = reg_model.predict(X_test)
    mae = mean_absolute_error(y_reg_test, reg_preds)
    r2 = r2_score(y_reg_test, reg_preds)

    cls_proba = cls_model.predict_proba(X_test)[:, 1]
    default_pred = (cls_proba >= 0.5).astype(int)
    default_metrics = _get_metrics_report(y_cls_test, default_pred)

    threshold, tuned_f1, tuned_recall = _choose_threshold(y_cls_test, cls_proba)
    tuned_pred = (cls_proba >= threshold).astype(int)
    tuned_metrics = _get_metrics_report(y_cls_test, tuned_pred)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg_model, MODEL_DIR / "seat_bookings_regressor.joblib")
    joblib.dump(cls_model, MODEL_DIR / "full_bus_classifier.joblib")

    metadata = {
        "model_version": MODEL_VERSION,
        "recommended_full_threshold": threshold,
        "features": FEATURE_COLS,
        "dataset_rows": int(len(df)),
        "regression": {"mae": float(mae), "r2": float(r2)},
        "classification_default_threshold": default_metrics,
        "classification_tuned_threshold": tuned_metrics,
        "tuned_threshold_summary": {
            "threshold": threshold,
            "f1_full": tuned_f1,
            "recall_full": tuned_recall,
        },
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=== Regression (Booked Seats) ===")
    print(f"MAE: {mae:.2f}")
    print(f"R2:  {r2:.3f}")

    print("\n=== Classification (Full / Not Full) ===")
    print("Default threshold: 0.50")
    print(f"Accuracy: {default_metrics['accuracy']:.3f}")
    print(f"F1 (Full): {default_metrics['f1_full']:.3f}")
    print(f"Recall (Full): {default_metrics['recall_full']:.3f}")

    print("\nTuned threshold:")
    print(f"Threshold: {threshold:.3f}")
    print(f"Accuracy: {tuned_metrics['accuracy']:.3f}")
    print(f"F1 (Full): {tuned_metrics['f1_full']:.3f}")
    print(f"Recall (Full): {tuned_metrics['recall_full']:.3f}")

    print("\nClassification Report (Tuned):")
    print(tuned_metrics["classification_report"])
    print(f"Saved metadata: {METADATA_PATH}")


def _load_threshold() -> float:
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return float(metadata.get("recommended_full_threshold", 0.5))
    return 0.5


def predict_one(
    date: str,
    day_of_week: str,
    departure_time: str,
    route: str,
    bus_type: str,
    total_seats: int,
    ticket_price: int,
    holiday: int,
):
    reg_model = joblib.load(MODEL_DIR / "seat_bookings_regressor.joblib")
    cls_model = joblib.load(MODEL_DIR / "full_bus_classifier.joblib")
    threshold = _load_threshold()

    row = pd.DataFrame(
        [
            {
                "date": date,
                "day_of_week": day_of_week,
                "departure_time": departure_time,
                "route": route,
                "bus_type": bus_type,
                "total_seats": total_seats,
                "ticket_price": ticket_price,
                "holiday": holiday,
            }
        ]
    )

    row = _prepare_features(row)
    X_row = row[FEATURE_COLS]

    booked_pred = float(reg_model.predict(X_row)[0])
    full_probability = float(cls_model.predict_proba(X_row)[0, 1])
    is_full_pred = int(full_probability >= threshold)

    booked_pred = max(0, min(total_seats, round(booked_pred)))
    availability_label = "Full" if is_full_pred == 1 else "Available"

    print("=== Prediction ===")
    print(f"Predicted booked seats: {booked_pred}/{total_seats}")
    print(f"Full probability: {full_probability:.3f}")
    print(f"Threshold used: {threshold:.3f}")
    print(f"Predicted status: {availability_label}")


def parse_args():
    parser = argparse.ArgumentParser(description="Bus seat demand prediction")
    parser.add_argument("--data", type=str, default="data/bus_bookings.csv")
    parser.add_argument("--generate-sample-data", action="store_true")
    parser.add_argument("--rows", type=int, default=1500)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--predict", action="store_true")

    parser.add_argument("--date", type=str, default="2026-02-20")
    parser.add_argument("--day", type=str, default="Friday")
    parser.add_argument("--time", type=str, default="08:00")
    parser.add_argument("--route", type=str, default="Chennai-Madurai")
    parser.add_argument("--bus-type", type=str, default="AC")
    parser.add_argument("--total-seats", type=int, default=49)
    parser.add_argument("--price", type=int, default=900)
    parser.add_argument("--holiday", type=int, default=1)

    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data)

    if args.generate_sample_data:
        df = generate_sample_data(data_path, n_rows=args.rows)
        print(f"Generated sample dataset at: {data_path} ({len(df)} rows)")

    if args.train:
        if not data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {data_path}. Use --generate-sample-data first or provide --data."
            )
        train_models(data_path)

    if args.predict:
        predict_one(
            date=args.date,
            day_of_week=args.day,
            departure_time=args.time,
            route=args.route,
            bus_type=args.bus_type,
            total_seats=args.total_seats,
            ticket_price=args.price,
            holiday=args.holiday,
        )


if __name__ == "__main__":
    main()
