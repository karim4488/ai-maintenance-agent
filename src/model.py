"""Train and use the failure-risk model."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data import FEATURES, TARGET, load_data

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "failure_model.joblib"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineering features a maintenance engineer would reason about."""
    df = df.copy()
    df["Temp difference [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["Power [W]"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * 3.14159 / 60
    df["Wear x Torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    return df


ALL_FEATURES = FEATURES + ["Temp difference [K]", "Power [W]", "Wear x Torque"]


def train() -> dict:
    df, source = load_data()
    df = add_features(df)
    X, y = df[ALL_FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pre = ColumnTransformer([("type", OneHotEncoder(handle_unknown="ignore"), ["Type"])],
                            remainder="passthrough")
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 min_samples_leaf=2, random_state=42, n_jobs=-1)
    pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(X_tr, y_tr)

    proba = pipe.predict_proba(X_te)[:, 1]
    report = classification_report(y_te, proba >= 0.5, output_dict=True, zero_division=0)
    metrics = {
        "source": source, "rows": len(df), "failure_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 3),
        "precision_failure": round(report["1"]["precision"], 3),
        "recall_failure": round(report["1"]["recall"], 3),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "metrics": metrics}, MODEL_PATH)
    return metrics


def load_model():
    if not MODEL_PATH.exists():
        train()
    return joblib.load(MODEL_PATH)


if __name__ == "__main__":
    m = train()
    print("Model trained:")
    for k, v in m.items():
        print(f"  {k}: {v}")
