from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "concrete.csv"
OUT = ROOT / "outputs"
TARGET_CANDIDATES = {"concrete_compressive_strength", "strength"}


def normalize_column(name: str) -> str:
    name = name.strip().lower()
    name = name.replace("²", "2").replace("³", "3")
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return name


def load_data() -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(DATA)
    df.columns = [normalize_column(col) for col in df.columns]
    target = next((col for col in df.columns if col in TARGET_CANDIDATES), None)
    if target is None:
        raise ValueError("Could not find the concrete compressive strength target column.")
    # Strength categories are derived from the target and must never enter model features.
    leakage = [col for col in df.columns if "strength_category" in col or col in {"category", "categoria_resistencia"}]
    df = df.drop(columns=leakage, errors="ignore")
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    if df.empty:
        raise ValueError("No usable numeric records remain after cleaning.")
    return df, target


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df, target = load_data()
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
    }
    rows, predictions = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({"model": name, "r2": r2_score(y_test, pred),
                     "mae_mpa": mean_absolute_error(y_test, pred),
                     "rmse_mpa": np.sqrt(mean_squared_error(y_test, pred))})
    metrics = pd.DataFrame(rows).sort_values("mae_mpa")
    metrics.to_csv(OUT / "model_metrics.csv", index=False)
    result = pd.DataFrame({"actual_mpa": y_test.to_numpy()})
    for name, pred in predictions.items():
        result[normalize_column(name) + "_predicted_mpa"] = pred
    result.to_csv(OUT / "predictions.csv", index=False)

    best = metrics.iloc[0]["model"]
    pred = predictions[best]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred, alpha=.65, color="#2864dc")
    limits = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax.plot(limits, limits, "--", color="#e4a33b", label="Ideal prediction")
    ax.set(title=f"Observed vs predicted · {best}", xlabel="Observed strength (MPa)", ylabel="Predicted strength (MPa)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "observed_vs_predicted.png", dpi=160)
    print(f"Rows: {len(df):,}; features: {X.shape[1]}")
    print(metrics.to_string(index=False))
    print("Metrics and prediction plot saved under outputs/.")

if __name__ == "__main__":
    main()

