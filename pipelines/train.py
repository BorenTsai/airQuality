import datetime
import json
import os
from pathlib import Path

import lance
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from lib.models import DatasetMetadata
from lib.utils import plot_air_quality_forecast


def _compute_metrics(labels: pd.DataFrame, predictions: pd.DataFrame, model_dir: Path) -> None:
    mse = mean_squared_error(labels.iloc[:, 0], predictions)
    r2 = r2_score(labels.iloc[:, 0], predictions)

    metrics = {
        "mse": mse,
        "r_squared": r2,
    }

    with open(str(model_dir / "metrics.json"), "w") as f:
        f.write(json.dumps(metrics))


def _create_plot(
    metadata: DatasetMetadata,
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    dates: pd.Series,
    model_dir: Path,
) -> None:
    df = labels
    df["predicted_pm25"] = predictions
    df["date"] = dates
    df = df.sort_values(by=["date"])

    file_path = str(model_dir / "pm25_hindcast.png")
    plot_air_quality_forecast(metadata.city, metadata.street, df, file_path, hindcast=True)


def train(country: str, city: str, street: str, day: datetime.date):
    metadata = DatasetMetadata.load(country, city, street)

    # Process data
    weather_df = lance.dataset(metadata.get_weather_ds_uri()).to_table().to_pandas()
    aq_df = lance.dataset(metadata.get_aq_ds_uri()).to_table().to_pandas()
    joined = aq_df.merge(weather_df, on=["date", "city"], how="left")

    y = joined[["pm25"]]
    X = joined.drop(["city", "country", "street", "pm25", "url"], axis=1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train_features = X_train.drop(["date"], axis=1)
    X_test_features = X_test.drop(["date"], axis=1)

    # Train Model
    xgb_regressor = XGBRegressor()
    xgb_regressor.fit(X_train_features, y_train)
    y_pred = xgb_regressor.predict(X_test_features)

    # Persist artifacts
    base_model_dir = Path(f"artifacts/{country}/{city}/{street}")
    model_dir = base_model_dir / day.strftime("%Y-%m-%d")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir, exist_ok=True)

    xgb_regressor.save_model(str(model_dir / "model.json"))
    _compute_metrics(y_test, y_pred, model_dir)
    _create_plot(metadata, y_test, y_pred, X_test["date"], model_dir)

    latest_dir = base_model_dir / "latest"
    latest_dir.unlink(missing_ok=True)
    os.symlink(model_dir.name, latest_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--country", type=str, required=True)
    parser.add_argument("--city", type=str, required=True)
    parser.add_argument("--street", type=str, required=True)

    args = parser.parse_args()
    today = datetime.date.today()
    train(args.country, args.city, args.street, today)
