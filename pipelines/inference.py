import datetime
from pathlib import Path

import lance
from xgboost import XGBRegressor

from lib.models import DatasetMetadata
from lib.utils import plot_air_quality_forecast


def main(country: str, city: str, street: str, day: datetime.date) -> None:
    metadata = DatasetMetadata.load(country, city, street)
    model_dir = Path(f"artifacts/{country}/{city}/{street}/latest")

    model = XGBRegressor()
    model.load_model(model_dir / "model.json")

    print(today.strftime("%Y-%m-%d"))
    weather_df = (
        lance.dataset(metadata.get_weather_ds_uri())
        .to_table(filter=f"date >= timestamp '{today.strftime('%Y-%m-%d')}'")
        .to_pandas()
    )

    features = weather_df[
        [
            "temperature_2m_mean",
            "precipitation_sum",
            "wind_speed_10m_max",
            "wind_direction_10m_dominant",
        ]
    ]

    out = model.predict(features)

    predictions_df = weather_df[["date"]]
    predictions_df["predicted_pm25"] = out

    file_path = f"{country}_{city}_{street}_pm25_prediction.png"
    plot_air_quality_forecast(
        metadata.city, metadata.street, predictions_df, file_path, hindcast=False
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--country", type=str, required=True)
    parser.add_argument("--city", type=str, required=True)
    parser.add_argument("--street", type=str, required=True)

    args = parser.parse_args()

    today = datetime.date.today()
    main(args.country, args.city, args.street, today)
