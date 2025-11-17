import datetime
import os

import lance
import pandas as pd

from lib.models import DatasetMetadata
from lib.utils import get_hourly_weather_forecast, get_pm25

AQICN_API_KEY = os.environ["AQICN_API_KEY"]


def ds_upsert(dataset_uri: str, df: pd.DataFrame) -> None:
    ds = lance.dataset(dataset_uri)

    earliest_aq_date = pd.Series.min(df["date"])
    date_filter = f"date >= timestamp '{earliest_aq_date.isoformat()}'"
    ds.delete(date_filter)

    ds = lance.write_dataset(df, ds.uri, mode="append")
    return None


def _get_daily_weather_df(ds_metadata: DatasetMetadata) -> pd.DataFrame:
    hourly_df = get_hourly_weather_forecast(ds_metadata.latitude, ds_metadata.longitude)
    hourly_df = hourly_df.set_index("date")

    # We will only make 1 daily prediction, so we will replace the hourly forecasts with a single daily forecast
    # We only want the daily weather data, so only get weather at 12:00
    daily_df = hourly_df.between_time("11:59", "12:01")
    daily_df = daily_df.reset_index()
    daily_df["date"] = pd.to_datetime(daily_df["date"]).dt.tz_convert("UTC")
    daily_df["city"] = ds_metadata.city

    return daily_df


def insert_latest(country: str, city: str, street: str, day: datetime.date):
    metadata = DatasetMetadata.load(country, city, street)

    aq_today_df = get_pm25(
        metadata.aqicn_url, metadata.country, metadata.city, metadata.street, day, AQICN_API_KEY
    )
    ds_upsert(metadata.get_aq_ds_uri(), aq_today_df)

    daily_weather = _get_daily_weather_df(metadata)
    ds_upsert(metadata.get_weather_ds_uri(), daily_weather)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--country", type=str, required=True)
    parser.add_argument("--city", type=str, required=True)
    parser.add_argument("--street", type=str, required=True)

    args = parser.parse_args()

    today = datetime.date.today()
    insert_latest(country=args.country, city=args.city, street=args.street, day=today)
