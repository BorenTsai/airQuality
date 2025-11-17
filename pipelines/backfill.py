import datetime
from collections import namedtuple

import lance
import pandas as pd
from geopy.geocoders import Nominatim

from lib.models import DatasetMetadata
from lib.utils import get_dataset_path, get_historical_weather

Location = namedtuple("Location", ["lat", "lon"])


def _get_lat_lon(city: str, street: str) -> Location:
    geolocator = Nominatim(user_agent="air-quality-predictor")

    loc = geolocator.geocode(street)
    if loc is None:
        loc = geolocator.geocode(city)

    if loc is None:
        raise Exception("Failed to get location data")

    lat = round(loc.latitude, 2)
    lon = round(loc.longitude, 2)

    return Location(lat=lat, lon=lon)


def _add_locale_info_to_aq_df(
    df: pd.DataFrame,
    country: str,
    city: str,
    street: str,
    aqicn_url: str,
) -> pd.DataFrame:
    df = df[["date", "pm25"]]
    df["pm25"] = df["pm25"].astype("float32")
    df.dropna(inplace=True)
    df["country"] = country
    df["city"] = city
    df["street"] = street
    df["url"] = aqicn_url

    return df


def _get_min_max_date_from_df(
    df: pd.DataFrame, date_format: str = "%Y-%m-%d"
) -> tuple[datetime.date, datetime.date]:
    earliest_aq_date = pd.Series.min(df["date"])
    earliest_aq_date = earliest_aq_date.strftime(date_format)
    latest_aq_date = pd.Series.max(df["date"])
    latest_aq_date = latest_aq_date.strftime(date_format)

    return earliest_aq_date, latest_aq_date


def save_lance_dataset(df: pd.DataFrame, dataset_name: str):
    lance.write_dataset(df, dataset_name, mode="overwrite")


def backfill(day: datetime.date, country: str, city: str, street: str, aqicn_url: str):
    dataset_base_path = get_dataset_path(country, city, street)

    # Read historical pm25 data.
    df = pd.read_csv(f"{dataset_base_path}/data.csv", parse_dates=["date"], skipinitialspace=True)
    df = _add_locale_info_to_aq_df(df, country, city, street, aqicn_url)
    earliest_aq_date, latest_aq_date = _get_min_max_date_from_df(df)
    lat_lon = _get_lat_lon(city, street)

    # Read historical weather data.
    weather_df = get_historical_weather(city, earliest_aq_date, day, lat_lon.lat, lat_lon.lon)

    metadata = DatasetMetadata(
        country=country,
        city=city,
        street=street,
        aqicn_url=aqicn_url,
        latitude=lat_lon.lat,
        longitude=lat_lon.lon,
        min_date=earliest_aq_date,
        max_date=latest_aq_date,
    )

    # Persist datasets and metadata.
    save_lance_dataset(df, metadata.get_aq_ds_uri())
    save_lance_dataset(weather_df, metadata.get_weather_ds_uri())
    metadata.save()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--country", type=str, required=True)
    parser.add_argument("--city", type=str, required=True)
    parser.add_argument("--street", type=str, required=True)
    parser.add_argument("--aqicn-url", type=str, required=True)

    args = parser.parse_args()

    today = datetime.date.today()
    backfill(
        day=today,
        country=args.country,
        city=args.city,
        street=args.street,
        aqicn_url=args.aqicn_url,
    )
