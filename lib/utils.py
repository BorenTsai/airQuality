import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import openmeteo_requests
import pandas as pd
import requests
import requests_cache
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from retry_requests import retry as weather_retry
from tenacity import retry, stop_after_attempt, wait_exponential

AQI_BREAKPOINTS = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]


def get_dataset_path(country: str, city: str, street: str) -> Path:
    return Path(f"datasets/{country}/{city}/{street}")


@retry(
    wait=wait_exponential(multiplier=1, min=4, max=10),
    stop=stop_after_attempt(5),
)
def make_request(url: str, method="GET", _body: dict | None = None) -> dict:
    response = requests.request(method, url)
    if response.status_code != 200:
        raise requests.exceptions.RequestException(response.status_code)

    data = None
    try:
        data = response.json()
    except Exception:
        raise requests.exceptions.RequestException(f"Failed to deserialize json data: {e}.")

    return data


def get_pm25(
    aqicn_url: str, country: str, city: str, street: str, day: datetime.date, api_key: str
) -> pd.DataFrame:
    url = f"{aqicn_url}/?token={api_key}"
    data = make_request(url)

    if data.get("data") == "Unknown station":
        raise Exception("Failed to get air quality data from station")

    if data.get("status") == "ok":
        aqi_data = data.get("data", {})
        aq_today_df = pd.DataFrame()

        aq_today_df["pm25"] = [aqi_to_pm25(aqi_data.get("iaqi", {}).get("pm25", {}).get("v", None))]
        aq_today_df["pm25"] = aq_today_df["pm25"].astype("float32")
        aq_today_df["country"] = country
        aq_today_df["city"] = city
        aq_today_df["street"] = street
        aq_today_df["date"] = day
        aq_today_df["date"] = pd.to_datetime(aq_today_df["date"]).dt.tz_localize("UTC")
        aq_today_df["url"] = aqicn_url
    else:
        raise requests.exceptions.RequestException(data["data"])

    return aq_today_df


def get_historical_weather(
    city: str, start_date: datetime.date, end_date: datetime.date, latitude: float, longitude: float
) -> pd.DataFrame:
    cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
    retry_session = weather_retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    # Make sure all required weather variables are listed here
    # The order of variables in hourly or daily is important to assign them correctly below
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
            "temperature_2m_mean",
            "precipitation_sum",
            "wind_speed_10m_max",
            "wind_direction_10m_dominant",
        ],
    }
    responses = openmeteo.weather_api(url, params=params)

    response = responses[0]
    print(f"Coordinates {response.Latitude()}°N {response.Longitude()}°E")
    print(f"Elevation {response.Elevation()} m asl")
    print(f"Timezone {response.Timezone()} {response.TimezoneAbbreviation()}")
    print(f"Timezone difference to GMT+0 {response.UtcOffsetSeconds()} s")

    daily = response.Daily()
    daily_temperature_2m_mean = daily.Variables(0).ValuesAsNumpy()
    daily_precipitation_sum = daily.Variables(1).ValuesAsNumpy()
    daily_wind_speed_10m_max = daily.Variables(2).ValuesAsNumpy()
    daily_wind_direction_10m_dominant = daily.Variables(3).ValuesAsNumpy()

    daily_data = {
        "date": pd.date_range(
            start=pd.to_datetime(daily.Time(), unit="s"),
            end=pd.to_datetime(daily.TimeEnd(), unit="s"),
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive="left",
        ).tz_localize("UTC")
    }
    daily_data["temperature_2m_mean"] = daily_temperature_2m_mean
    daily_data["precipitation_sum"] = daily_precipitation_sum
    daily_data["wind_speed_10m_max"] = daily_wind_speed_10m_max
    daily_data["wind_direction_10m_dominant"] = daily_wind_direction_10m_dominant

    daily_dataframe = pd.DataFrame(data=daily_data)
    daily_dataframe = daily_dataframe.dropna()
    daily_dataframe["city"] = city
    return daily_dataframe


def get_hourly_weather_forecast(latitude, longitude):
    cache_session = requests_cache.CachedSession(".cache", expire_after=3600)
    retry_session = weather_retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "models": "ecmwf_ifs",
        "hourly": ["temperature_2m", "precipitation", "wind_speed_10m", "wind_direction_10m"],
    }
    responses = openmeteo.weather_api(url, params=params)

    response = responses[0]
    print(f"Coordinates {response.Latitude()}°N {response.Longitude()}°E")
    print(f"Elevation {response.Elevation()} m asl")
    print(f"Timezone {response.Timezone()} {response.TimezoneAbbreviation()}")
    print(f"Timezone difference to GMT+0 {response.UtcOffsetSeconds()} s")

    hourly = response.Hourly()
    hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()
    hourly_precipitation = hourly.Variables(1).ValuesAsNumpy()
    hourly_wind_speed_10m = hourly.Variables(2).ValuesAsNumpy()
    hourly_wind_direction_10m = hourly.Variables(3).ValuesAsNumpy()

    hourly_data = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s"),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s"),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        ).tz_localize("UTC")
    }
    hourly_data["temperature_2m_mean"] = hourly_temperature_2m
    hourly_data["precipitation_sum"] = hourly_precipitation
    hourly_data["wind_speed_10m_max"] = hourly_wind_speed_10m
    hourly_data["wind_direction_10m_dominant"] = hourly_wind_direction_10m

    hourly_dataframe = pd.DataFrame(data=hourly_data)
    hourly_dataframe = hourly_dataframe.dropna()
    return hourly_dataframe


def plot_air_quality_forecast(
    city: str, street: str, df: pd.DataFrame, file_path: str, hindcast=False
):
    fig, ax = plt.subplots(figsize=(10, 6))

    day = pd.to_datetime(df["date"]).dt.date
    # Plot each column separately in matplotlib
    ax.plot(
        day,
        df["predicted_pm25"],
        label="Predicted PM2.5",
        color="red",
        linewidth=2,
        marker="o",
        markersize=5,
        markerfacecolor="blue",
    )

    # Set the y-axis to a logarithmic scale
    ax.set_yscale("log")
    ax.set_yticks([p[0] for p in AQI_BREAKPOINTS])
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(bottom=1)

    # Set the labels and title
    ax.set_xlabel("Date")
    ax.set_title(f"PM2.5 Predicted (Logarithmic Scale) for {city}, {street}")
    ax.set_ylabel("PM2.5")

    colors = ["green", "yellow", "orange", "red", "purple", "darkred"]
    labels = ["Good", "Moderate", "Unhealthy for Some", "Unhealthy", "Very Unhealthy", "Hazardous"]
    ranges = [(pm25_aqi_pair[0], pm25_aqi_pair[1]) for pm25_aqi_pair in AQI_BREAKPOINTS]
    for color, (start, end) in zip(colors, ranges):
        ax.axhspan(start, end, color=color, alpha=0.3)

    # Add a legend for the different Air Quality Categories
    patches = [
        Patch(color=colors[i], label=f"{labels[i]}: {ranges[i][0]}-{ranges[i][1]}")
        for i in range(len(colors))
    ]
    legend1 = ax.legend(
        handles=patches, loc="upper right", title="Air Quality Categories", fontsize="x-small"
    )

    # Aim for ~10 annotated values on x-axis, will work for both forecasts ans hindcasts
    if len(df.index) > 11:
        every_x_tick = len(df.index) / 10
        ax.xaxis.set_major_locator(MultipleLocator(every_x_tick))

    plt.xticks(rotation=45)

    if hindcast == True:
        ax.plot(
            day,
            df["pm25"],
            label="Actual PM2.5",
            color="black",
            linewidth=2,
            marker="^",
            markersize=5,
            markerfacecolor="grey",
        )
        _legend2 = ax.legend(loc="upper left", fontsize="x-small")
        ax.add_artist(legend1)

    plt.tight_layout()
    plt.savefig(file_path)
    return plt


def pm25_to_aqi(pm25):
    """
    Convert PM2.5 concentration (μg/m³) to AQI.

    Args:
        pm25: PM2.5 concentration in μg/m³

    Returns:
        AQI value (rounded to nearest integer)
    """
    # Find the appropriate breakpoint range
    for c_low, c_high, i_low, i_high in AQI_BREAKPOINTS:
        if c_low <= pm25 <= c_high:
            # Linear interpolation formula
            aqi = ((i_high - i_low) / (c_high - c_low)) * (pm25 - c_low) + i_low
            return round(aqi)

    # Handle values above the highest breakpoint
    if pm25 > 325.4:
        return 500  # AQI maxes out at 500

    # Handle negative values
    return 0


def aqi_to_pm25(aqi):
    """
    Convert AQI to PM2.5 concentration (μg/m³).

    Args:
        aqi: Air Quality Index value

    Returns:
        PM2.5 concentration in μg/m³
    """
    # PM2.5 breakpoints and corresponding AQI values

    # Find the appropriate AQI range
    for c_low, c_high, i_low, i_high in AQI_BREAKPOINTS:
        if i_low <= aqi <= i_high:
            # Inverse linear interpolation formula
            pm25 = ((aqi - i_low) / (i_high - i_low)) * (c_high - c_low) + c_low
            return round(pm25, 1)

    # Handle values above 500
    if aqi > 500:
        return 325.4  # Return max PM2.5 value

    # Handle negative values
    return 0.0
