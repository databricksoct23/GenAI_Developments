
"""Rule-based weather alert engine."""

from datetime import datetime, timezone, timedelta


def city_local_time(timestamp, offset):
    tz = timezone(timedelta(seconds=offset))
    return datetime.fromtimestamp(timestamp, tz).strftime(
        "%d %b %Y, %I:%M %p"
    )


def generate_weather_alerts(
    current,
    forecast,
    thresholds
):
    """
    Generate alerts from current weather and forecast.

    Returns a list of alert dictionaries.
    """

    alerts = []

    offset = forecast["city"]["timezone"]

    current_temp = current["main"]["temp"]
    current_humidity = current["main"]["humidity"]
    current_wind = current.get("wind", {}).get("speed", 0)

    # Current weather timestamp
    current_time = current["dt"]

    def add_alert(
        alert_type,
        severity,
        title,
        message,
        timestamp
    ):
        alert_time = city_local_time(timestamp, offset)

        alerts.append({
            "id": f"{alert_type}_{timestamp}",
            "type": alert_type,
            "severity": severity,
            "title": title,
            "message": message,
            "time": alert_time
        })

    # ------------------------------------------------
    # 1. HIGH TEMPERATURE ALERT
    # ------------------------------------------------

    if current_temp >= thresholds["max_temperature"]:

        add_alert(
            "high_temperature",
            "critical",
            "🔥 High Temperature",
            f"Current temperature is {current_temp:.1f}°C.",
            current_time
        )

    # ------------------------------------------------
    # 2. HIGH HUMIDITY ALERT
    # ------------------------------------------------

    if current_humidity >= thresholds["max_humidity"]:

        add_alert(
            "high_humidity",
            "warning",
            "💧 High Humidity",
            f"Current humidity is {current_humidity}%.",
            current_time
        )

    # ------------------------------------------------
    # 3. HIGH WIND ALERT
    # ------------------------------------------------

    if current_wind >= thresholds["max_wind"]:

        add_alert(
            "high_wind",
            "warning",
            "💨 High Wind Speed",
            f"Current wind speed is {current_wind} m/s.",
            current_time
        )

    # ------------------------------------------------
    # 4. RAIN ALERT - NEXT 24 HOURS
    # ------------------------------------------------

    import time

    now = time.time()

    next_24_hours = [
        item for item in forecast["list"]
        if now <= item["dt"] <= now + 86400
    ]

    if next_24_hours:

        highest_rain = max(
            next_24_hours,
            key=lambda x: x.get("pop", 0)
        )

        rain_probability = (
            highest_rain.get("pop", 0) * 100
        )

        if rain_probability >= thresholds["rain_probability"]:

            add_alert(
                "rain",
                "warning",
                "🌧️ Rain Alert",
                (
                    f"Rain probability is "
                    f"{rain_probability:.0f}%."
                ),
                highest_rain["dt"]
            )

    # ------------------------------------------------
    # 5. FORECAST HIGH TEMPERATURE ALERT
    # ------------------------------------------------

    if next_24_hours:

        hottest = max(
            next_24_hours,
            key=lambda x: x["main"]["temp"]
        )

        forecast_temp = hottest["main"]["temp"]

        if forecast_temp >= thresholds["max_temperature"]:

            add_alert(
                "forecast_temperature",
                "warning",
                "🌡️ Upcoming High Temperature",
                (
                    f"Forecast temperature may reach "
                    f"{forecast_temp:.1f}°C."
                ),
                hottest["dt"]
            )

    # ------------------------------------------------
    # 6. FORECAST HIGH WIND ALERT
    # ------------------------------------------------

    if next_24_hours:

        strongest_wind = max(
            next_24_hours,
            key=lambda x: x.get("wind", {}).get("speed", 0)
        )

        forecast_wind = strongest_wind.get(
            "wind", {}
        ).get("speed", 0)

        if forecast_wind >= thresholds["max_wind"]:

            add_alert(
                "forecast_wind",
                "warning",
                "💨 Upcoming Strong Wind",
                (
                    f"Forecast wind speed may reach "
                    f"{forecast_wind:.1f} m/s."
                ),
                strongest_wind["dt"]
            )

    # Sort critical alerts first
    priority = {
        "critical": 0,
        "warning": 1,
        "info": 2
    }

    alerts.sort(
        key=lambda x: (
            priority[x["severity"]],
            x["time"]
        )
    )

    return alerts
