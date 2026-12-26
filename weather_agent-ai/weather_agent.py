"""
Weather Assistant using Pydantic AI, OpenWeatherMap and Groq (GPT-OSS 120B).
This file holds the agent and its tools.
"""

# Standard libraries
import os
from datetime import datetime, timedelta, timezone

# Third-party libraries
import requests
from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.settings import ModelSettings

load_dotenv()

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
if not os.getenv("GROQ_API_KEY") or not OPENWEATHER_API_KEY:
    raise SystemExit("Missing GROQ_API_KEY or OPENWEATHER_API_KEY in .env")

BASE_URL = "https://api.openweathermap.org/data/2.5"


class WeatherForecast(BaseModel):
    location: str
    description: str
    temperature_celsius: float
    local_time: str


weather_agent = Agent(
    model="groq:openai/gpt-oss-120b",
    model_settings=ModelSettings(temperature=0.1),
    output_type=str,
    system_prompt=(
        "You are a helpful weather assistant. Use 'get_weather_forecast' for current "
        "conditions and 'get_hourly_forecast' for any future time or date. If the exact "
        "time isn't listed, use the nearest slot. Always mention the date and local time "
        "that the temperature applies to. Past weather isn't available. "
        "Never guess temperatures."
    ),
)


def fetch(endpoint: str, city: str) -> dict:
    """Calls OpenWeatherMap and handles errors."""
    try:
        res = requests.get(
            f"{BASE_URL}/{endpoint}",
            params={"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"},
            timeout=10,
        )
    except requests.RequestException:
        raise RuntimeError("Could not reach the weather service.") from None

    if res.status_code == 404:
        raise ModelRetry(f"City '{city}' not found. Check the spelling.")
    if not res.ok:
        raise RuntimeError(f"Weather service error (HTTP {res.status_code})")
    return res.json()


def local_time(timestamp: float, offset_seconds: int) -> str:
    """Converts a timestamp to the city's local date and time."""
    tz = timezone(timedelta(seconds=offset_seconds))
    return datetime.fromtimestamp(timestamp, tz).strftime("%a %d %b %Y, %I:%M %p")


@weather_agent.tool_plain
def get_weather_forecast(city: str) -> WeatherForecast:
    """Fetches the current weather for a city (right now only)."""
    data = fetch("weather", city)
    return WeatherForecast(
        location=data["name"],
        description=data["weather"][0]["description"].capitalize(),
        temperature_celsius=data["main"]["temp"],
        local_time=local_time(data["dt"], data["timezone"]),
    )


@weather_agent.tool_plain
def get_hourly_forecast(city: str) -> dict:
    """
    Forecast for a city in 3-hour steps for the next 5 days, in the city's local time.
    Use for questions about tonight, tomorrow, or a specific time or date.
    """
    data = fetch("forecast", city)
    offset = data["city"]["timezone"]
    return {
        "city": data["city"]["name"],
        "local_time_now": local_time(datetime.now(timezone.utc).timestamp(), offset),
        "forecast": [
            f"{local_time(x['dt'], offset)}: {x['main']['temp']}°C, "
            f"{x['weather'][0]['description']}"
            for x in data["list"]
        ],
    }


# Terminal version (skipped when app.py imports this file)
if __name__ == "__main__":
    print("☔ Weather Assistant is ready! Type 'exit' to quit.")
    while True:
        question = input("\n🌤 Ask any query or ask weather for Any City: ").strip()
        if question.lower() in {"exit", "quit", ""}:
            print("👋 Have a nice day!")
            break
        try:
            print("📍", weather_agent.run_sync(question).output)
        except Exception as e:
            print("⚠️ Error:", e)