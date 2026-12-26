
"""Streamlit web page for the Weather Assistant
with Weather Alerts & Notifications.
"""

import asyncio
import os
import threading
import pandas as pd
import streamlit as st

from weather_alerts import generate_weather_alerts

st.set_page_config(
    page_title="Weather Assistant",
    page_icon="☔",
    layout="wide"
)

# --------------------------------------------------
# 1. API CONFIGURATION
# --------------------------------------------------

try:
    for key in ("GROQ_API_KEY", "OPENWEATHER_API_KEY"):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except Exception:
    pass

# Import after API keys are configured
from weather_agent import fetch, weather_agent


# --------------------------------------------------
# 2. ASYNC EVENT LOOP
# --------------------------------------------------

@st.cache_resource
def get_loop():
    loop = asyncio.new_event_loop()

    threading.Thread(
        target=loop.run_forever,
        daemon=True
    ).start()

    return loop


# --------------------------------------------------
# 3. WEATHER DATA WITH CACHING
# --------------------------------------------------

@st.cache_data(ttl=600)
def load_city(city: str):
    return (
        fetch("weather", city),
        fetch("forecast", city)
    )


# --------------------------------------------------
# 4. SESSION STATE
# --------------------------------------------------

st.session_state.setdefault("messages", [])
st.session_state.setdefault("history", [])

# Track notifications already displayed
st.session_state.setdefault(
    "notified_alert_ids", set()
)


# --------------------------------------------------
# 5. APPLICATION HEADER
# --------------------------------------------------

st.title("☔ Weather Assistant")

st.caption(
    "AI Weather Assistant powered by "
    "Pydantic AI, Groq and OpenWeatherMap"
)


# --------------------------------------------------
# 6. SIDEBAR CONFIGURATION
# --------------------------------------------------

with st.sidebar:

    st.header("🌍 Weather Settings")

    city = st.text_input(
        "City for dashboard",
        "Hyderabad"
    ).strip()

    if st.button(
        "🔄 Refresh Weather",
        use_container_width=True
    ):
        load_city.clear()
        st.rerun()

    st.divider()

    # Weather alert settings
    st.subheader("🚨 Weather Alert Settings")

    max_temperature = st.slider(
        "High temperature threshold (°C)",
        min_value=25,
        max_value=50,
        value=40
    )

    max_humidity = st.slider(
        "High humidity threshold (%)",
        min_value=50,
        max_value=100,
        value=85
    )

    max_wind = st.slider(
        "High wind threshold (m/s)",
        min_value=5,
        max_value=30,
        value=15
    )

    rain_probability = st.slider(
        "Rain probability threshold (%)",
        min_value=20,
        max_value=100,
        value=70
    )

    notifications_enabled = st.toggle(
        "Enable popup notifications",
        value=True
    )

    thresholds = {
        "max_temperature": max_temperature,
        "max_humidity": max_humidity,
        "max_wind": max_wind,
        "rain_probability": rain_probability
    }

    if st.button(
        "Reset notification history",
        use_container_width=True
    ):
        st.session_state.notified_alert_ids.clear()
        st.rerun()

    st.divider()

    # Clear existing chat
    if st.button(
        "🗑️ Clear chat",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

    # Download chat button placeholder
    chat_slot = st.empty()


# --------------------------------------------------
# 7. WEATHER DASHBOARD
# --------------------------------------------------

if city:

    try:

        now, forecast = load_city(city)

        st.subheader(
            f"📍 {now['name']}: "
            f"{now['weather'][0]['description'].capitalize()}"
        )

        # Current weather metrics
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "🌡️ Temperature",
            f"{now['main']['temp']:.1f} °C"
        )

        c2.metric(
            "🤔 Feels Like",
            f"{now['main']['feels_like']:.1f} °C"
        )

        c3.metric(
            "💧 Humidity",
            f"{now['main']['humidity']}%"
        )

        c4.metric(
            "💨 Wind",
            f"{now['wind']['speed']} m/s"
        )

        # Additional weather information
        st.subheader("📊 Additional Weather Details")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Pressure",
            f"{now['main']['pressure']} hPa"
        )

        c2.metric(
            "Visibility",
            f"{now.get('visibility', 0) / 1000:.1f} km"
        )

        c3.metric(
            "Cloud Cover",
            f"{now['clouds']['all']}%"
        )

        c4.metric(
            "Wind Direction",
            f"{now.get('wind', {}).get('deg', 0)}°"
        )

        # Sunrise and sunset
        offset = forecast["city"]["timezone"]

        from datetime import datetime, timedelta, timezone

        local_tz = timezone(timedelta(seconds=offset))

        sunrise = datetime.fromtimestamp(
            now["sys"]["sunrise"], local_tz
        ).strftime("%I:%M %p")

        sunset = datetime.fromtimestamp(
            now["sys"]["sunset"], local_tz
        ).strftime("%I:%M %p")

        c1, c2 = st.columns(2)

        c1.info(f"🌅 Sunrise: {sunrise}")
        c2.info(f"🌇 Sunset: {sunset}")

        # Existing five-day forecast chart
        chart = pd.DataFrame(
            {
                "Temperature (°C)": [
                    x["main"]["temp"]
                    for x in forecast["list"]
                ]
            },
            index=pd.to_datetime(
                [
                    x["dt"] + offset
                    for x in forecast["list"]
                ],
                unit="s"
            )
        )

        with st.expander(
            "📈 5-day temperature forecast"
        ):
            st.line_chart(chart)

        # --------------------------------------------------
        # 8. WEATHER ALERTS & NOTIFICATIONS
        # --------------------------------------------------

        st.divider()

        st.subheader(
            "🚨 Weather Alerts & Notifications"
        )

        alerts = generate_weather_alerts(
            current=now,
            forecast=forecast,
            thresholds=thresholds
        )

        if alerts:

            st.write(
                f"**{len(alerts)} active weather alert(s)**"
            )

            # Display alerts
            for alert in alerts:

                with st.container(border=True):

                    if alert["severity"] == "critical":

                        st.error(
                            f"{alert['title']}\n\n"
                            f"{alert['message']}"
                        )

                    elif alert["severity"] == "warning":

                        st.warning(
                            f"{alert['title']}\n\n"
                            f"{alert['message']}"
                        )

                    else:

                        st.info(
                            f"{alert['title']}\n\n"
                            f"{alert['message']}"
                        )

                    st.caption(
                        f"Local date/time: {alert['time']}"
                    )

            # Popup notifications
            if notifications_enabled:

                new_alerts = [
                    alert for alert in alerts
                    if alert["id"]
                    not in st.session_state.notified_alert_ids
                ]

                for alert in new_alerts:

                    icon = (
                        "🚨"
                        if alert["severity"] == "critical"
                        else "⚠️"
                    )

                    st.toast(
                        alert["title"],
                        icon=icon
                    )

                # Remember displayed notifications
                st.session_state.notified_alert_ids.update(
                    alert["id"] for alert in alerts
                )

        else:

            st.success(
                "✅ No weather alerts based on "
                "your configured thresholds."
            )

    except Exception as e:

        st.warning(
            f"Couldn't load the dashboard: {e}"
        )


# --------------------------------------------------
# 9. AI WEATHER CHATBOT
# --------------------------------------------------

st.divider()

st.subheader("🤖 Ask Your AI Weather Assistant")

clicked = None

examples = [
    "Do I need an umbrella today?",
    "How is tomorrow morning?"
]

for column, example in zip(
    st.columns(len(examples)),
    examples
):

    if column.button(example):

        clicked = f"{example} City: {city}"


# Display previous chat messages
for msg in st.session_state.messages:

    st.chat_message(
        msg["role"]
    ).write(msg["text"])


question = (
    st.chat_input(
        "Ask about the weather in any city"
    )
    or clicked
)


if question:

    # Display user message
    st.chat_message("user").write(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "🌤️ Checking the weather..."
        ):

            try:

                future = asyncio.run_coroutine_threadsafe(
                    weather_agent.run(
                        question,
                        message_history=st.session_state.history
                    ),
                    get_loop()
                )

                result = future.result(timeout=60)

                answer = result.output

                st.session_state.history = (
                    result.all_messages()
                )

            except Exception as e:

                answer = f"⚠️ Error: {e}"

            st.write(answer)

    # Save conversation
    st.session_state.messages += [
        {
            "role": "user",
            "text": question
        },
        {
            "role": "assistant",
            "text": answer
        }
    ]


# --------------------------------------------------
# 10. DOWNLOAD CHAT HISTORY
# --------------------------------------------------

if st.session_state.messages:

    chat_text = "\n\n".join(
        f"{m['role']}: {m['text']}"
        for m in st.session_state.messages
    )

    chat_slot.download_button(
        "⬇️ Download chat",
        chat_text,
        "weather_chat.txt"
    )
