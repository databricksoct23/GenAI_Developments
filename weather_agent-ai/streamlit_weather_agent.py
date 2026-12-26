"""Streamlit web page for the Weather Assistant."""

import asyncio
import os
import threading

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Weather Assistant", page_icon="☔")

try:
    for key in ("GROQ_API_KEY", "OPENWEATHER_API_KEY"):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except FileNotFoundError:
    pass

from weather_agent import fetch, weather_agent  # import after the keys are set


@st.cache_resource
def get_loop():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


@st.cache_data(ttl=600)
def load_city(city: str):
    return fetch("weather", city), fetch("forecast", city)


st.session_state.setdefault("messages", [])
st.session_state.setdefault("history", [])

st.title("☔ Weather Assistant")

# ---------- Sidebar ----------
with st.sidebar:
    city = st.text_input("City for dashboard", "Hyderabad").strip()

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

    chat_slot = st.empty()  # filled at the end, so it includes the latest reply

# ---------- Dashboard ----------
if city:
    try:
        now, forecast = load_city(city)
        st.subheader(f"{now['name']}: {now['weather'][0]['description'].capitalize()}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Temperature", f"{now['main']['temp']:.1f} °C")
        c2.metric("Feels like", f"{now['main']['feels_like']:.1f} °C")
        c3.metric("Humidity", f"{now['main']['humidity']}%")
        c4.metric("Wind", f"{now['wind']['speed']} m/s")

        offset = forecast["city"]["timezone"]
        chart = pd.DataFrame(
            {"Temperature (°C)": [x["main"]["temp"] for x in forecast["list"]]},
            index=pd.to_datetime(
                [x["dt"] + offset for x in forecast["list"]], unit="s"
            ),
        )
        with st.expander("📈 5-day temperature forecast"):
            st.line_chart(chart)
    except Exception as e:
        st.warning(f"Couldn't load the dashboard: {e}")

# ---------- Chat ----------
st.divider()

clicked = None
examples = ["Do I need an umbrella today?", "How is tomorrow morning?"]
for column, example in zip(st.columns(len(examples)), examples):
    if column.button(example):
        clicked = f"{example} City: {city}"

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["text"])

question = st.chat_input("Ask about the weather in any city") or clicked

if question:
    st.chat_message("user").write(question)

    with st.chat_message("assistant"), st.spinner("Checking the weather..."):
        try:
            future = asyncio.run_coroutine_threadsafe(
                weather_agent.run(question, message_history=st.session_state.history),
                get_loop(),
            )
            result = future.result(timeout=60)
            answer = result.output
            st.session_state.history = result.all_messages()
        except Exception as e:
            answer = f"⚠️ Error: {e}"
        st.write(answer)

    st.session_state.messages += [
        {"role": "user", "text": question},
        {"role": "assistant", "text": answer},
    ]

if st.session_state.messages:
    chat_text = "\n\n".join(
        f"{m['role']}: {m['text']}" for m in st.session_state.messages
    )
    chat_slot.download_button("⬇️ Download chat", chat_text, "weather_chat.txt")
