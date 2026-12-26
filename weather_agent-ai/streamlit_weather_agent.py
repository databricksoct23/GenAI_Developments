"""Streamlit web page for the Weather Assistant."""

import asyncio
import os
import threading

import streamlit as st

st.set_page_config(page_title="Weather Assistant", page_icon="☔")

# Streamlit Cloud uses Secrets; locally the keys come from .env
try:
    for key in ("GROQ_API_KEY", "OPENWEATHER_API_KEY"):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except FileNotFoundError:
    pass

from weather_agent import weather_agent  # import after the keys are set


@st.cache_resource
def get_loop():
    """One background event loop, reused across Streamlit reruns."""
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


st.title("☔ Weather Assistant")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("history", [])

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["text"])

if question := st.chat_input("Ask any query or ask weather for Any City"):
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