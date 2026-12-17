from firebase_config import db
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load local environment variables
load_dotenv()

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Vaas Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# FIREBASE CONNECTION TEST
# --------------------------------------------------

if st.button("Test Firebase Connection"):

    try:
        db.collection("connection_test").document("test").set({
            "status": "connected",
            "project_id": "vaasou-725b0",
            "database_id": "vaas135"
        })

        st.success(
            "Firebase Firestore connected successfully!"
        )

    except Exception as e:

        st.error(
            f"Firebase connection failed: {e}"
        )

# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .brand-title {
        font-size: 32px;
        font-weight: 700;
        color: #2563eb;
        margin-bottom: 0;
    }

    .brand-subtitle {
        font-size: 15px;
        color: #64748b;
        margin-top: 5px;
    }

    .welcome-card {
        background: white;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #e2e8f0;
        text-align: center;
        margin-top: 30px;
    }

    [data-testid="stChatMessage"] {
        border-radius: 14px;
        padding: 12px;
    }

    [data-testid="stSidebar"] {
        background-color: #f1f5f9;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------------------------
# 4. API KEY CONFIGURATION
# --------------------------------------------------

try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = os.getenv("GROQ_API_KEY")


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🤖 VAAS AI")

    st.caption("Your personal AI assistant")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()

    st.markdown("### About")

    st.write(
        "Vaas Chatbot is an AI-powered assistant "
        "designed to help you with questions, "
        "learning and everyday tasks."
    )

    st.divider()

    st.caption("Powered by Groq AI")
    st.caption("Version 2.1")


# --------------------------------------------------
# 6. MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<p class="brand-title">🤖 Vaas Chatbot</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="brand-subtitle">'
    'Your intelligent AI companion. Ask anything, learn anything.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# 7. WELCOME SCREEN
# --------------------------------------------------

if not st.session_state.chat_history:

    st.markdown("""
    <div class="welcome-card">
        <h2>👋 Welcome to Vaas Chatbot!</h2>
        <p>How can I help you today?</p>
        <p>
            Ask questions, explore ideas, learn new things
            and get instant AI assistance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### What would you like to explore?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            "📚 **Learning**\n\n"
            "Learn new concepts and technologies."
        )

    with col2:
        st.info(
            "💻 **Programming**\n\n"
            "Get help with Python, SQL and coding."
        )

    with col3:
        st.info(
            "💡 **Ideas**\n\n"
            "Explore ideas and solve problems."
        )


# --------------------------------------------------
# 8. DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# 9. LLM INITIALIZATION AND CHAT
# --------------------------------------------------

user_prompt = st.chat_input("Message Vaas Chatbot...")

if user_prompt:

    # Save user message
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_prompt
    })

    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Check API key
    if not api_key:

        st.error(
            "Groq API key is missing. "
            "Please configure GROQ_API_KEY in Streamlit Secrets."
        )

    else:

        try:

            # Initialize Groq LLM
            llm = ChatGroq(
                model="openai/gpt-oss-20b",
                temperature=0.2,
                api_key=api_key
            )

            # Conversation memory
            messages = [
                {
                    "role": "system",
                    "content": """
                    You are Vaas AI, a helpful and intelligent assistant.

                    Instructions:
                    1. Remember previous messages in the conversation.
                    2. Understand follow-up questions using conversation context.
                    3. Provide accurate and relevant answers.
                    4. Explain technical topics with examples.
                    5. Keep answers clear and structured.
                    """
                },
                *st.session_state.chat_history
            ]

            # Generate streaming response
            with st.chat_message("assistant"):

                response_placeholder = st.empty()

                assistant_response = ""

                with st.spinner("Vaas AI is thinking..."):

                    for chunk in llm.stream(messages):

                        if isinstance(chunk.content, str):

                            assistant_response += chunk.content

                            response_placeholder.markdown(
                                assistant_response + "▌"
                            )

                response_placeholder.markdown(assistant_response)

            # Save assistant response
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": assistant_response
            })

        except Exception as e:

            st.error(
                "Unable to generate a response. "
                "Please try again."
            )

            print(f"Chatbot error: {e}")
