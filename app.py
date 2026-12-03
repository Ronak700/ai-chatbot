"""
app.py
------
Streamlit front-end for the AI Chatbot college project.

Features demonstrated:
1. Conversational assistant with prompt-engineered system instructions
2. Chat history (persisted across turns using st.session_state)
3. Streaming replies (tokens appear as they're generated, like ChatGPT)
4. Works with either OpenAI or Gemini, switchable from the sidebar

Run with:  streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

from llm_client import stream_reply, DEFAULT_SYSTEM_PROMPT

load_dotenv()  # reads OPENAI_API_KEY / GEMINI_API_KEY from a local .env file

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")

# ---------------------------------------------------------------------------
# Sidebar: configuration controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")

    provider = st.selectbox("LLM Provider", ["OpenAI", "Gemini"], index=0)

    st.caption(
        "Set the matching API key as an environment variable "
        "(`OPENAI_API_KEY` or `GEMINI_API_KEY`) before running, "
        "e.g. in a `.env` file."
    )

    system_prompt = st.text_area(
        "System Prompt (prompt engineering)",
        value=DEFAULT_SYSTEM_PROMPT,
        height=180,
        help="Edit this to change the assistant's persona/behavior.",
    )

    if st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("College Project · AI Chatbot using OpenAI / Gemini API")

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.title("🤖 AI Chatbot")
st.caption(f"Currently using: **{provider}**")

# Initialize chat history in session state (persists across reruns/turns)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input box
user_input = st.chat_input("Type your message...")

if user_input:
    # 1. Show and store the user's message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Stream the assistant's reply
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_reply = ""
        for chunk in stream_reply(provider, st.session_state.messages, system_prompt):
            full_reply += chunk
            placeholder.markdown(full_reply + "▌")  # cursor effect while streaming
        placeholder.markdown(full_reply)

    # 3. Save assistant's final reply to history
    st.session_state.messages.append({"role": "assistant", "content": full_reply})
