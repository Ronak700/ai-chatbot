"""
llm_client.py
--------------
A small, provider-agnostic wrapper around the OpenAI and Google Gemini
chat-completion APIs.

Why this file exists (for your viva/report):
- Keeps all "talking to the LLM" logic in one place (separation of concerns).
- Exposes a single function `stream_reply()` that both the OpenAI backend
  and the Gemini backend implement the same way, so the Streamlit UI layer
  (app.py) never needs to know which provider is active.
- Demonstrates prompt engineering: a configurable SYSTEM_PROMPT plus a
  sliding-window chat history that gets sent with every request so the
  model has conversational context.
"""

import os
from typing import Generator, List, Dict


# ---------------------------------------------------------------------------
# 1. Prompt Engineering: system prompt template
# ---------------------------------------------------------------------------
# This is the "personality" / instruction layer of the assistant. Changing
# this string is the simplest way to demonstrate prompt engineering in a
# demo or viva: e.g. turn it into a "Socratic tutor", "code reviewer", etc.
DEFAULT_SYSTEM_PROMPT = """You are a helpful, concise AI assistant built for a college project.
- Answer clearly and directly.
- If the user asks something ambiguous, ask a brief clarifying question.
- Keep responses focused; avoid unnecessary repetition.
- If you are unsure of a fact, say so instead of guessing.
"""

# How many previous turns (user+assistant pairs) to keep in context.
# This keeps token usage bounded while still giving the model memory of
# the recent conversation ("chat history" feature).
MAX_HISTORY_TURNS = 8


def trim_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Keep only the most recent MAX_HISTORY_TURNS*2 messages (user+assistant)."""
    max_messages = MAX_HISTORY_TURNS * 2
    if len(history) > max_messages:
        return history[-max_messages:]
    return history


# ---------------------------------------------------------------------------
# 2. OpenAI backend
# ---------------------------------------------------------------------------
def stream_openai_reply(
    history: List[Dict[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    model: str = "gpt-4o-mini",
) -> Generator[str, None, None]:
    """
    Streams a reply token-by-token from the OpenAI Chat Completions API.

    history: list of {"role": "user"/"assistant", "content": "..."} dicts
    Yields: string chunks as they arrive (for real-time typing effect in UI).
    """
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        yield "[ERROR] OPENAI_API_KEY is not set. Add it to your .env file."
        return

    client = OpenAI(api_key=api_key)
    messages = [{"role": "system", "content": system_prompt}] + trim_history(history)

    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=0.7,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as exc:  # pragma: no cover - surfaced directly in UI
        yield f"[ERROR] OpenAI request failed: {exc}"


# ---------------------------------------------------------------------------
# 3. Gemini backend
# ---------------------------------------------------------------------------
def stream_gemini_reply(
    history: List[Dict[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    model: str = "gemini-1.5-flash",
) -> Generator[str, None, None]:
    """
    Streams a reply token-by-token from the Google Gemini API.

    Gemini's SDK uses role names "user" and "model" (not "assistant"), so we
    translate our internal format before sending.
    """
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        yield "[ERROR] GEMINI_API_KEY is not set. Add it to your .env file."
        return

    genai.configure(api_key=api_key)
    gen_model = genai.GenerativeModel(
        model_name=model,
        system_instruction=system_prompt,
    )

    trimmed = trim_history(history)
    # Everything except the final user message becomes prior chat history;
    # the final message is what we actually send to get a new reply.
    *prior_turns, last_message = trimmed
    gemini_history = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [m["content"]]}
        for m in prior_turns
    ]

    try:
        chat = gen_model.start_chat(history=gemini_history)
        response = chat.send_message(last_message["content"], stream=True)
        for chunk in response:
            if chunk.text:
                yield chunk.text
    except Exception as exc:  # pragma: no cover - surfaced directly in UI
        yield f"[ERROR] Gemini request failed: {exc}"


# ---------------------------------------------------------------------------
# 4. Public dispatcher used by the Streamlit UI
# ---------------------------------------------------------------------------
def stream_reply(
    provider: str,
    history: List[Dict[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> Generator[str, None, None]:
    """
    Single entry point the UI calls. `provider` is "OpenAI" or "Gemini".
    """
    if provider == "OpenAI":
        yield from stream_openai_reply(history, system_prompt)
    elif provider == "Gemini":
        yield from stream_gemini_reply(history, system_prompt)
    else:
        yield f"[ERROR] Unknown provider: {provider}"
