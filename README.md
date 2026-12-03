# AI Chatbot using OpenAI / Gemini API

A conversational assistant with prompt-engineered responses, chat history,
and streaming replies, built with Python and Streamlit.

**Difficulty:** Intermediate
**Tech stack:** Python, OpenAI API / Gemini API, Streamlit

---

## ✨ Features

| Feature | How it's implemented |
|---|---|
| Conversational assistant | `llm_client.py` wraps both OpenAI and Gemini behind one interface |
| Prompt engineering | Editable `SYSTEM_PROMPT` (sidebar) shapes the assistant's persona/behavior |
| Chat history | Stored in `st.session_state.messages`; trimmed to last 8 turns before each API call |
| Streaming replies | Both providers use `stream=True`; UI updates token-by-token with a typing cursor |
| Provider switch | Toggle between OpenAI and Gemini from the sidebar without touching code |

---

## 📁 Project Structure

```
ai-chatbot-project/
├── app.py            # Streamlit UI (entry point)
├── llm_client.py      # Provider-agnostic OpenAI/Gemini streaming client
├── requirements.txt   # Python dependencies
├── .env.example       # Template for API keys
└── README.md
```

---

## 🚀 Setup & Run

1. **Install dependencies** (Python 3.9+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your API key(s):**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and paste in your key(s):
   - Get an OpenAI key: https://platform.openai.com/api-keys
   - Get a Gemini key: https://aistudio.google.com/app/apikey

   You only need the key for whichever provider you plan to demo.

3. **Run the app:**
   ```bash
   streamlit run app.py
   ```
   This opens the chatbot in your browser at `http://localhost:8501`.

4. **Chat!** Pick a provider in the sidebar, optionally edit the system
   prompt, and start typing in the chat box at the bottom.

---

## 🧠 How it works (for your report / viva)

1. **User sends a message** → appended to `st.session_state.messages`
   (this is the chat history, and it persists as long as the browser
   session is open).
2. **The full history + system prompt is sent to the LLM** via
   `stream_reply()` in `llm_client.py`. Only the most recent 8 turns are
   sent, to keep requests fast and within token limits — this is a common
   real-world technique called a *sliding context window*.
3. **The model streams its answer back** chunk by chunk. Streamlit renders
   each chunk into the same message bubble as it arrives, producing the
   "typing" effect you see in ChatGPT/Gemini.
4. **The finished reply is saved** back into the chat history so the next
   turn has full context.

### Why two providers?
Showing that the same UI can be powered by either OpenAI's `gpt-4o-mini`
or Google's `gemini-1.5-flash` demonstrates that the application logic is
decoupled from any single vendor — useful if a key runs out of quota, one
API is down, or you want to compare answer quality/cost.

### Possible extensions (good for "Future Scope" section)
- Persist chat history to a database (SQLite) so it survives app restarts
- Add file/PDF upload and let the bot answer questions about the document
- Add user authentication so each person has their own chat history
- Track token usage/cost per session
- Add voice input/output

---

## ⚠️ Notes

- Never commit your real `.env` file — only `.env.example` should be
  checked into version control.
- Free tiers of both APIs have rate limits; if you see errors, wait a
  minute and try again or switch providers from the sidebar.
