# 🎙️ Voice-Controlled Local AI Agent

A fully local, privacy-first AI agent that accepts audio input, transcribes it, classifies your intent, and executes the right tool — all displayed in a clean Streamlit UI.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Audio Input** | Microphone recording (browser) OR file upload (.wav/.mp3/.ogg) |
| **Speech-to-Text** | `faster-whisper` locally (CPU int8) or Groq/OpenAI APIs |
| **Intent Classification** | Ollama (local LLM), Groq, or OpenAI — returns structured JSON |
| **Compound Commands** | Multiple intents in one utterance |
| **Human-in-the-Loop** | Confirmation prompt before any file write |
| **Session Memory** | Chat context persists within a session |
| **Graceful Degradation** | Rule-based fallback classifier if LLM is down |
| **Safe File Ops** | All writes restricted to `output/` with path traversal guard |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│                  Streamlit UI                   │
│  (mic input / file upload / settings sidebar)  │
└────────────────────┬────────────────────────────┘
                     │ audio bytes
                     ▼
┌─────────────────────────────────────────────────┐
│          core/stt.py  — Speech-to-Text          │
│  faster-whisper (local)  |  Groq  |  OpenAI    │
└────────────────────┬────────────────────────────┘
                     │ transcript (str)
                     ▼
┌─────────────────────────────────────────────────┐
│        core/intent.py  — Intent Classifier      │
│  Ollama (local LLM)  |  Groq  |  OpenAI        │
│  Returns → { intents: [...], params: {...} }   │
└────────────────────┬────────────────────────────┘
                     │ intent_result
                     ▼
┌─────────────────────────────────────────────────┐
│        core/executor.py  — Tool Dispatcher      │
├──────────┬──────────┬──────────┬────────────────┤
│ create   │ write    │summarize │  general_chat  │
│ _file    │ _code    │          │                │
│(file_ops)│(code_gen)│(summariz)│   (chat.py)   │
└──────────┴──────────┴──────────┴────────────────┘
                     │ result
                     ▼
              output/ directory
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/voice-agent.git
cd voice-agent
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your LLM backend (choose one)

#### Option A — Ollama (recommended, fully local)

```bash
# Install Ollama from https://ollama.com
ollama pull llama3          # ~4 GB download
ollama serve                # starts on localhost:11434
```

#### Option B — Groq (free cloud API, very fast)

```bash
# Get a free key at https://console.groq.com
export GROQ_API_KEY="gsk_..."
```

#### Option C — OpenAI

```bash
export OPENAI_API_KEY="sk-..."
```

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🖥️ Hardware Notes

| Component | Minimum | Recommended |
|---|---|---|
| **faster-whisper (base)** | 4 GB RAM, any CPU | 8 GB RAM |
| **faster-whisper (small)** | 8 GB RAM | GPU (CUDA) |
| **Ollama llama3** | 8 GB RAM | 16 GB RAM |

> **If your machine can't run Whisper locally:** Select "Groq API" in the STT dropdown. Groq hosts `whisper-large-v3` for free and transcribes in under a second.  
> **If your machine can't run Ollama:** Select "Groq API" for the LLM backend too. The free tier is generous for development.

---

## 🎯 Supported Intents

| Intent | Trigger phrases (examples) |
|---|---|
| `create_file` | "create a file called notes.txt", "make a new file" |
| `write_code` | "write a Python function for…", "generate a script that…" |
| `summarize` | "summarize this text…", "give me a TL;DR of…" |
| `general_chat` | anything else |

**Compound command example:**  
*"Summarize this paragraph and save it to summary.txt"*  
→ intents: `["summarize", "create_file"]` — both run in sequence.

---

## 📁 Project Structure

```
voice-agent/
├── app.py                  # Streamlit UI (entry point)
├── requirements.txt
├── output/                 # All generated files land here (git-ignored)
├── core/
│   ├── stt.py              # Speech-to-Text
│   ├── intent.py           # Intent classification
│   └── executor.py         # Dispatch to tools
└── tools/
    ├── file_ops.py         # create_file tool
    ├── code_gen.py         # write_code tool
    ├── summarizer.py       # summarize tool
    └── chat.py             # general_chat tool
```

---

## 🔒 Safety

- **All file writes are restricted to `output/`** — path traversal is blocked at the `file_ops` layer.
- **Human-in-the-loop** toggle (on by default) asks for confirmation before any file operation.
- No data leaves your machine unless you choose a cloud API backend.

---

## 🏆 Bonus Features Implemented

- [x] **Compound commands** — multiple intents per utterance
- [x] **Human-in-the-loop** — confirmation before file writes
- [x] **Graceful degradation** — rule-based fallback if LLM is unavailable
- [x] **Session memory** — rolling chat context within a session

---

## 📝 License

MIT
