# 🎙️ VoxAI — Voice-Controlled Personal AI Agent

Speak a command, and watch it turn into a real, executed action — file creation, code generation, summarization, or conversation — all from your voice.

VoxAI is a local-first voice agent that combines fast speech-to-text with an LLM brain to understand natural spoken instructions and carry them out on your machine, no typing required.

---

## ✨ Features

- 🗣️ **Voice-to-Action Pipeline** — Speak a single command and VoxAI transcribes, understands, and executes it
- ⚡ **Fast & Accurate STT** — Powered by Groq's hosted Whisper for near-instant, high-accuracy transcription
- 🌐 **Multilingual & Code-Switched** — Tested on 20+ diverse commands, including mixed-language speech
- 🔁 **Offline Fallback** — Automatically falls back to local Faster-Whisper when the cloud API is unavailable
- 🧠 **Conversational Memory** — Remembers the last 10 turns for natural, context-aware follow-ups
- 🛠️ **4 Real Local Actions** — File creation, code generation, summarization, and general chat
- 🔒 **Secure by Design** — Zero hardcoded credentials (Streamlit secrets manager) and sandboxed file I/O with path traversal protection
- 🚀 **Sub-2s Latency** — Optimized for a responsive, real-time feel

## 🧩 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Speech-to-Text | Groq Whisper (cloud) + Faster-Whisper (local fallback) |
| LLM | Llama 3.3 |
| Interface | Streamlit |
| Security | Streamlit Secrets Manager, sandboxed file I/O |

## 📁 Project Structure

```
VoxAI-Voice-Agent/
├── core/              # Core agent logic (STT, LLM orchestration, memory)
├── tools/             # Action handlers (file creation, code gen, summarization, chat)
├── app.py             # Streamlit application entry point
├── requirements.txt   # Python dependencies
└── README.md
```

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- A [Groq API key](https://console.groq.com/)

### Installation

```bash
# Clone the repository
git clone https://github.com/Sanvi09Kulkarni/VoxAI-Voice-Agent.git
cd VoxAI-Voice-Agent

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Add your Groq API key to Streamlit's secrets file:

```toml
# .streamlit/secrets.toml
GROQ_API_KEY = "your-api-key-here"
```

### Run

```bash
streamlit run app.py
```

## 🎯 Usage

1. Launch the app and grant microphone access.
2. Speak a command, for example:
   - *"Create a file called notes.txt with today's meeting summary"*
   - *"Write a Python function to reverse a linked list"*
   - *"Summarize this paragraph for me"*
3. VoxAI transcribes your speech, determines the right action, and executes it — showing the result instantly in the UI.

## 📊 Performance

- **Transcription accuracy:** 95%+
- **End-to-end latency:** Sub-2 seconds
- **Tested on:** 20+ diverse voice commands, including multilingual and code-switched audio

## 🔒 Security

- No API keys or credentials are ever hardcoded — all secrets are managed via Streamlit's secrets manager
- File operations are sandboxed with path traversal protection to prevent unauthorized filesystem access

## 📝 Background

This project was originally built as part of a technical assignment for a Mem0 internship, exploring how voice interfaces can make AI agents more accessible for hands-free, real-world tasks.

## 📄 License

This project is open source and available for learning and personal use. Feel free to fork and adapt it.

---

<p align="center">Built with 🎙️ by <a href="https://github.com/Sanvi09Kulkarni">Sanvi Kulkarni</a></p>
