# 🎙️ VoxAI: Voice-Controlled Personal AI Agent

Speak a command and watch it turn into a real, executed action: file creation, code generation, summarization, or conversation.

VoxAI transcribes your speech with Whisper, uses an LLM (Llama 3.3) to work out what you want, and runs the matching tool, with every step shown in a Streamlit UI.

**Live demo:** https://voice-ai-agent-09.streamlit.app

---

## ✨ Features

- 🗣️ **Voice-to-action pipeline:** one spoken command is transcribed, understood and executed
- 🎤 **Two input modes:** record from the microphone or upload a `.wav` / `.mp3` / `.ogg` / `.m4a` file
- ⚡ **Fast STT:** Groq-hosted Whisper large-v3 for near-instant transcription
- 🧠 **Structured intent detection:** Llama 3.3 returns JSON (intents and parameters) that drives the tools
- 🔗 **Compound commands:** several intents from one sentence, e.g. "write a retry function and save it to retry.py"
- 🛠️ **4 actions:** create file, write code, summarize, general chat
- 🧾 **Session memory:** the last 10 turns are kept as context for follow-up requests
- 🛟 **Graceful degradation:** if the LLM call fails, a rule-based keyword classifier takes over
- 🔌 **Switchable backends:** Groq (default), OpenAI, or local (Faster-Whisper for STT, Ollama for the LLM)
- 🔒 **Secure by design:** no hardcoded credentials, and all file writes are sandboxed to `output/` with path traversal protection

## 🧩 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| Speech-to-Text | Groq Whisper large-v3 (default), Faster-Whisper (local option) |
| LLM | Llama 3.3 70B via Groq (default), Ollama or OpenAI (optional) |
| Interface | Streamlit |
| Secrets | Streamlit secrets / environment variables |

## 🏗️ Architecture

```
Mic / file upload
      ↓
core/stt.py        audio → text (Whisper)
      ↓
core/intent.py     text → JSON {intents, params} (Llama 3.3, rule-based fallback)
      ↓
core/executor.py   picks and runs the right tool(s)
      ↓
tools/*            file_ops | code_gen | summarizer | chat
      ↓
output/ folder + Streamlit UI (transcript → intent → action → result)
```

## 📁 Project Structure

```
VoxAI-Voice-Agent/
├── app.py               # Streamlit UI and pipeline orchestration (entry point)
├── requirements.txt     # Python dependencies
├── core/
│   ├── stt.py           # Speech-to-text (Groq / OpenAI / Faster-Whisper)
│   ├── intent.py        # Intent classification + JSON parsing + fallback
│   └── executor.py      # Dispatches intents to tools
├── tools/
│   ├── file_ops.py      # Create files (sandboxed to output/)
│   ├── code_gen.py      # Generate code and save it
│   ├── summarizer.py    # Summarize text
│   └── chat.py          # General conversation
└── output/              # All generated files are written here (created automatically)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or newer
- Git
- A free Groq API key from https://console.groq.com (create one under **API Keys**)
- A microphone (optional, you can upload audio files instead)

### Step 1: Clone the repository

```bash
git clone https://github.com/Sanvi09Kulkarni/VoxAI-Voice-Agent.git
cd VoxAI-Voice-Agent
```

### Step 2: Create and activate a virtual environment

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

You should now see `(.venv)` at the start of your terminal prompt.

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Add your Groq API key

Pick **one** of these:

**Option A: secrets file (recommended)**

Create `.streamlit/secrets.toml` in the project folder:

```toml
GROQ_API_KEY = "your-api-key-here"
```

**Option B: environment variable**

```bash
# Windows (PowerShell)
$env:GROQ_API_KEY="your-api-key-here"

# macOS / Linux
export GROQ_API_KEY="your-api-key-here"
```

**Option C: sidebar**

Skip this step and paste the key into the **API Key** field in the app's sidebar after launching.

> `.streamlit/secrets.toml` is listed in `.gitignore`, so your key is never committed.

### Step 5: Run the app

```bash
streamlit run app.py
```

Streamlit opens **http://localhost:8501** in your browser. Run this command from the project root (the folder containing `app.py`).

### Step 6: Configure the sidebar

| Setting | Value |
|---|---|
| STT Backend | `Groq API` |
| LLM Backend | `Groq API` |
| Model name | `llama-3.3-70b-versatile` |

### Step 7: Try it

1. Click the microphone and allow browser access, or upload an audio file.
2. Say a command such as:
   - *"Create a file called notes.txt"*
   - *"Write a Python function to reverse a linked list and save it to reverse.py"*
   - *"Summarize the concept of machine learning in simple terms"*
   - *"What is recursion?"*
3. The UI shows the **transcription**, **detected intent**, **action taken** and **final result**. Generated files appear in the `output/` folder.

## 🖥️ Optional: Fully Local Mode

No cloud API needed, but it needs a reasonably capable machine.

- **STT:** choose `faster-whisper (local)` in the sidebar. The model downloads on first use and runs on CPU, so it is slower than Groq.
- **LLM:** install [Ollama](https://ollama.com), then:
  ```bash
  ollama pull llama3
  ollama serve
  ```
  Choose `Ollama (local)` in the sidebar.

## ☁️ Deploying to Streamlit Cloud

1. Push the repo to GitHub.
2. Go to https://share.streamlit.io, click **New app**, and select the repo, branch `main` and `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your-api-key-here"
   ```
4. Deploy. Use the Groq backends on the cloud, since Ollama and a local Whisper model are not available there.

## 🧰 Troubleshooting

| Problem | Fix |
|---|---|
| `ImportError: cannot import name ...` | Make sure `core/` and `tools/` each contain `__init__.py` and that you run from the project root |
| `model_decommissioned` error from Groq | Set the model name in the sidebar to `llama-3.3-70b-versatile` (or check https://console.groq.com/docs/deprecations) |
| Transcription is very slow | Switch STT Backend to `Groq API` |
| Transcript appears in the wrong language | Use the Groq STT backend and speak clearly in a quiet room |
| `Connection refused` on port 11434 | Ollama is not running. Start it with `ollama serve` or switch the LLM backend to `Groq API` |
| Microphone not working | Allow microphone access in the browser, or upload an audio file instead |
| `GROQ_API_KEY not set` | Complete Step 4 |

## 📊 Performance

Measured by manual testing on 20+ spoken commands (not a formal benchmark):

- **Transcription:** about 1s on Groq, and 95%+ of commands transcribed correctly
- **Intent classification:** about 1-2s
- **End to end:** roughly 2s for simple actions. Code generation and summaries take longer because they make a second LLM call

## 🔒 Security

- No API keys are hardcoded. Secrets come from Streamlit secrets or environment variables.
- Every file path is resolved to an absolute path and checked against the `output/` directory, so inputs like `../../etc/passwd` are rejected.
- Generated files can only be written inside `output/`.

## ⚠️ Known Limitations

- Memory is per browser session and is lost when the tab closes.
- On Streamlit Cloud, files in `output/` are temporary and not isolated per user.
- Only 4 intents are supported. New tools are added as a file in `tools/` plus a route in `core/executor.py`.
- No authentication and no automated test suite yet.

## 🗺️ Roadmap

- Replace the fixed intent list with a tool registry and function calling
- Persistent history in a database
- Per-user storage and authentication
- Formal WER evaluation and automated tests
- Voice output (text-to-speech)

## 📝 Background

Originally built for a technical assignment for a Mem0 internship, exploring how voice interfaces can make AI agents more accessible for hands-free tasks.

## 📄 License

Open source for learning and personal use. Feel free to fork and adapt.

---

<p align="center">Built with 🎙️ by <a href="https://github.com/Sanvi09Kulkarni">Sanvi Kulkarni</a></p>
