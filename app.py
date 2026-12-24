"""
Voice-Controlled Local AI Agent
Main Streamlit UI Entry Point
"""

import hashlib
import os
import tempfile
import time

import streamlit as st

from core.stt import transcribe_audio
from core.agent import plan_turn
from core.llm import get_client
from core.runner import run_calls
from core import config  # noqa: F401  (loads .env locally)
from tools.safe_path import safe_path

# Load from Streamlit secrets if available
if hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Voice AI Agent",
    page_icon="🎙️",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    .step-box {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 8px 0;
        border-left: 4px solid #7c3aed;
    }
    .step-label {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #a78bfa;
        margin-bottom: 4px;
    }
    .step-value {
        font-size: 15px;
        color: #e2e8f0;
    }
    .intent-chip {
        display: inline-block;
        background: #7c3aed;
        color: white;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 13px;
        font-weight: 600;
    }
    .success-box {
        background: #052e16;
        border: 1px solid #16a34a;
        border-radius: 8px;
        padding: 14px;
        color: #86efac;
    }
    .error-box {
        background: #2d0a0a;
        border: 1px solid #dc2626;
        border-radius: 8px;
        padding: 14px;
        color: #fca5a5;
    }
    .history-item {
        background: #12121f;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        border-left: 3px solid #4f46e5;
        font-size: 13px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []  # list of {text, intent, action, result}
if "chat_context" not in st.session_state:
    st.session_state.chat_context = []  # rolling chat messages

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    stt_backend = st.selectbox(
        "STT Backend",
        ["faster-whisper (local)", "Groq API", "OpenAI Whisper API"],
        index=1,
        help="Choose your Speech-to-Text engine.",
    )

    llm_backend = st.selectbox(
        "LLM Backend",
        ["Groq API", "OpenAI API"],
        help="Both support native function calling.",
    )

    api_key = st.text_input(
        "API Key", type="password", value=os.getenv("GROQ_API_KEY", "")
    )
    os.environ["GROQ_API_KEY"] = api_key if llm_backend == "Groq API" else ""
    os.environ["OPENAI_API_KEY"] = api_key if llm_backend == "OpenAI API" else ""
    groq_model = st.text_input("Model name", value=config.GROQ_MODEL)

    st.divider()
    confirm_file_ops = st.toggle(
        "Human-in-the-loop",
        value=True,
        help="Ask for confirmation before writing files.",
    )
    st.divider()

    # Session history
    st.subheader("📜 Session History")
    if st.session_state.history:
        for i, h in enumerate(reversed(st.session_state.history[-8:])):
            st.markdown(
                f'<div class="history-item">'
                f"<b>#{len(st.session_state.history)-i}</b> "
                f'[{h["intent"]}] {h["text"][:60]}…'
                f"</div>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No actions yet.")

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.session_state.chat_context = []
        st.rerun()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🎙️ Voice-Controlled Local AI Agent")
st.caption("Speak or upload audio → auto-transcribe → detect intent → execute locally")

# ── Input section ─────────────────────────────────────────────────────────────
col_mic, col_upload = st.columns(2)

audio_bytes = None
audio_source = None

with col_mic:
    st.subheader("🎤 Record")
    mic_audio = st.audio_input("Click to record", key="mic")
    if mic_audio:
        audio_bytes = mic_audio.read()
        audio_source = "microphone"

with col_upload:
    st.subheader("📂 Upload")
    uploaded = st.file_uploader(
        "Upload .wav or .mp3", type=["wav", "mp3", "ogg", "m4a"]
    )
    if uploaded:
        audio_bytes = uploaded.read()
        audio_source = uploaded.name

# ── Pipeline ──────────────────────────────────────────────────────────────────
if audio_bytes:
    st.divider()
    st.subheader("🔄 Pipeline")
    audio_id = hashlib.md5(audio_bytes).hexdigest()

    # STT + planning run only once per new audio (not on every Streamlit rerun)
    if st.session_state.get("audio_id") != audio_id:
        suffix = ".wav"
        if audio_source and "." in str(audio_source):
            suffix = "." + str(audio_source).rsplit(".", 1)[-1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            with st.spinner("🎧 Transcribing audio…"):
                transcript, stt_error = transcribe_audio(
                    tmp_path,
                    backend=stt_backend,
                )
        finally:
            os.unlink(tmp_path)

        if stt_error:
            st.markdown(
                f'<div class="error-box">❌ STT Error: {stt_error}</div>',
                unsafe_allow_html=True,
            )
            st.stop()

        messages = st.session_state.chat_context + [
            {"role": "user", "content": transcript}
        ]
        t0 = time.time()
        try:
            with st.spinner("🧠 Planning…"):
                plan = plan_turn(get_client(llm_backend), groq_model, messages)
        except Exception as exc:
            st.markdown(
                f'<div class="error-box">❌ Planning Error: {exc}</div>',
                unsafe_allow_html=True,
            )
            st.stop()
        plan_secs = time.time() - t0

        st.session_state.audio_id = audio_id
        st.session_state.transcript = transcript
        st.session_state.plan = plan
        st.session_state.plan_secs = plan_secs
        st.session_state.state = "planned"  # planned | cancelled | done
        st.session_state.outcome = None

    transcript = st.session_state.transcript
    plan = st.session_state.plan
    plan_secs = st.session_state.plan_secs
    calls = plan["calls"] if plan["type"] == "tool_calls" else []

    st.markdown(
        f'<div class="step-box">'
        f'<div class="step-label">Step 1 · Transcription</div>'
        f'<div class="step-value">💬 {transcript}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if plan["type"] == "answer":
        chips = '<span class="intent-chip">direct answer</span>'
    elif calls:
        chips = " + ".join(
            f'<span class="intent-chip">{c["tool"].name}</span>' for c in calls
        )
    else:
        chips = '<span class="intent-chip">no valid tool call</span>'
    st.markdown(
        f'<div class="step-box">'
        f'<div class="step-label">Step 2 · Plan ({plan_secs:.2f}s)</div>'
        f'<div class="step-value">{chips}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    if calls:
        st.json(
            [{"tool": c["tool"].name, "args": c["args"].model_dump()} for c in calls],
            expanded=False,
        )
    if plan["type"] == "tool_calls":
        for r in plan["rejected"]:
            st.warning(f"Blocked invalid tool call `{r['name']}`: {r['error'][:200]}")

    # ── Confirmation gate: execute only on an explicit "Yes" click ─────────
    do_execute = False
    if st.session_state.state == "planned":
        if calls and confirm_file_ops and plan["needs_confirm"]:
            st.warning(
                "⚠️ This action will write files to `output/`. Proceed?",
                icon="⚠️",
            )
            col_yes, col_no = st.columns(2)
            with col_yes:
                if st.button("✅ Yes, execute", type="primary"):
                    do_execute = True
            with col_no:
                if st.button("❌ Cancel"):
                    st.session_state.state = "cancelled"
                    st.rerun()
        else:
            do_execute = True
    elif st.session_state.state == "cancelled":
        st.info("Action cancelled.")

    # ── Execution ──────────────────────────────────────────────────────────
    if do_execute:
        if plan["type"] == "answer":
            action_taken, result, exec_error = "Direct answer", plan["text"], None
        elif not calls:
            action_taken, result, exec_error = (
                "Blocked",
                "⚠️ No valid tool call was allowed to run.",
                None,
            )
        else:
            with st.spinner("⚙️ Executing…"):
                action_taken, result, exec_error = run_calls(
                    calls, transcript, llm_backend, groq_model
                )
        st.session_state.outcome = (action_taken, result, exec_error)
        st.session_state.state = "done"

        # Update chat context for memory (keep tool output short)
        st.session_state.chat_context.append({"role": "user", "content": transcript})
        st.session_state.chat_context.append(
            {"role": "assistant", "content": result[:500]}
        )
        st.session_state.chat_context = st.session_state.chat_context[-20:]

        st.session_state.history.append(
            {
                "text": transcript,
                "intent": ", ".join(c["tool"].name for c in calls) or "answer",
                "action": action_taken,
                "result": result,
            }
        )

    # ── Result (stays visible across reruns) ───────────────────────────────
    if st.session_state.state == "done" and st.session_state.outcome:
        action_taken, result, exec_error = st.session_state.outcome

        st.markdown(
            f'<div class="step-box">'
            f'<div class="step-label">Step 3 · Action Taken</div>'
            f'<div class="step-value">🛠️ {action_taken}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.subheader("✅ Result")
        if exec_error:
            st.markdown(
                f'<div class="error-box">❌ {exec_error}</div>', unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="success-box">{result}</div>', unsafe_allow_html=True
            )

            # Show generated file contents (path-checked via safe_path)
            fname = None
            for c in calls:
                fname = getattr(c["args"], "filename", None) or fname
            if fname:
                try:
                    p = safe_path(fname)
                    if p.exists():
                        with st.expander(f"📄 View generated file: {fname}"):
                            st.code(
                                p.read_text(encoding="utf-8"),
                                language=(
                                    fname.rsplit(".", 1)[-1] if "." in fname else "text"
                                ),
                            )
                except ValueError:
                    pass
