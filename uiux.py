import os
import re
from textwrap import dedent

import requests
import streamlit as st
from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.youtube import YouTubeTools
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="YouTube Analyzer Agent",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 2.2rem; max-width: 860px; }

    .hero {
        text-align: center;
        padding: 2.2rem 1rem 1.6rem 1rem;
        border-radius: 24px;
        background: linear-gradient(135deg, #ff4b4b 0%, #c4144f 50%, #6a11cb 100%);
        color: #fff;
        box-shadow: 0 18px 40px rgba(196, 20, 79, 0.28);
        margin-bottom: 1.6rem;
    }
    .hero h1 { font-size: 2.2rem; font-weight: 800; margin: 0 0 .4rem 0; color: #fff; }
    .hero p  { font-size: 1.02rem; opacity: .92; margin: 0; }

    .stTextInput input {
        border-radius: 14px !important;
        padding: 0.85rem 1rem !important;
        font-size: 1rem !important;
        border: 1.5px solid rgba(128,128,128,.35) !important;
    }
    .stTextInput input:focus {
        border-color: #ff4b4b !important;
        box-shadow: 0 0 0 3px rgba(255,75,75,.18) !important;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 14px;
        padding: 0.8rem 1rem;
        font-weight: 700;
        font-size: 1.05rem;
        border: none;
        color: #fff;
        background: linear-gradient(90deg, #ff4b4b, #c4144f);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(255,75,75,.35);
        color: #fff;
    }

    .muted { opacity: .7; font-size: .92rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

YT_PATTERNS = [
    r"(?:youtube\.com/watch\?(?:.*&)?v=)([A-Za-z0-9_-]{11})",
    r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
    r"(?:youtube\.com/(?:embed|shorts|live|v)/)([A-Za-z0-9_-]{11})",
]


def extract_video_id(url):
    url = (url or "").strip()
    for pattern in YT_PATTERNS:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url
    return None


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_metadata(video_id):
    try:
        r = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=10,
        )
        if r.status_code == 200:
            d = r.json()
            return {
                "title": d.get("title", "Untitled video"),
                "channel": d.get("author_name", "Unknown channel"),
                "thumbnail": d.get("thumbnail_url", f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"),
            }
    except Exception:
        pass
    return {
        "title": "YouTube video",
        "channel": "Unknown channel",
        "thumbnail": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
    }


def load_api_key():
    if os.getenv("GROQ_API_KEY"):
        return os.getenv("GROQ_API_KEY")
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    if key:
        os.environ["GROQ_API_KEY"] = key
    return key


@st.cache_resource(show_spinner=False)
def build_youtube_agent():
    return Agent(
        name="YouTube Agent",
        model=Groq(id="openai/gpt-oss-120b"),
        tools=[YouTubeTools()],
        add_datetime_to_context=True,
        instructions=dedent("""\
            You are an expert YouTube content analyst with a keen eye for detail! 🎓
            Follow these steps for comprehensive video analysis:
            1. Video Overview
            - Check video length and basic metadata
            - Identify video type (tutorial, review, lecture, etc.)
            - Note the content structure
            2. Timestamp Creation
            - Create precise, meaningful timestamps
            - Focus on major topic transitions
            - Highlight key moments and demonstrations
            - Format: [start_time, end_time, detailed_summary]
            3. Content Organization
            - Group related segments
            - Identify main themes
            - Track topic progression

            Your analysis style:
            - Begin with a video overview
            - Use clear, descriptive segment titles
            - Include relevant emojis for content types:
            📚 Educational
            💻 Technical
            🎮 Gaming
            📱 Tech Review
            🎨 Creative
            - Highlight key learning points
            - Note practical demonstrations
            - Mark important references

            Quality Guidelines:
            - Verify timestamp accuracy
            - Avoid timestamp hallucination
            - Ensure comprehensive coverage
            - Maintain consistent detail level
            - Focus on valuable content markers
        """),
        markdown=True,
    )


def stream_agent(prompt, placeholder):
    agent = build_youtube_agent()
    text = ""
    for chunk in agent.run(prompt, stream=True):
        piece = getattr(chunk, "content", None)
        if isinstance(piece, str) and piece:
            text += piece
            placeholder.markdown(text + "▌")
    placeholder.markdown(text)
    return text


if "result" not in st.session_state:
    st.session_state.result = None
if "chat" not in st.session_state:
    st.session_state.chat = []

st.markdown(
    """
    <div class="hero">
        <h1>🎬 YouTube Analyzer Agent</h1>
        <p>Paste a YouTube link and let the agent break the video into timestamps, themes and key moments.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

url = st.text_input(
    "YouTube link",
    placeholder="https://www.youtube.com/watch?v=...",
    label_visibility="collapsed",
)

analyze = st.button("🚀 Analyze Video")

if analyze:
    video_id = extract_video_id(url)
    if not url.strip():
        st.warning("Please paste a YouTube link first.")
    elif not video_id:
        st.error("That doesn't look like a valid YouTube link. Please check and try again.")
    elif not load_api_key():
        st.error("GROQ_API_KEY is missing. Add it to Streamlit secrets or your .env file.")
    else:
        st.session_state.chat = []
        meta = fetch_metadata(video_id)
        st.session_state.result = {
            "video_id": video_id,
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "meta": meta,
            "analysis": None,
            "error": None,
        }

        c1, c2 = st.columns([1, 1.6])
        with c1:
            st.image(meta["thumbnail"], use_container_width=True)
        with c2:
            st.markdown(
                f"""<div style="padding-top:.2rem">
                <h3 style="margin:0 0 .3rem 0">{meta['title']}</h3>
                <div class="muted">by {meta['channel']}</div></div>""",
                unsafe_allow_html=True,
            )

        st.markdown("#### 📌 Analysis")
        placeholder = st.empty()
        with st.status("🤖 YouTube agent activated...", expanded=True) as status:
            st.write("🔗 Link validated")
            st.write("📝 Agent is reading the video and building timestamps...")
            try:
                analysis = stream_agent(
                    f"Analyze this video: {st.session_state.result['url']}",
                    placeholder,
                )
                st.session_state.result["analysis"] = analysis
                status.update(label="✅ Analysis complete", state="complete", expanded=False)
            except Exception as e:
                st.session_state.result["error"] = f"{type(e).__name__}: {e}"
                status.update(label="Agent failed", state="error")

        if st.session_state.result["error"]:
            st.error(
                "The agent could not finish the analysis. The video may have no captions, be private, "
                "or the API key/model may be invalid.\n\n" + st.session_state.result["error"]
            )
        else:
            st.download_button(
                "⬇️ Download analysis (Markdown)",
                data=st.session_state.result["analysis"],
                file_name=f"analysis_{video_id}.md",
                mime="text/markdown",
            )

elif st.session_state.result and st.session_state.result.get("analysis"):
    res = st.session_state.result
    meta = res["meta"]

    c1, c2 = st.columns([1, 1.6])
    with c1:
        st.image(meta["thumbnail"], use_container_width=True)
    with c2:
        st.markdown(
            f"""<div style="padding-top:.2rem">
            <h3 style="margin:0 0 .3rem 0">{meta['title']}</h3>
            <div class="muted">by {meta['channel']}</div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("#### 📌 Analysis")
    st.markdown(res["analysis"])
    st.download_button(
        "⬇️ Download analysis (Markdown)",
        data=res["analysis"],
        file_name=f"analysis_{res['video_id']}.md",
        mime="text/markdown",
    )

res = st.session_state.result
if res and res.get("analysis") and not res.get("error"):
    st.markdown("---")
    st.markdown("#### 💬 Ask about this video")
    for role, msg in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(msg)

    question = st.chat_input("Ask a follow-up question about this video...")
    if question:
        st.session_state.chat.append(("user", question))
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            box = st.empty()
            try:
                answer = stream_agent(
                    f"Video: {res['url']}\n\nEarlier analysis:\n{res['analysis'][:6000]}\n\n"
                    f"Answer this question about the video, using its transcript. "
                    f"Do not invent timestamps.\n\nQuestion: {question}",
                    box,
                )
            except Exception as e:
                answer = f"Sorry, something went wrong ({type(e).__name__})."
                box.markdown(answer)
        st.session_state.chat.append(("assistant", answer))

st.markdown(
    "<p class='muted' style='text-align:center;margin-top:2.5rem'>Built with Streamlit and Agno · Works on videos that have captions</p>",
    unsafe_allow_html=True,
)