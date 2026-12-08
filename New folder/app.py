# app.py
# Interview Prep AI — single-page Streamlit application
# Uses the OpenAI Responses API (openai >= 1.40.0)

import streamlit as st
from openai import OpenAI
from prompts import (
    COACH_SYSTEM_PROMPT,
    JD_ANALYSIS_SYSTEM_PROMPT,
    PERSONALITY_SYSTEM_PROMPT,
    build_question_prompt,
    build_answer_eval_prompt,
    build_jd_prompt,
    build_coding_prompt,
    build_personality_prompt,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Interview Prep AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── OpenAI client ──────────────────────────────────────────────────────────────
# Key is stored in .streamlit/secrets.toml or as an env var.
# Falls back to letting the SDK read OPENAI_API_KEY from the environment.
MODEL = "gpt-4o"


# ── Helper: stream a response ──────────────────────────────────────────────────
def get_openai_client() -> OpenAI:
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except Exception:
        api_key = None

    if not api_key:
        raise RuntimeError(
            "OpenAI API key is missing. Add OPENAI_API_KEY to "
            ".streamlit/secrets.toml or set it as an environment variable."
        )
    return OpenAI(api_key=api_key)


def stream_response(system_prompt: str, user_message: str) -> str:
    """
    Calls the OpenAI Responses API with streaming and writes the output
    token-by-token into a Streamlit st.write_stream placeholder.
    Returns the full accumulated text.
    """
    try:
        client = get_openai_client()
        with client.responses.stream(
            model=MODEL,
            instructions=system_prompt,
            input=user_message,
        ) as stream:
            def response_chunks():
                for event in stream:
                    if getattr(event, "type", None) == "response.output_text.delta":
                        delta = getattr(event, "delta", "")
                        if delta:
                            yield delta

            full_text = st.write_stream(response_chunks())
        return full_text or ""
    except Exception as exc:
        st.error(f"Unable to generate a response: {exc}")
        return ""


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎯 Interview Prep AI")
    st.caption("Your personal AI interview coach")

    st.markdown("---")
    mode = st.radio(
        "Choose a mode",
        options=[
            "📋 Question Bank",
            "✅ Answer Evaluator",
            "📄 JD Analyser",
            "💻 Coding Practice",
            "🧠 Personality & SJT",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown(
        "**How it works**\n\n"
        "1. Pick a mode.\n"
        "2. Fill in the fields.\n"
        "3. Press **Go** — the AI streams its response live.\n\n"
        "Responses are not saved between sessions."
    )
    st.markdown("---")
    st.caption("Powered by OpenAI · Built with Streamlit")


# ── Mode 1: Question Bank ──────────────────────────────────────────────────────
if mode == "📋 Question Bank":
    st.header("📋 Question Bank")
    st.write(
        "Generate a custom set of interview questions for any role, level, and category."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        role = st.text_input("Job title / role", placeholder="e.g. Senior Data Scientist")
    with col2:
        level = st.selectbox("Seniority", ["Junior", "Mid", "Senior", "Lead", "Principal", "Director"])
    with col3:
        q_type = st.selectbox(
            "Question type",
            [
                "Behavioural (STAR)",
                "Technical",
                "Situational",
                "Leadership & strategy",
                "Culture-fit",
                "Mixed",
            ],
        )

    num_q = st.slider("Number of questions", min_value=3, max_value=15, value=5)

    if st.button("Generate Questions ✨", type="primary", disabled=not role.strip()):
        st.markdown("---")
        st.subheader(f"{num_q} {q_type} questions for a {level} {role}")
        prompt = build_question_prompt(role, level, q_type, num_q)
        with st.spinner("Generating…"):
            stream_response(COACH_SYSTEM_PROMPT, prompt)


# ── Mode 2: Answer Evaluator ───────────────────────────────────────────────────
elif mode == "✅ Answer Evaluator":
    st.header("✅ Answer Evaluator")
    st.write(
        "Type your answer to any interview question and get honest, scored feedback "
        "plus a model rewrite."
    )

    col1, col2 = st.columns(2)
    with col1:
        role_eval = st.text_input("Role you are applying for", placeholder="e.g. Product Manager")
    with col2:
        level_eval = st.selectbox(
            "Seniority", ["Junior", "Mid", "Senior", "Lead", "Principal", "Director"],
            key="eval_level",
        )

    question_input = st.text_area(
        "The interview question",
        placeholder="e.g. Tell me about a time you had to influence without authority.",
        height=80,
    )
    answer_input = st.text_area(
        "Your answer",
        placeholder="Write your answer here — the more detail the better.",
        height=200,
    )

    can_go = role_eval.strip() and question_input.strip() and answer_input.strip()

    if st.button("Evaluate My Answer 🔍", type="primary", disabled=not can_go):
        st.markdown("---")
        st.subheader("Coach Feedback")
        prompt = build_answer_eval_prompt(role_eval, level_eval, question_input, answer_input)
        with st.spinner("Evaluating…"):
            stream_response(COACH_SYSTEM_PROMPT, prompt)


# ── Mode 3: JD Analyser ────────────────────────────────────────────────────────
elif mode == "📄 JD Analyser":
    st.header("📄 Job Description Analyser")
    st.write(
        "Paste a job description and get a full interview strategy: key skills, "
        "likely questions, what to ask them, and any red flags."
    )

    jd_text = st.text_area(
        "Paste the full job description here",
        placeholder="Copy the entire job posting — the more complete, the better the analysis.",
        height=350,
    )

    if st.button("Analyse JD 📊", type="primary", disabled=not jd_text.strip()):
        st.markdown("---")
        st.subheader("Interview Strategy")
        prompt = build_jd_prompt(jd_text)
        with st.spinner("Analysing…"):
            stream_response(JD_ANALYSIS_SYSTEM_PROMPT, prompt)


# ── Mode 4: Coding Practice ───────────────────────────────────────────────────
elif mode == "💻 Coding Practice":
    st.header("💻 Coding Interview Practice")
    st.write(
        "Get a real coding problem with hints, the optimal solution, complexity "
        "analysis, and the follow-up question the interviewer will ask."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        language = st.selectbox(
            "Language",
            ["Python", "JavaScript", "TypeScript", "Java", "C++", "Go", "Rust", "SQL"],
        )
    with col2:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    with col3:
        topic = st.selectbox(
            "Topic",
            [
                "Arrays & Hashing",
                "Two Pointers",
                "Sliding Window",
                "Linked Lists",
                "Trees & BST",
                "Graphs & BFS/DFS",
                "Dynamic Programming",
                "Recursion & Backtracking",
                "Sorting & Searching",
                "System Design (conceptual)",
                "SQL Queries",
                "Bit Manipulation",
            ],
        )

    if st.button("Give Me a Problem 💡", type="primary"):
        st.markdown("---")
        st.subheader(f"{difficulty} {topic} in {language}")
        prompt = build_coding_prompt(language, difficulty, topic)
        with st.spinner("Loading problem…"):
            stream_response(COACH_SYSTEM_PROMPT, prompt)


# ── Mode 5: Personality & SJT ─────────────────────────────────────────────────
elif mode == "🧠 Personality & SJT":
    st.header("🧠 Personality Tests & Situational Judgement")
    st.write(
        "Paste any personality question, strength-based question, or SJT scenario "
        "to understand what it measures and how to answer it well."
    )

    # Pre-loaded example questions for quick start
    examples = {
        "(choose an example or type your own)": "",
        "Strength: What do people most often come to you for help with?": "What do people most often come to you for help with?",
        "Personality: Describe a time you failed. What did you learn?": "Describe a time you failed. What did you learn?",
        "SJT: Your manager asks you to deliver a report by Friday. It's Wednesday and you've just discovered the data source has errors. What do you do?": "Your manager asks you to deliver a report by Friday. It's Wednesday and you've just discovered the data source has errors. What do you do?",
        "Trait: How do you handle working with people you find difficult?": "How do you handle working with people you find difficult?",
        "Motivation: Why do you want to work here specifically?": "Why do you want to work here specifically?",
    }

    example_choice = st.selectbox("Quick-start examples", list(examples.keys()))
    prefilled = examples[example_choice]

    personality_q = st.text_area(
        "Your question or scenario",
        value=prefilled,
        placeholder="Paste any personality, strengths-based, or SJT question here.",
        height=120,
    )

    if st.button("Coach Me 🎓", type="primary", disabled=not personality_q.strip()):
        st.markdown("---")
        st.subheader("Coaching Breakdown")
        prompt = build_personality_prompt(personality_q)
        with st.spinner("Thinking…"):
            stream_response(PERSONALITY_SYSTEM_PROMPT, prompt)