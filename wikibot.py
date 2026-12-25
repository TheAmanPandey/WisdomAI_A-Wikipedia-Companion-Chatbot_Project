"""WisdomAI - a Wikipedia-grounded conversational chatbot."""
from __future__ import annotations

import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from vector_embeddings import index_topic, retrieve

load_dotenv()

st.set_page_config(
    page_title="WisdomAI - Wikipedia Companion",
    page_icon="📚",
    layout="centered",
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    try:
        GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        GEMINI_API_KEY = ""

MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-3.5-flash-lite")

@st.cache_resource
def get_gemini_client(api_key: str):
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

def generate_answer(question: str, topic: str, history: list[dict], sources: list[dict]) -> str:
    client = get_gemini_client(GEMINI_API_KEY)
    if client is None:
        raise RuntimeError(
            "Gemini API key is missing. Add GEMINI_API_KEY "
            "to your .env file or Streamlit secrets."
        )
    if not sources:
        return "I couldn't find relevant information in the indexed article. Try rephrasing your question."

    context_parts = []
    for i, item in enumerate(sources, start=1):
        context_parts.append(f"[Source {i}]\n{item['text']}")
    context = "\n\n".join(context_parts)

    # Format recent history + current question into a prompt
    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}"
        for m in history[-6:]
        if m["role"] in ("user", "assistant")
    )

    prompt = (
        f"Selected Wikipedia article: {topic}\n\n"
        f"Recent conversation:\n{history_text}\n\n"
        f"Retrieved context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question based only on the retrieved context."
    )

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are WisdomAI, a careful Wikipedia companion. "
                "Answer using only the supplied Wikipedia context. "
                "If the context does not contain the answer, say so clearly. "
                "Do not invent facts. Be clear and concise."
            ),
            temperature=0.2,
            max_output_tokens=700,
        ),
    )
    return response.text.strip()

def reset_chat():
    st.session_state.messages = []
    st.session_state.topic_title = None
    st.session_state.topic_url = None
    st.session_state.topic_loaded = False

st.title("WisdomAI 📚")
st.caption("Your conversational companion for exploring Wikipedia.")

with st.sidebar:
    st.header("Explore a topic")
    topic_input = st.text_input(
        "Wikipedia topic",
        placeholder="e.g. Machine learning",
        key="topic_input",
    )
    load_clicked = st.button("Load Wikipedia article", use_container_width=True)
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown(
        "Enter a topic and load its Wikipedia article. "
        "Then ask questions grounded in the retrieved article content."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []
if "topic_title" not in st.session_state:
    st.session_state.topic_title = None
if "topic_url" not in st.session_state:
    st.session_state.topic_url = None
if "topic_loaded" not in st.session_state:
    st.session_state.topic_loaded = False

if load_clicked:
    if not topic_input.strip():
        st.sidebar.warning("Enter a topic first.")
    else:
        with st.spinner("Searching Wikipedia and indexing the article..."):
            try:
                result = index_topic(topic_input.strip())
                st.session_state.topic_title = result["title"]
                st.session_state.topic_url = result["url"]
                st.session_state.topic_loaded = True
                st.session_state.messages = []
                st.success(
                    f"Loaded **{result['title']}** ({result['chunks']} text chunks)."
                )
            except Exception as exc:
                st.error(f"Could not load the article: {exc}")

if st.session_state.topic_loaded:
    st.info(f"Current article: **{st.session_state.topic_title}**")
    st.markdown(f"[Open Wikipedia article]({st.session_state.topic_url})")
else:
    st.markdown(
        "👈 Choose a Wikipedia topic in the sidebar and select **Load Wikipedia article**."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if st.session_state.topic_loaded:
    question = st.chat_input("Ask a question about this article...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Finding relevant passages and generating an answer..."):
                try:
                    retrieved = retrieve(
                        question,
                        st.session_state.topic_title,
                        k=4,
                    )
                    answer = generate_answer(
                        question,
                        st.session_state.topic_title,
                        st.session_state.messages[:-1],
                        retrieved,
                    )
                    st.markdown(answer)

                    if retrieved:
                        with st.expander("Sources used"):
                            seen = set()
                            for item in retrieved:
                                meta = item["metadata"]
                                url = meta.get("url", st.session_state.topic_url)
                                if url not in seen:
                                    st.markdown(f"- [{meta.get('title', 'Wikipedia article')}]({url})")
                                    seen.add(url)
                except Exception as exc:
                    answer = f"Sorry, I couldn't generate an answer. Details: {exc}"
                    st.error(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
