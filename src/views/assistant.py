"""AI analyst chat page."""

from __future__ import annotations

import streamlit as st

import ui
from chatbot import OilMarketChatbot
from config import MAX_CHAT_CHARS
from core import chat_context, get_context

SUGGESTIONS = {
    "Current price": "What's the current oil price?",
    "30-day forecast": "Where will crude be in 30 days?",
    "Geopolitical risk": "What's the geopolitical risk right now?",
    "India impact": "How does this affect petrol prices in India?",
    "Latest news": "Summarise the latest headlines",
    "Model accuracy": "How accurate are the forecasts?",
}


def _queue_suggestion():
    choice = st.session_state.get("chat_suggestion")
    if choice:
        st.session_state.pending_question = SUGGESTIONS[choice]
    st.session_state.chat_suggestion = None


def _clear():
    st.session_state.pop("chat", None)


def _md(text):
    # Streamlit renders $...$ as LaTeX; escape dollars so prices display literally.
    return text.replace("$", "\\$")


def render():
    ctx = get_context()
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = OilMarketChatbot(nlp_scorer=ctx.nlp)
    bot: OilMarketChatbot = st.session_state.chatbot
    bot.update_context(**chat_context(ctx))
    if "chat" not in st.session_state:
        st.session_state.chat = [{"role": "assistant", "content": bot.respond("hello")}]

    mode = ui.pill("Gemini connected", "live") if bot.mode == "Gemini" else ui.pill("Built-in analyst", "accent")
    ui.page_header("Intelligence", "AI analyst",
                   "Ask about prices, risk or India - or paste a headline to have it scored.", pills=[mode])

    top_l, top_r = st.columns([5, 1], vertical_alignment="center")
    top_l.pills("Suggestions", list(SUGGESTIONS), key="chat_suggestion", on_change=_queue_suggestion,
                label_visibility="collapsed")
    top_r.button("Clear", icon=":material/delete_sweep:", use_container_width=True, on_click=_clear)

    question = st.chat_input("Ask about prices, forecasts, risk or India…", max_chars=MAX_CHAT_CHARS)
    question = question or st.session_state.pop("pending_question", None)
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.spinner("Analysing…"):
            st.session_state.chat.append({"role": "assistant", "content": bot.respond(question)})

    for msg in st.session_state.chat:
        avatar = ":material/person:" if msg["role"] == "user" else ":material/insights:"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(_md(msg["content"]))
