# agent_service/mas/models.py
from functools import lru_cache
import os

@lru_cache
def get_models():
    from langchain.chat_models import init_chat_model

    return {
        "control": init_chat_model(
            "groq:llama-3.1-8b-instant",
            temperature=0,
        ),
        "research": init_chat_model(
            "groq:llama-3.3-70b-versatile",
            temperature=0.2,
        ),
        "writing": init_chat_model(
            "groq:openai/gpt-oss-120b",
            temperature=0.3,
        ),
    }