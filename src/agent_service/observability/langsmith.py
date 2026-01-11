# agent_service/observability/langsmith.py
import os

def enable_langsmith():
    if os.getenv("ENABLE_LANGSMITH", "false").lower() != "true":
        return False

    try:
        import langsmith  # noqa
        return True
    except Exception as e:
        print(f"[LangSmith disabled] {e}")
        return False