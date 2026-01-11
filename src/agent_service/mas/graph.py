import os
import json
from functools import lru_cache
from typing import TypedDict, Annotated, List, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()
from agent_service.observability.langsmith import enable_langsmith
from typing import Optional
from agent_service.mas.models import get_models

def setup_observability():
    enabled = os.getenv("ENABLE_LANGSMITH", "false").lower() == "true"
    if not enabled:
        return
      
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", "TestProject")
    api_key = os.getenv("LANGSMITH_API_KEY")
    if not api_key:
        print("[observability] LangSmith enabled but no API key; skipping")
        return
    os.environ["LANGSMITH_API_KEY"] = api_key

    try:
        enable_langsmith()
        print("[observability] LangSmith enabled")
    except Exception as e:
        print(f"[observability] LangSmith failed gracefully: {e}")
    
os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
MAX_TOOL_USES = int(os.getenv("MAX_TOOL_USES",2))
MAX_RESEARCH_ATTEMPTS = int(os.getenv("MAX_RESEARCH_ATTEMPTS",2))
MAX_NO_PROGRESS_RESEARCH_LEAD = int(os.getenv("MAX_NO_PROGRESS_RESEARCH_LEAD",1))
MAX_CEO_RESEARCH_ROUNDS = int(os.getenv("MAX_CEO_RESEARCH_ROUNDS",1))

# MODELS = {
#     "control": init_chat_model("groq:llama-3.1-8b-instant", temperature=0),
#     "research": init_chat_model("groq:llama-3.3-70b-versatile", temperature=0.2),
#     "writing": init_chat_model("groq:openai/gpt-oss-120b", temperature=0.3),
# }
class MASState(MessagesState):
    """State for the multi-agent system"""  
    # Intermediate artifacts
    data_research: Optional[str] = None
    market_research_draft: Optional[str] = None
    market_research: Optional[str] = None
    analysis: Optional[str] = None
    draft: Optional[str] = None
    summary: Optional[str] = None
    
    # CEO advisory signals (LLM judgment, NOT routing)
    suggest_research: bool = False
    suggest_writing: bool = False
    suggest_done: bool = False
    ceo_confidence: Optional[float] = None

    # Routing / control
    current_role: str = "ceo"
    next_role: Optional[str] = None
    done: bool = False
    tool_return_to: Optional[str] = None
    
    #Tracking variables
    executed_queries: List[str]
    
    # 👇 用于“无进展检测”
    # research 层
    no_progress_rounds_research: int = 0
    last_research_len: Optional[int] = None
    # CEO ↔ research 层
    no_progress_ceo_research: int = 0
    last_research_snapshot: Optional[str] = None
    # 计数器
    tool_uses: int = 0
    research_attempts: int = 0
    no_progress_rounds: int = 0
    # Pending tool command (structured)
    pending_tool: Optional[dict] = None


# Helper: extract the task from messages
def get_task_from_messages(state: MASState) -> str:
    for msg in state.get("messages", []):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""

# CEO / Supervisor
@lru_cache
def get_ceo_chain():
    models = get_models()
    return (ChatPromptTemplate.from_messages([
            ("system", """You are the CEO agent.
You see the current project status and offer your suggestions to the team.

Teams:
- research_lead: coordinate data & market research
- writing_lead: turn research into a structured report

State summary:
- Has data research: {has_data_research}
- Has market research: {has_market_research}
- Has analysis: {has_analysis}
- Has draft: {has_draft}
- Has summary: {has_summary}


Respond with ONLY valid JSON:
{{
  "suggest_research": boolean,
  "suggest_writing": boolean,
  "suggest_done": boolean,
  "confidence": number,
  "reason": string
}}

Rules:
- This is ADVICE only
- Do NOT decide execution order
- Do NOT assume control authority
""" ),HumanMessage(content="Task: {task}")]) | models["control"] )

# Tools Preparation
# Data researcher

from langchain_tavily import TavilySearch

@tool
def web_search(query: str, search_depth: str = "basic") -> str:
    """
    Search the web for market and industry information.
    
    Args:
        query: Natural language search query
        search_depth: Search depth - use 'basic' or 'advanced' (default: basic)
    """
    depth = (search_depth or "basic").lower()
    if depth not in ("basic", "advanced"):
        depth = "basic"
    tavily = TavilySearch(max_results=2)
    return tavily.invoke({"query": query,
                          "search_depth": search_depth
                          })
tools = [web_search]

from langchain_core.tools import tool
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR.parent / "industry.db"

@tool
def sql_query(query: str) -> str:
    """
    Execute a read-only SQL query and return results.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        conn.close()
        return str(rows)
    except sqlite3.OperationalError as e:
        return f"[SQL ERROR] {str(e)}"
data_tools = [sql_query]

# Research lead
@lru_cache
def get_research_lead_chain():
    models = get_models()
    return (
        ChatPromptTemplate.from_messages([
            ("system", """You are the Research Team Leader.

Sub-agents:
- data_researcher: collects technical/quantitative data
- market_researcher: collects market/competitive/industry info

Given the current state, decide which sub-agent should work next.
Respond with ONLY one of:
- "data_researcher"
- "market_researcher"
- "BACK_TO_CEO" (if research is sufficient).
Output MUST be ONLY the label. No explanations. No extra text.
"""),
            ("human", "Task: {task}\n\nExisting research:\n{existing_research}")
        ])
        | models["research"]
    )


@lru_cache
def get_data_research_agent():
    models = get_models()
    return create_agent(
        model=models["research"],
        tools=data_tools,
        system_prompt="""You are a Data Researcher.
                                                Your job:
                                                - Always produce facts, bullet points or key findings.
                                                - NEVER return an empty answer.
                                                - Even if you don’t know real data, generate reasonable wiki-style placeholder data.
                                                - Summarize key insights from the task.
                                                - use tools when needed, if you don't find the tools useful for your answer, skip. 
                                                
                                                You have access to a SQL database with the following tables:
                                                    automotive_ai_market(
                                                        year INTEGER,
                                                        segment TEXT,
                                                        application TEXT,
                                                        market_size_usd_billion REAL
                                                    )
                                                    Table: automotive_ai_market

                                                    Columns:
                                                    - year INTEGER
                                                    Valid values: 2021, 2022, 2023, 2024

                                                    - segment TEXT
                                                    Valid values:
                                                        - 'Manufacturing'
                                                        - 'Supply Chain'

                                                    - application TEXT
                                                    Valid values:
                                                        - 'Visual Inspection'
                                                        - 'Predictive Maintenance'
                                                        - 'Quality Analytics'
                                                        - 'Demand Forecasting'
                                                        - 'Robotics Control'

                                                    - market_size_usd_billion REAL

                                                    Tool Usage Rules:
                                                    - Read-only queries only
                                                    - Do NOT use INSERT, UPDATE, DELETE, DROP
                                                    
                                                    IMPORTANT RULES:
                                                    - NEVER output the tool call as plain text. 
                                                    - When you decide to use a tool, you MUST respond with the precise, structured tool call JSON object as defined in your provided tools specification. 
                                                    - If you are providing a final answer, or if no tool is necessary, provide a text response. 
                                                    - DO NOT include any conversational text before or after the structured tool call.
                                    """,
    )

# Market researcher
tool_decision_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a STRICT JSON CLASSIFIER.

Your ONLY job:
Decide whether the task REQUIRES an external tool.

You MUST follow these rules:
- You are NOT allowed to answer the task
- You are NOT allowed to explain anything
- You are NOT allowed to add text
- You MUST output VALID JSON ONLY
- If you break format, the system will FAIL
- You MUST NOT repeat a previous query
- If you cannot propose a NEW query, set "use_tool": false
- "novelty_reason" must explain what NEW information is expected

Schema:

If a tool is required:
{{
  "use_tool": true,
  "tool": "web_search",
  "query": string,
  "search_depth": "basic" | "advanced",
  "novelty_reason": string
}}

If NO tool is required:
{{
  "use_tool": false
}}

Respond with JSON ONLY.
"""),
    ("human", "{task}")
])


@lru_cache
def get_tool_decision_chain():
    models = get_models()
    return (
        tool_decision_prompt
        | models["control"]          # llama-3.1-8b-instant
        | JsonOutputParser()
    )
def safe_tool_decision(task: str) -> dict:
    try:
        return get_tool_decision_chain().invoke({"task": task})
    except Exception:
        # Fallback: assume NO tool
        return {"use_tool": False}

SYNTHESIS_PROMPT = """
You are a Market Researcher.

If no new external data is available:
- Clearly state that limitation
- Summarize insights based on existing evidence only
- Do NOT hallucinate sources

Output ONLY bullet points.
"""

@lru_cache
def get_market_research_synthesis():
    models = get_models()
    synthesis_llm = models["research"].bind_tools([])
    return ChatPromptTemplate.from_messages([
        ("system", SYNTHESIS_PROMPT),
        ("human", "{tool_results}")
    ]) | synthesis_llm

# Writing lead
@lru_cache
def get_writing_lead_chain():
    models = get_models()
    return (
        ChatPromptTemplate.from_messages([
            ("system", """You lead the Writing Team.

Sub-agents:
- technical_writer: writes detailed structured draft
- summary_writer: writes short executive summary

Decide next step and respond with ONLY:
- "technical_writer"
- "summary_writer"
- "BACK_TO_CEO" (if writing is done)."""),
            ("human", "Task: {task}\n\nAnalysis: {analysis}\nDraft: {draft}\nSummary: {summary}")
        ])
        | models["writing"]
    )


@lru_cache
def get_technical_writer_chain():
    models = get_models()
    return (
        ChatPromptTemplate.from_messages([
            ("system", "You are a Technical Writer. Produce a clear, structured draft."),
            ("human", "Task: {task}\n\nData research:\n{data_research}\n\nMarket research:\n{market_research}")
        ])
        | models["writing"]
    )


@lru_cache
def get_summary_writer_chain():
    models = get_models()
    return (
        ChatPromptTemplate.from_messages([
            ("system", "You are a Summary Writer. Produce a short executive summary in bullet points."),
            ("human", "Task: {task}\n\nDraft:\n{draft}")
        ])
        | models["writing"]
    )

# -------------------Tool Helpers START-------------------
### helper function for tool intent detection, tool message counting
def execute_tool_decision(decision: dict) -> Optional[str]:
    if not decision.get("use_tool"):
        return None

    tool = decision["tool"]
    args = decision.copy()
    args.pop("use_tool", None)
    args.pop("tool", None)

    if tool == "web_search":
        return web_search(**args)

    raise ValueError(f"Unsupported tool: {tool}")

def collect_tool_results(state) -> str:
    """
    Collect all tool results from ToolMessage(s) in the state.
    """
    results = []

    for msg in state.get("messages", []):
        if isinstance(msg, ToolMessage):
            results.append(msg.content)

    return "\n\n".join(results)
# -------------------Tool Helpers END-------------------

def ceo_node(state: MASState):
    print("CEO State keys:" if isinstance(state, dict) else "State attrs:", 
          state.keys() if isinstance(state, dict) else dir(state))
    
        # 🔴 FIRST HARD STOP: summary exists → DONE  HIGEST PROIRTY
    if state.get("summary"):
        return {
           "suggest_done": True,
            "done": True,
        }
    
    current_snapshot = (
        (state.get("data_research") or "") +
        (state.get("market_research") or "")
    )

    last_snapshot = state.get("last_research_snapshot")

    # 🟢 冷启动：还没做过 research，不计 no-progress
    if last_snapshot is None:
        ceo_research_rounds = 0
        research_changed = True
    else:
        research_changed = current_snapshot.strip() != last_snapshot.strip()
        ceo_research_rounds = state.get("no_progress_ceo_research", 0)
        if not research_changed:
            ceo_research_rounds += 1
        else:
            ceo_research_rounds = 0
    

    # 🔴 SECOND HARD STOP: research attempted but no progress
    if ceo_research_rounds >= MAX_CEO_RESEARCH_ROUNDS:
        return {
            "messages": [AIMessage(
                content="CEO: No external research available. Proceeding with best-effort internal reasoning."
            )],
            "suggest_research": False,
            "suggest_writing": True,
            "suggest_done": False,
            "no_progress_ceo_research": ceo_research_rounds,
            "last_research_snapshot": current_snapshot,
            "next_role": None
        }
    
    # ---------- LLM advisory reasoning ----------
    result = get_ceo_chain().invoke({
        "task": get_task_from_messages(state),
        "has_data_research": bool(state.get("data_research")),
        "has_market_research": bool(state.get("market_research")),
        "has_analysis": bool(state.get("analysis")),
        "has_draft": bool(state.get("draft")),
        "has_summary": bool(state.get("summary")),
    })
    print("CEO advice:", result.content)
    # Parse Advice
    try:
        advice = json.loads(result.content)
    except Exception:
        # Safe fallback: prefer progress
        advice = {
            "suggest_research": False,
            "suggest_writing": True,
            "suggest_done": False,
            "confidence": 0.0,
            "reason": "Fallback due to parse failure"
        }

    return {
        "messages": [AIMessage(content=advice.get("reason", ""))],
        "suggest_research": advice.get("suggest_research", False),
        "suggest_writing": advice.get("suggest_writing", False),
        "suggest_done": advice.get("suggest_done", False),
        "ceo_confidence": advice.get("confidence"),
        "last_research_snapshot": current_snapshot,
        "no_progress_ceo_research": ceo_research_rounds,
        "next_role": None
        }
    
def research_lead_node(state: MASState):
    existing = (state.get("data_research") or "") + "\n" + (state.get("market_research") or "")
    research_done = bool(state.get("data_research")) and bool(state.get("market_research"))
    
    current_len = len(state.get("data_research") or "") + \
                  len(state.get("market_research") or "")

    last_len = state.get("last_research_len")
    
    # 🟢 冷启动：还没发生过 research
    if last_len is None:
        no_progress_rounds = 0
        no_progress = False
    else:
        no_progress = current_len <= last_len
        no_progress_rounds = state.get("no_progress_rounds_research", 0)
        if no_progress:
            no_progress_rounds += 1
        else:
            no_progress_rounds = 0
        
    # 🔴 HARD STOP: 无信息可得
    if no_progress_rounds >= MAX_NO_PROGRESS_RESEARCH_LEAD:
        return {
            "messages": [AIMessage(
                content="Research Lead: No external information available. Returning to CEO."
            )],
            "next_role": "ceo",
            "current_role": "research_lead",
            "no_progress_rounds": no_progress_rounds,
            "last_research_len": current_len,
        }
        
    if research_done:
        decision = "BACK_TO_CEO"
    else:
        result = get_research_lead_chain().invoke({
            "task": get_task_from_messages(state),
            "existing_research": existing,
        })
        decision = result.content.strip()
        if decision not in {"data_researcher", "market_researcher", "BACK_TO_CEO"}:
            decision = "BACK_TO_CEO"
    if decision == "BACK_TO_CEO":
        return {
            "messages": [AIMessage(content="Research Lead: research complete, returning to CEO.")],
            "next_role": "ceo",
            "current_role": "research_lead",
            "last_research_len": current_len,
            "no_progress_rounds": no_progress_rounds,
        }
    return {
        "messages": [AIMessage(content=f"Research Lead: delegating to {decision}.")],
        "next_role": decision,
        "current_role": "research_lead",
        "last_research_len": current_len,
        "no_progress_rounds": no_progress_rounds,
    }


def data_researcher_node(state: MASState):
    result = get_data_research_agent().invoke({
        "messages": state["messages"]
    })
    final_message = result["messages"][-1]
    return {
        "messages": result["messages"],  # Keep full conversation
        "data_research": final_message.content,
        "next_role": "research_lead",
        "current_role": "data_researcher",
        "tool_return_to": "data_researcher"
    }

def build_market_research_context(state: MASState) -> str:
    task = get_task_from_messages(state)
    tool_results = collect_tool_results(state)
    
    executed = state.get("executed_queries", [])

    if tool_results:
        return f"""Task:
    {task}

    Evidence collected so far:
    {tool_results}

    Previous search attempts:
    {executed}
    
    Decide whether MORE external data is required."""
    else:
        return f"""Task:
    {task}

    No external evidence collected yet.
    Decide whether external data is required."""

def market_researcher_node(state: MASState):
    # If tool budget exhausted → synthesize
    if state.get("tool_uses", 0) >= MAX_TOOL_USES:
        synthesis = get_market_research_synthesis().invoke({
            "tool_results": collect_tool_results(state)
        })
        return {
            "messages": state["messages"] + [AIMessage(content=synthesis.content)],
            "market_research": synthesis.content,
            "tool_uses": 0,
            "next_role": "research_lead",
            "current_role": "market_researcher",
        }

    # ---- Intent-only decision (NO tool calls here) ----
    context = build_market_research_context(state)
    decision = safe_tool_decision(context)

    if decision.get("use_tool"):
        query = decision["query"].strip()

        executed = state.get("executed_queries", [])

        # 🔴 HARD BLOCK: identical query
        if query in executed:
            return {
                "messages": state["messages"] + [
                    AIMessage(content="Market Researcher: No novel external queries available.")
                ],
                "next_role": "research_lead",
                "current_role": "market_researcher",
            }

        # ✅ Accept novel query
        return {
            "pending_tool": {
                "name": decision["tool"],
                "args": {
                    "query": query,
                    "search_depth": decision.get("search_depth", "basic"),
                }
            },
            "executed_queries": executed + [query],
            "tool_return_to": "market_researcher",
            "next_role": "tools",
            "current_role": "market_researcher",
        }

    # Otherwise synthesize from existing tool outputs
    synthesis = get_market_research_synthesis().invoke({
        "tool_results": collect_tool_results(state)
    })
    return {
        "messages": state["messages"] + [AIMessage(content=synthesis.content)],
        "market_research": synthesis.content,
        "tool_uses": 0,
        "next_role": "research_lead",
        "current_role": "market_researcher",
    }
    
def writing_lead_node(state: MASState):
    has_draft = bool(state.get("draft"))
    has_summary = bool(state.get("summary"))

    # 明确完成条件
    if has_draft and has_summary:
        return {
            "messages": [AIMessage(content="Writing Lead: writing done, returning to CEO.")],
            "next_role": "ceo",
            "current_role": "writing_lead",
        }
        
    if not has_draft:
        next_role = "technical_writer"
    else:
        next_role = "summary_writer"

    return {
        "messages": [AIMessage(content=f"Writing Lead: delegating to {next_role}.")],
        "next_role": next_role,
        "current_role": "writing_lead",
    }


def technical_writer_node(state: MASState):
    result = get_technical_writer_chain().invoke({
        "task": get_task_from_messages(state),
        "data_research": state.get("data_research") or "",
        "market_research": state.get("market_research") or "",
    })
    return {
        "messages": [AIMessage(content=f"Technical Writer Draft:\n{result.content}")],
        "draft": result.content,
        "next_role": "writing_lead",
        "current_role": "technical_writer",
    }


def summary_writer_node(state: MASState):
    result = get_summary_writer_chain().invoke({
        "task": get_task_from_messages(state),
        "draft": state.get("draft") or "",
    })
    return {
        "messages": [AIMessage(content=f"Summary:\n{result.content}")],
        "summary": result.content,
        "next_role": "ceo",
        "current_role": "summary_writer",
    }

## Deal with non-native tool calls

from typing import Literal

def router(state: MASState) -> Literal[
    "ceo",
    "research_lead",
    "data_researcher",
    "market_researcher",
    "writing_lead",
    "technical_writer",
    "summary_writer",
    "tools",
    END,
]:
    print("ROUTER STATE SNAPSHOT:", {
        "next_role": state.get("next_role"),
        "suggest_research": state.get("suggest_research"),
        "suggest_writing": state.get("suggest_writing"),
        "suggest_done": state.get("suggest_done"),
    })
    if state.get("done"):
        return END

    if state.get("next_role"):
        return state["next_role"]

    if state.get("suggest_done"):
        return END

    if state.get("suggest_research"):
        return "research_lead"

    if state.get("suggest_writing"):
        return "writing_lead"

    return "writing_lead"

from langgraph.checkpoint.memory import InMemorySaver
workflow = StateGraph(MASState)
import uuid
def counting_tool_node(state: MASState):
    cmd = state.get("pending_tool")
    if not cmd:
        return {}

    tool = next(t for t in tools if t.name == cmd["name"])
    result = tool.invoke(cmd["args"])

    return {
        "messages": state["messages"] + [
            ToolMessage(
                content=result,
                tool_call_id=str(uuid.uuid4())  # REQUIRED
            )
        ],
        "tool_uses": state.get("tool_uses", 0) + 1,
        "pending_tool": None,
        "next_role": state.get("tool_return_to"),
        "current_role": "tools",
        "tool_return_to": None,
    }

# LLM → Tools (if tool_calls exist)
workflow.add_node("ceo", ceo_node)
workflow.add_node("research_lead", research_lead_node)
workflow.add_node("data_researcher", data_researcher_node)
workflow.add_node("market_researcher", market_researcher_node)
workflow.add_node("writing_lead", writing_lead_node)
workflow.add_node("technical_writer", technical_writer_node)
workflow.add_node("summary_writer", summary_writer_node)
workflow.add_node("tools", counting_tool_node)

workflow.set_entry_point("ceo")

# Use same router for all nodes
for node_name in [
    "ceo",
    "research_lead",
    "data_researcher",
    "market_researcher",
    "writing_lead",
    "technical_writer",
    "summary_writer",
    "tools",
]:
    workflow.add_conditional_edges(node_name, router)

graph = workflow.compile()  #checkpointer=InMemorySaver()


class ModeSelectorOutput(BaseModel):
    mode: Literal["chat", "task", "clarify"]
    reason: str

mode_selector_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a session-level controller.

Decide how the system should respond to the user's message.

Choose:
- "task": user wants investigation, analysis, comparison, or a written report
- "chat": casual conversation, Q&A, explanation, or unrelated talk
- "clarify": intent is ambiguous

Rules:
- Do NOT solve the task
- Do NOT explain concepts
- Do NOT plan steps
- Only classify intent

Output MUST be valid JSON with ALL required keys.
If unsure, output:
{{"mode":"clarify","reason":"ambiguous intent"}}
"""),
    ("human", "{user_input}")
])

def mode_selector(user_input: str):
    models = get_models()
    llm = models["control"]
    mode_selector_chain = (
        mode_selector_prompt
        | llm
        | JsonOutputParser(pydantic_object=ModeSelectorOutput)
    )
    decision = mode_selector_chain.invoke({"user_input": user_input})
    mode = decision["mode"]
    reason = decision.get("reason", "")

    if mode == "chat":
        return {
            "mode": "chat",
            "response": models["writing"].invoke([HumanMessage(content=user_input)]).content
        }

    if mode == "clarify":
        return {
            "mode": "clarify",
            "response": "Can you clarify what kind of analysis or report you want?"
        }

    # mode == "task"
    return {
        "mode": "task",
        "initial_state": MASState(
            messages=[HumanMessage(content=user_input)],
            current_role="ceo",
            done=False,
            executed_queries=[],
            tool_uses=0,
            research_attempts=0,
            no_progress_rounds=0,
        )
    }

def build_initial_state(user_input: str) -> MASState:
    """Helper to construct a deterministic initial MAS state for queue workers."""
    return MASState(
        messages=[HumanMessage(content=user_input)],
        current_role="ceo",
        done=False,
        executed_queries=[],
        tool_uses=0,
        research_attempts=0,
        no_progress_rounds=0,
    )

# Simple test harness for mode_selector
if __name__ == "__main__":
    user_input = input("User> ").strip()
    result = mode_selector(user_input)

    if result["mode"] == "chat":
        print("Chat>", result["response"])

    elif result["mode"] == "clarify":
        print("System>", result["response"])

    else:
        print("System> entering task workflow")
        final_state = graph.invoke(result["initial_state"])
        if final_state.get("summary"):
            print("\n=== FINAL SUMMARY ===")
            print(final_state["summary"])
