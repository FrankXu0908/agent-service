AGENTS.md

Overview

This project implements a production-grade Agentic Multi-Agent System (MAS) for research-and-writing tasks using LangGraph, LLMs, and tooling, exposed through a FastAPI service.

The system is designed to be:
	•	Deterministic where required (routing, execution control)
	•	Flexible where beneficial (LLM reasoning)
	•	Safe under load (queue-based execution)
	•	Extensible (new agents, tools, workflows)

Key principle:

Reasoning is probabilistic; execution is deterministic.

High-Level Architecture

Client (Web / API)
   ↓
FastAPI (Intent Gate + Mode Selector)
   ↓
Redis (Task Queue)
   ↓
Celery Workers
   ↓
LangGraph Workflow (MAS)
   ↓
LLMs / Tools / DBs


Core Components

1. FastAPI (API Layer)

Responsibilities
	•	Accept user input
	•	Perform intent classification
	•	Decide between:
	•	Casual chat
	•	Clarification
	•	Task workflow
	•	Enqueue long-running tasks
	•	Return request_id immediately

Must NOT
	•	Execute LangGraph directly
	•	Call LLMs synchronously
	•	Manage concurrency manually

⸻

2. Mode Selector (Intent Gate)

This is the first task router of the system.

Purpose
	•	Determine whether the user request is:
	•	chat → simple LLM response
	•	clarify → ask follow-up questions
	•	task → run the MAS workflow

Why this exists
	•	Prevents irrelevant inputs from triggering full workflows
	•	Protects infrastructure
	•	Improves UX

Output

{
  "mode": "chat" | "clarify" | "task",
  "confidence": 0.0-1.0,
  "reason": "string"
}

3. Task Workflow Router

Once inside a task workflow, the system switches to a deterministic router.

Responsibilities
	•	Route between:
	•	research_lead
	•	writing_lead
	•	tools
	•	END
	•	Enforce progress checks
	•	Prevent infinite loops

Important
	•	This router may use LLM reasoning
	•	But routing decisions are parsed and validated
	•	The router does not chat with the user

4. LangGraph MAS

The MAS is implemented as a LangGraph state machine.

Agents and Roles

Research Lead  Decide which research is needed
Data Researcher Structured / SQL / internal data
Market Researcher External web / industry data
Writing Lead Decide writing steps
Technical Writer Draft content
Summary Writer Produce final output
Tool Executor Execute tools deterministically

Each agent:
	•	Receives full state
	•	Writes only to its owned fields
	•	Never mutates global routing logic

5. Tools

Tools are never executed by LLMs directly.

Design
	•	LLMs output tool intent only
	•	Tool execution happens in a dedicated Tool Node
	•	Tool results are injected back into state

Why
	•	Prevents malformed tool calls
	•	Enables deduplication
	•	Enables retries
	•	Allows observability

⸻

6. State Management

All execution flows through a shared MASState.


Asynchronous Execution Model

Redis
	•	Message broker
	•	Task buffering
	•	Backpressure handling

Celery
	•	Worker execution
	•	Concurrency control
	•	Retry & timeout logic