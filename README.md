# Agentic MAS Service (MVP)

Production-leaning, queue-backed multi-agent system for research-and-writing tasks. The service exposes a FastAPI API, routes requests through an intent gate, and executes long-running workflows in Celery workers using a LangGraph-based MAS.

## Why this project
I built this as a showcase of how I design **deterministic execution** around **probabilistic reasoning**. The goal is a reliable, observable system where LLMs decide *what* to do, but infrastructure decides *when* and *how* it runs.

## Highlights
- Intent gate separates chat vs. clarification vs. task workflows
- Queue-based execution with Redis + Celery for backpressure and safety
- LangGraph MAS with explicit routing, progress checks, and bounded loops
- Tool execution isolated in a Tool Node (no direct tool calls by LLMs)
- JSON-first outputs for reliable parsing and downstream automation

## Architecture
```
Client
  ↓
FastAPI (intent gate)
  ↓
Redis (task queue)
  ↓
Celery workers
  ↓
LangGraph MAS
  ↓
LLMs / tools / data
```

## Tech stack
- FastAPI, Pydantic
- Celery + Redis
- LangGraph + LangChain
- Groq models (configurable)
- Optional LangSmith tracing

## API
Base URL: `http://localhost:8000/api`

- `POST /chat`
  - Body: `{ "message": "..." }`
  - Returns: mode (`chat` | `clarify` | `task`), response or request_id
- `GET /status/{request_id}`
  - Returns: status + optional summary

Example:
```bash
curl -X POST http://localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Analyze the automotive AI market and summarize"}'

curl http://localhost:8000/api/status/<request_id>
```

## Running locally (Docker)
```bash
docker compose up --build
```

Services:
- API: `http://localhost:8000`
- Redis: `localhost:6379`

## Running locally (non-Docker)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1
python -m uvicorn agent_service.web.app:app --reload

# Terminal 2
python -m celery -A agent_service.queue.celery_app worker --loglevel=info
```

## Configuration
Environment variables (examples):
- `REDIS_URL`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND`
- `CELERY_TASK_QUEUE`
- `TASK_SOFT_TIME_LIMIT`, `TASK_HARD_TIME_LIMIT`
- `LOG_LEVEL`
- `GROQ_API_KEY`
- `ENABLE_LANGSMITH`, `LANGSMITH_API_KEY`

## Workflow design notes
- Intent gate prevents unnecessary workflow execution
- Task router enforces deterministic progress checks
- Tool calls are validated and executed in a separate node
- Retries and time limits guard against runaway tasks

## Roadmap (short)
- Add richer test coverage for routing and tool execution
- Add better structured output schemas per task type
- Add metrics and tracing dashboards

## License
MIT
