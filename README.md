<div align="center">

# LangGraph Agent-Creating Agent

**An agent that writes its own tools, waits for your approval, and reuses them.**

When a request has no matching tool, the agent asks Gemini to write a Python tool for it and puts that tool in a review queue. Once a human approves it, later requests with a similar meaning are routed to the saved tool by embedding search, run in a restricted executor, and cached.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?logo=googlegemini&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

</div>

---

## The problem

A fixed tool set limits what an agent can do, but letting an LLM write and run arbitrary code on every request is slow, expensive and risky. This project sits in between:

- tools are **generated once**, on demand, for requests nothing else can handle;
- a **human approves** each generated tool before it can run;
- approved tools are **found again by meaning** (embeddings), not by exact name;
- results are **cached**, so repeated calls with the same parameters skip execution.

## How it works

```mermaid
flowchart TD
    Q([User query]) --> R[router<br/>embed query, search approved tools]
    R -- "match >= 0.7" --> P[extract_params<br/>LLM fills the tool's parameters]
    R -- "no match" --> G[generate_tool<br/>LLM writes name, description,<br/>code, parameters]
    G --> S[(Save as 'pending'<br/>+ pending_approvals)]
    S --> A([END: awaiting approval])
    P -- "cache hit" --> SUM[summarize<br/>LLM answers the user]
    P -- "cache miss" --> E[execute_tool<br/>SafeExecutor]
    P -- "error" --> X([END])
    E --> L[(Log run, update metrics,<br/>cache result)]
    L --> SUM
    SUM --> END([END: response])
```

The graph is built in `graph.py` with LangGraph's `StateGraph` and a `MemorySaver` checkpointer (one thread per `session_id`).

| Node | What it does |
|------|--------------|
| `router` | Embeds the query with `gemini-embedding-001` and compares it to every **active** tool's description embedding using cosine similarity. The best match at or above `0.7` wins (ties broken by usage count). |
| `extract_params` | Asks the LLM to pull the tool's parameters out of the query as JSON, then checks the result cache with a SHA-256 key of `tool name + sorted params`. |
| `generate_tool` | Asks the LLM for a reusable tool (`name`, `description`, `code`, `parameters`), embeds the description and stores it with status `pending`. The run ends here. |
| `execute_tool` | Runs the tool's code through `SafeExecutor`, logs the run, updates usage / success / failure counts and average runtime, and caches successful results for 24 hours. |
| `summarize` | Turns the raw result into a reply for the user, tagged `(Cached)` when it came from the cache. |

## The approval step

A newly generated tool is never run straight away. It is saved with status `pending` and listed in `pending_approvals`, and `/api/query` returns `pending_approval: true`.

- `GET /api/pending-tools` lists tools waiting for review, including their code.
- `POST /api/approve-tool` with `{"tool_name", "approved", "approved_by"}` sets the tool to `active` (approved) or `rejected`.

Only `active` tools are considered by the router, so after approval you send the query again and it is routed to the new tool.

## Security

`security.py` contains `SafeExecutor`, which checks and runs generated code:

- **AST validation** before running anything:
  - imports are allowed only from `json`, `datetime`, `math`, `re`, `random`, `requests`, `pytz`, `base64`, `hashlib`;
  - any attribute starting with `_` (e.g. `__class__`) is rejected;
  - `async def` and `class` definitions are rejected.
- **Restricted globals**: the code runs with a whitelisted set of built-ins (no `open`, `eval`, `exec` or `compile`) and an `__import__` that only loads the allowed modules.
- Errors are caught and returned as text instead of crashing the server.

Together with human approval this lowers the risk, but it is not an OS-level sandbox: code runs in the server process, and `requests` allows network access. Review generated code before approving it.

## Tech stack

- **LangGraph** for the state graph and checkpointing
- **LangChain Google GenAI** – Gemini chat model and `gemini-embedding-001` embeddings
- **FastAPI** + **Uvicorn** for the API and serving the UI
- **SQLite** tool registry (tools, result cache, execution log, pending approvals)
- **NumPy / SciPy** for cosine similarity
- `requests`, `beautifulsoup4`, `pytz` available for generated tools

## Getting started

### Install

```bash
git clone https://github.com/talha-shahzad/LangGraph---Agent-Creating-Agent.git
cd LangGraph---Agent-Creating-Agent
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Configure

Copy `.env.example` to `.env` and fill in the values. The code reads:

| Variable | Purpose |
|----------|---------|
| `GEMINI_API_KEY` | Google Gemini API key (required) |
| `DATABASE_URL` | SQLite path in the form `sqlite:///toolregistry.db` (this is the default) |
| `MODEL_NAME` | Gemini chat model name (defaults to `gemini-1.5-flash`) |
| `LANGSMITH_TRACING`, `LANGSMITH_ENDPOINT`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Optional LangSmith tracing |

### Run

```bash
python agent.py
```

This starts Uvicorn on port 3000 with auto-reload. Open [http://localhost:3000](http://localhost:3000) for the web UI.

### Helper scripts

| Script | Purpose |
|--------|---------|
| `verify_system.py` | End-to-end check against a separate test database: generate a tool, approve it, reuse it, hit the cache, and confirm `import os` is blocked |
| `migrate_db.py` | Creates or upgrades the registry schema |
| `list_models.py` / `list_embeddings.py` | List Gemini chat and embedding models available to your key |

## Web UI

`frontend.html` is served at `/`. It has:

- a chat box with example queries (time zones, currency conversion, web scraping, Fibonacci…);
- a **Pending Approvals** panel to approve or reject generated tools;
- a **Tools Registry** view with each tool's status, code and usage stats;
- a status panel showing the API state and the model in use.

If you open the file directly from disk, it calls the API at `http://localhost:3000`.

## API

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/query` | `{"query", "session_id"?}` – run the graph |
| `GET` | `/api/pending-tools` | Tools waiting for approval |
| `POST` | `/api/approve-tool` | Approve or reject a tool |
| `GET` | `/api/all-tools` | All tools, ordered by usage |
| `GET` | `/api/get-model` | Name of the configured model |

## Project structure

```
├── agent.py            # FastAPI app and endpoints
├── graph.py            # LangGraph state, nodes and edges
├── router.py           # Embedding-based routing and cache keys
├── registry.py         # SQLite tool registry, cache, logs, approvals
├── security.py         # SafeExecutor: AST checks + restricted execution
├── frontend.html       # Web UI
├── verify_system.py    # End-to-end check
├── migrate_db.py, list_models.py, list_embeddings.py
├── requirements.txt
└── .env.example
```
