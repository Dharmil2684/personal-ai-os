# Personal AI OS — Session Context File
> **Last Updated:** Day 2 complete (15 July 2026)  
> **Purpose:** Resume from here if chat context is lost. Read this first.

---

## Project Overview

**Goal:** Build a personal AI ecosystem that serves as a long-term AI engineering platform and daily assistant. This is NOT a ChatGPT clone. It is a modular, production-quality, multi-agent AI system.

**Learning Focus:** AI Engineering role — RAG, MCP, multi-agent orchestration, LLM provider abstraction, async Python, structured logging, Pydantic, unit testing with mocking.

**Repository:** https://github.com/Dharmil2684/personal-ai-os  
**Local path:** `c:\Users\Office\Documents\Personal AI Ecosystem`  
**Python tool:** `uv` (not pip/poetry) — always use `uv run` and `uv add`

---

## Locked Architecture Decisions

| Decision | Choice | Reason |
|---|---|---|
| Hosting | Railway (free tier) | Always-on, Python-native, GitHub deploy |
| Primary LLM | Gemini 2.0 Flash | Free, fast, 1M context, vision support |
| Embeddings | Gemini `text-embedding-004` | 768-dim, free, already have API key |
| Database | Supabase (PostgreSQL + pgvector) | Free tier, managed, vector search built in |
| Discord bot | `discord.py` | Python-native, async |
| Config | Pydantic Settings | Type-safe, validates at startup |
| Logging | structlog | JSON in production, pretty in dev |
| Repo structure | Monorepo | All agents in one repo |
| Constraint | No paid models | OpenRouter: only `:free` suffix models |

---

## Agent Roster (Anime Names)

| Agent | Anime Character | Role |
|---|---|---|
| **Orchestrator** | **Shikamaru** (Naruto) | Routes commands to the right agent |
| **Memory Agent** | **Robin** (One Piece) | Stores/retrieves memories from pgvector |
| **Research Agent** | **Hermione** (Harry Potter) | Web search + news digest |
| **Coding Agent** | **Edward** (FMA) | Code help, snippets, explanations |
| **Daily Planner** | **Subaru** (Re:Zero) | Daily summaries, task planning |
| **Learning Agent** | **Izuku** (My Hero Academia) | Summarizes AI papers + learning logs |

---

## Tech Stack

```
Runtime:      Python 3.12.10 + uv
Framework:    discord.py (bot), FastAPI (orchestrator API — Day 4+)
LLM SDK:      google-genai 2.11.0 (NEW official SDK — not google-generativeai)
HTTP:         httpx (for Groq + OpenRouter direct API calls)
Config:       pydantic-settings
Logging:      structlog
DB Driver:    asyncpg (PostgreSQL async)
DB Platform:  Supabase (pgvector + PostgreSQL)
Testing:      pytest + pytest-asyncio (asyncio_mode=auto)
Linting:      ruff, black
```

---

## LLM Providers Configured

| Provider | Key | Use |
|---|---|---|
| **Gemini** | `GEMINI_API_KEY` | Primary chat + ALL embeddings (mandatory) |
| **Groq** | `GROQ_API_KEY` | Failover for chat, very fast free LPU |
| **OpenRouter** | `OPENROUTER_API_KEY` | Failover + access to niche free models |

**Failover chain:** Gemini → Groq → OpenRouter  
**Embeddings:** ALWAYS Gemini, no failover (mixing models breaks pgvector similarity)

**Approved free OpenRouter models** (in `providers/openrouter.py`):
- `meta-llama/llama-3.1-8b-instruct:free` (default)
- `google/gemma-2-9b-it:free`
- `mistralai/mistral-7b-instruct:free`
- `qwen/qwen3-8b:free`
- `nvidia/llama-nemotron-rerank-vl-1b-v2:free` (reranker — Day 4)

**Reranker plan (Day 4):** Separate `OpenRouterRerankProvider` using OpenRouter `/rerank` endpoint. Fallback: descending proxy scores preserving pgvector cosine order.

---

## Environment Variables (.env)

```env
# Discord
DISCORD_TOKEN=<from Discord Developer Portal>
DISCORD_GUILD_ID=<right-click server → Copy Server ID>

# LLM Providers
GEMINI_API_KEY=<from aistudio.google.com>
GROQ_API_KEY=<from console.groq.com>
OPENROUTER_API_KEY=<from openrouter.ai/keys>

# Supabase
SUPABASE_URL=<Project Settings → API → Project URL>
SUPABASE_ANON_KEY=<Project Settings → API → anon/public key>
SUPABASE_SERVICE_KEY=<Project Settings → API → service_role key>
DATABASE_URL=postgresql://postgres:<password>@<host>:5432/postgres
```

`DATABASE_URL` for Supabase: Settings → Database → Connection String → URI mode.

---

## Project File Structure (Post Day 2)

```
Personal AI Ecosystem/
├── core/
│   ├── __init__.py
│   ├── config.py          ← Pydantic Settings — ALL env vars live here
│   ├── exceptions.py      ← Typed exception hierarchy (PersonalAIOSError tree)
│   ├── logging.py         ← structlog — pretty dev, JSON prod
│   └── types.py           ← Message, MessageRole, ModelConfig, AgentType
│
├── providers/             ← LLM Provider Abstraction Layer (Day 2)
│   ├── __init__.py        ← exports registry singleton
│   ├── base.py            ← LLMProvider + RerankProvider Protocols
│   ├── gemini.py          ← Gemini adapter (google-genai SDK, Client-based)
│   ├── groq.py            ← Groq adapter (httpx, OpenAI-compat API)
│   ├── openrouter.py      ← OpenRouter adapter + free-model guard
│   └── registry.py        ← Facade singleton with failover + embedding routing
│
├── tests/
│   ├── conftest.py        ← test env vars (GEMINI_API_KEY=fake, etc.)
│   └── unit/
│       ├── test_core.py   ← 15 tests: config, exceptions, types, logging
│       └── test_providers.py ← 22 tests: all provider adapters + registry
│
├── migrations/
│   └── 001_initial_schema.sql ← pgvector schema: memories, conversations, agents
│
├── docker-compose.yml     ← Local postgres+pgvector for dev (port 5432)
├── INFRA_SETUP.md         ← Setup guide (all API keys, Discord, Supabase steps)
├── PROJECT_CONTEXT.md     ← This file — resume point for new sessions
├── .env.example           ← Template with descriptions for every variable
└── pyproject.toml         ← uv project (Python 3.11+, all deps)
```

---

## What Was Built Each Day

### Day 1 — Core Foundation ✅
- `core/config.py` — Pydantic Settings with all env vars
- `core/exceptions.py` — Typed exception hierarchy
- `core/logging.py` — structlog with dev/prod modes
- `core/types.py` — Message, MessageRole, ModelConfig, AgentType Pydantic models
- `migrations/001_initial_schema.sql` — memories, conversations, agents tables with pgvector
- `docker-compose.yml` — local pgvector dev database
- `tests/unit/test_core.py` — 15 tests
- `INFRA_SETUP.md` — setup guide
- **15/15 tests passed**

### Day 2 — LLM Provider Abstraction Layer ✅
- `providers/base.py` — LLMProvider + RerankProvider Protocols (structural typing)
- `providers/gemini.py` — Gemini adapter (migrated from deprecated SDK mid-session)
- `providers/groq.py` — Groq via direct httpx (OpenAI-compat)
- `providers/openrouter.py` — OpenRouter with APPROVED_FREE_MODELS guard
- `providers/registry.py` — Facade: failover chat, fixed embed, rerank degradation
- `tests/unit/test_providers.py` — 22 tests with AsyncMock + patch()
- `core/config.py` — default model updated to `gemini-2.0-flash`
- **22/22 tests passed**

---

## Key Patterns Implemented

| Pattern | Where |
|---|---|
| Pydantic Settings | `core/config.py` |
| Exception Hierarchy | `core/exceptions.py` |
| Python Protocol (structural typing) | `providers/base.py` |
| Adapter Pattern | `providers/*.py` |
| Anti-Corruption Layer | `_map_exception()` in each adapter |
| Facade Pattern | `providers/registry.py` |
| Failover Chain | `registry.complete()` |
| Embedding Consistency Invariant | `registry.embed()` always Gemini |
| Graceful Degradation | `registry.rerank()` fallback scores |
| asyncio.to_thread | `providers/gemini.py` embed calls |
| API Mocking | `tests/unit/test_providers.py` |

---

## Learning Log (AI Engineering Concepts)

This section tracks what was actually learned each day — not just what was built.

### Day 1 Concepts
- **Pydantic Settings** — type-safe config with validation at startup; `Field(...)` = required
- **Exception hierarchy** — why `except Exception` is bad; typed exceptions enable precise handling
- **structlog** — structured (key=value) logging vs unstructured strings; JSON in prod
- **Pydantic models** — data validation, serialization, why `model_validate()` not `__init__()`
- **pgvector** — vector similarity search in PostgreSQL; `<=>` cosine distance operator
- **uv** — modern Python package manager replacing pip/poetry; lockfile-based

### Day 2 Concepts
- **Python Protocol vs ABC** — structural typing (shape-based) vs nominal typing (inheritance-based); `@runtime_checkable` enables `isinstance()` checks
- **Adapter Pattern** — each provider adapter translates its native API to our uniform interface
- **Anti-Corruption Layer** — SDK exceptions mapped to our types at the adapter boundary; agents never see third-party errors
- **Facade Pattern** — `registry` hides all provider complexity behind one object
- **Failover chain** — try A → B → C → raise; simplified circuit breaker pattern
- **Embedding consistency invariant** — why you can NEVER mix embedding models in the same pgvector column
- **RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY** — Gemini uses different internal optimizations per task type; wrong type = worse recall
- **`asyncio.to_thread`** — run synchronous blocking code in a thread pool without freezing the event loop
- **API mocking** — `unittest.mock.AsyncMock` + `patch()` replaces real APIs in tests; no network calls, no API quota used
- **SDK deprecation handling** — mid-session migrated `google-generativeai` → `google-genai`; Client-based vs global configure()
- **OpenAI-compatible API standard** — Groq, OpenRouter, and many providers share the same `/v1/chat/completions` format

---

## Run Commands

```powershell
# Install deps
uv sync

# Run all tests
uv run pytest -v

# Run specific test file
uv run pytest tests/unit/test_providers.py -v

# Local postgres for DB work
docker-compose up -d

# Lint + format
uv run ruff check .
uv run black .
```

---

## What's Next — Day 3: Discord Bot Foundation

1. `bot/` package
   - `bot/client.py` — Discord `commands.Bot` setup, `on_ready` event
   - `bot/cogs/general.py` — `!ask` command (calls `registry.complete()`)
   - `bot/cogs/admin.py` — `!status`, `!help`

2. First real LLM call from Discord — type `!ask what is RAG?` in your server

3. Agent dispatch skeleton — commands route to named agents (Shikamaru receives first)

4. Tests: command handling with mocked Discord context

**Result of Day 3:** The bot is online and answering questions.

---

## Important Notes

- `discord_guild_id` still needs to be set in `.env` (create/identify your Discord server)
- `google-generativeai` still installed but deprecated — we use `google-genai` 
- `uv.lock` is committed — always run `uv sync` after pulling
- Default model is `gemini-2.0-flash` (updated from 1.5-flash during Day 2)
