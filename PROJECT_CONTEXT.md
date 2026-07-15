# Personal AI OS — Project Context

> **Purpose of this file**: If this chat is lost, paste this file into a new AI session.
> The AI will have full context to continue exactly where we left off.
>
> **Last updated**: 2026-07-14 (after Day 1 completion)

---

## How to Resume in a New Chat

Paste the following prompt at the start of a new session:

```
I'm building a Personal AI Ecosystem — a modular, production-quality multi-agent AI
platform. You are acting as my technical reviewer and implementation assistant.
The full context is in PROJECT_CONTEXT.md at the root of my project.
Read it carefully before doing anything, then ask me what we're working on today.
My project is at: c:\Users\Office\Documents\Personal AI Ecosystem
```

---

## Project Vision

Build a **personal AI ecosystem** that serves as:
1. A daily assistant (planning, research, coding help, news)
2. A long-term AI engineering learning platform

**Key principle**: Every new AI concept I learn gets integrated into this system.
- Learn RAG → add RAG to the Research Agent
- Learn MCP → build an MCP server
- Learn evaluation → add an eval pipeline
- Learn fine-tuning → fine-tune an agent

This is not a ChatGPT clone. It is a production-quality, modular, multi-agent system
that evolves alongside my AI Engineering knowledge.

---

## Hard Constraints

| Constraint | Value |
|---|---|
| Budget | ₹0/month — free tiers only |
| UI | Discord only (no frontend, no web UI) |
| Hosting | Always online (no local PC dependency) |
| Frameworks | No LangChain, No LlamaIndex — build our own thin wrappers |
| Code quality | Production-quality from line one, no prototypes |

---

## Locked Architecture Decisions

Every decision below was made deliberately. Do NOT revisit unless there's a new constraint.

### Hosting

| Component | Host | Reason |
|---|---|---|
| Discord Bot (long-running) | **Railway** (free tier) | Always-on, Python-native, simple GitHub deploy |
| FastAPI Orchestrator | **Railway** | Same service or separate, same reasoning |
| Scheduled Jobs (News, etc.) | **GitHub Actions** cron | Free, no server needed for stateless jobs |
| Database + pgvector | **Supabase** (free tier) | PostgreSQL + pgvector, managed |
| DNS | **Cloudflare DNS** | Free |

> Cloudflare Workers was considered but rejected — it doesn't support Python long-running
> processes or discord.py WebSocket connections.

### LLM Providers

| Provider | Status | Use |
|---|---|---|
| Gemini (Flash + Pro) | Primary, REQUIRED | Default for all agents |
| Groq | Optional | Fast inference fallback |
| OpenRouter | Optional | Access to many models |
| Ollama | Optional | Local models |

- **Embedding model**: `models/text-embedding-004` (Gemini, 768 dimensions, free)
- **Default model**: `gemini-1.5-flash`
- User has Gemini Pro access

### Python Stack

| Tool | Choice | Reason |
|---|---|---|
| Package manager | `uv` | 10-100x faster than pip, lockfile-based, becoming industry standard |
| Config | `pydantic-settings` | Type-safe, env-driven, validates at startup |
| Logging | `structlog` | JSON in production, pretty in dev |
| Web framework | `FastAPI` | Async-first, Pydantic-native, excellent for agents |
| Discord | `discord.py` | Best maintained, slash commands first-class |
| DB driver | `asyncpg` | Async PostgreSQL, required for asyncio |
| HTTP client | `httpx` | Async-native, replaces requests in asyncio code |
| Testing | `pytest` + `pytest-asyncio` | Industry standard |
| Linting | `ruff` | Replaces flake8 + isort, 100x faster |
| Formatting | `black` | Zero-config formatter |

### Repository Structure

**Monorepo** — single repo `personal-ai-os`, all components together.

```
personal-ai-os/
├── .github/workflows/       # CI/CD + cron jobs
├── core/                    # ✅ DONE — shared foundation
│   ├── config.py            # Pydantic Settings
│   ├── types.py             # Shared data models
│   ├── logging.py           # structlog setup
│   ├── exceptions.py        # Typed exception hierarchy
│   └── __init__.py
├── providers/               # ⬜ Day 2 — LLM adapters
│   ├── base.py              # LLMProvider Protocol
│   ├── gemini.py
│   ├── groq.py
│   ├── openrouter.py
│   ├── ollama.py
│   └── registry.py
├── memory/                  # ⬜ Day 4 — Memory layers
│   ├── working.py           # L1: in-process context window
│   ├── session.py           # L2: Supabase KV
│   ├── semantic.py          # L3: pgvector similarity search
│   ├── knowledge.py         # L4: structured PostgreSQL CRUD
│   └── manager.py           # Unified interface
├── agents/                  # ⬜ Day 5+ — Agent implementations
│   ├── base.py              # BaseAgent class
│   ├── planner/
│   ├── research/
│   ├── learning/
│   ├── coding/
│   ├── news/
│   └── memory_agent/
├── orchestrator/            # ⬜ Day 5 — Brain of the system
│   ├── gateway.py           # FastAPI app
│   ├── intent.py            # Classifies user commands
│   ├── planner.py           # Generates execution plans
│   ├── dispatcher.py        # Sends tasks to agents (asyncio)
│   └── aggregator.py        # Merges agent responses
├── discord_bot/             # ⬜ Day 3 — Discord interface
│   ├── bot.py
│   ├── commands/
│   └── formatters.py
├── jobs/                    # ⬜ Day 9 — GitHub Actions scripts
│   ├── daily_news.py
│   └── weekly_summary.py
├── db/
│   └── migrations/
│       └── 001_initial.sql  # ✅ DONE
├── tests/                   # ✅ DONE (unit tests for core/)
├── docker-compose.yml       # ✅ DONE — local Postgres with pgvector
├── pyproject.toml           # ✅ DONE
└── .env.example             # ✅ DONE
```

### Architecture Diagram

```
Discord (UI)
     │
     │  slash commands / messages
     ▼
discord.py Bot  ──────────────────────────── Railway (always-on)
     │
     │  HTTP call
     ▼
FastAPI Orchestrator ────────────────────── Railway
     │
     ├── Intent Classifier (fast LLM call → structured output)
     ├── Plan Generator
     ├── Agent Dispatcher (asyncio.gather for parallel agents)
     └── Response Aggregator
              │
    ┌─────────┼──────────┬──────────┬──────────┐
    ▼         ▼          ▼          ▼          ▼
Planner   Research   Learning   Coding      News
Agent      Agent      Agent      Agent      Agent
                                        (GitHub Actions cron)
              │
        Memory Manager
        ├── L1: Working Memory (in-process dict, 20-msg window)
        ├── L2: Session Store  (Supabase, expires 24h)
        ├── L3: Semantic Store (pgvector + Gemini embeddings)
        └── L4: Knowledge Store (PostgreSQL structured tables)
              │
        LLM Provider Layer
        ├── GeminiAdapter (primary)
        ├── GroqAdapter
        ├── OpenRouterAdapter
        └── OllamaAdapter (optional)
```

### Key Design Principles

1. **Agents are stateless** — they receive all context as input, return a typed response, hold no state
2. **Memory is centralized** — all agents read/write through the Memory Manager
3. **Provider-agnostic** — all LLM calls go through `LLMProvider` Protocol, swap providers in config
4. **Everything is typed** — Pydantic models for all data boundaries
5. **Observability from day one** — every agent run logged to `agent_runs` table
6. **No LangChain/LlamaIndex** — we build thin wrappers to actually learn the concepts

---

## Database Schema (Supabase PostgreSQL + pgvector)

Migration file: `db/migrations/001_initial.sql`

| Table | Purpose |
|---|---|
| `learning_topics` | Track which AI topics are studied/completed/needs-revision |
| `memory_entries` | Semantic memory store (pgvector, 768-dim Gemini embeddings) |
| `research_items` | Papers, repos, models, blogs saved for later |
| `agent_runs` | Observability — every agent execution logged with latency/tokens |
| `tasks` | Goals and tasks with priority/status tracking |

---

## Completed Work

### ✅ Day 1 — Foundation (2026-07-14)

**What was built**:

| File | Key concept |
|---|---|
| `core/config.py` | Pydantic Settings — type-safe, env-driven config singleton |
| `core/types.py` | Shared Pydantic models: Message, AgentContext, AgentResponse, ModelConfig, Intent |
| `core/logging.py` | structlog — JSON in prod, pretty in dev, context-variable propagation |
| `core/exceptions.py` | Typed exception hierarchy (PersonalAIOSError → ProviderError → ProviderRateLimitError, etc.) |
| `.env.example` | Every env var documented with where to get it |
| `docker-compose.yml` | Local pgvector Postgres for development |
| `db/migrations/001_initial.sql` | Full DB schema with IVFFlat vector index |
| `tests/conftest.py` | Session-scoped env fixture — no real API keys needed in tests |
| `tests/unit/test_config.py` | 9 tests for config validation, type coercion, defaults |
| `tests/unit/test_types.py` | 9 tests for shared type models |

**Test results**: 18/18 passing, 0 warnings

**Key things learned on Day 1**:
- `pydantic-settings` reads from .env → validates → type-coerces → gives you a typed object
- `structlog` gives structured (dict) logs, not string logs — queryable in production
- Typed exception hierarchy lets you `except ProviderRateLimitError` precisely, not blindly
- Agents being stateless (all context passed in, no stored state) enables parallel execution and testability
- `str | None` for optional fields (not `str = ""`) — empty string is different from "not configured"

---

## Pending Infra Steps (User Must Do)

### For Day 1 (do before Day 2):

**Step 1 — Create `.env` file:**
```powershell
# In the project root:
Copy-Item .env.example .env
# Then fill in values as you get them
```

**Step 2 — Create Supabase project:**
1. Go to [supabase.com](https://supabase.com) → Sign up → New Project
2. Name: `personal-ai-os`, Region: Singapore (closest to India)
3. Save the DB password
4. Go to **Settings → API** → copy into `.env`:
   - Project URL → `SUPABASE_URL`
   - `anon` public key → `SUPABASE_ANON_KEY`
   - `service_role` key → `SUPABASE_SERVICE_KEY`
5. Go to **Settings → Database → Connection String → URI** → copy as `DATABASE_URL`

**Step 3 — Run DB migration:**
1. Supabase Dashboard → **SQL Editor**
2. Copy contents of `db/migrations/001_initial.sql`
3. Paste → click **Run**
4. Verify: go to **Table Editor** and confirm all 5 tables exist

### For Day 3 (Discord — do before Day 3):

**Step 4 — Create Discord Application:**
1. Go to [discord.com/developers/applications](https://discord.com/developers/applications)
2. Click **New Application** → name it `Personal AI OS`
3. Go to **Bot** tab → click **Add Bot**
4. Under **Privileged Gateway Intents**, enable:
   - Server Members Intent
   - Message Content Intent
5. Click **Reset Token** → copy the token → save as `DISCORD_TOKEN` in `.env`

**Step 5 — Create Discord Server:**
1. In Discord app → click `+` (Add a Server) → Create My Own → For me and my friends
2. Name it: `AI HQ` (or your preference)
3. Enable Developer Mode: User Settings → Advanced → Developer Mode ON
4. Right-click your server name → **Copy Server ID** → save as `DISCORD_GUILD_ID` in `.env`

**Step 6 — Create Discord channels:**
Create these categories and channels:
```
📚 LEARNING
  #planner
  #learning
  #revision

🔬 RESEARCH
  #papers
  #github
  #benchmarks

💻 CODING
  #coding
  #review
  #architecture

📁 PROJECTS
  #project-ai-os
  #experiments

📰 NEWS
  #ai-news

🧠 PERSONAL
  #journal
  #ideas

⚙️ ADMIN
  #logs
  #status
```

**Step 7 — Invite the bot to your server:**
1. Discord Developer Portal → your app → **OAuth2 → URL Generator**
2. Scopes: check `bot` and `applications.commands`
3. Bot Permissions: check `Send Messages`, `Embed Links`, `Read Message History`, `Use Slash Commands`
4. Copy the generated URL → open in browser → select your server → Authorize

---

## Day-by-Day Roadmap

| Day | Focus | Concepts |
|---|---|---|
| ✅ 1 | Foundation: config, types, logging, exceptions, DB schema | Pydantic Settings, structlog, typed exceptions |
| ⬜ 2 | LLM Provider abstraction + Gemini adapter | Python Protocol, adapter pattern, async httpx |
| ⬜ 3 | Discord bot skeleton, `/ping` works | discord.py, WebSocket vs webhook, slash commands |
| ⬜ 4 | Memory foundation (all 4 layers) | pgvector, embeddings, semantic search, CRUD |
| ⬜ 5 | Orchestrator + Planner agent — `/plan today` works | Intent classification, structured output, asyncio |
| ⬜ 6 | Learning Agent — `/learn`, `/quiz`, `/revise` | Prompt engineering, context injection |
| ⬜ 7 | Research Agent — `/research` | Tool calling basics |
| ⬜ 8 | Coding Agent — `/review`, `/debug` | Multi-turn context management |
| ⬜ 9 | News Agent — daily auto-posts | GitHub Actions cron, stateless jobs |
| ⬜ 10+ | RAG, MCP, evaluation, observability… | Ongoing as concepts are learned |

---

## Working Commands

```powershell
# Install / sync all dependencies
uv sync --dev

# Run all tests
uv run pytest tests/ -v

# Run linter
uv run ruff check .

# Run formatter
uv run black .

# Start local Postgres (for development without Supabase)
docker compose up -d

# Stop local Postgres
docker compose down
```

---

## Environment Variables Required

See `.env.example` for full documentation. Minimum needed to start:

| Variable | When needed | Where to get it |
|---|---|---|
| `GEMINI_API_KEY` | Day 2 | [aistudio.google.com](https://aistudio.google.com) |
| `DISCORD_TOKEN` | Day 3 | Discord Developer Portal → Bot → Token |
| `DISCORD_GUILD_ID` | Day 3 | Right-click server in Discord (Developer Mode on) |
| `SUPABASE_URL` | Day 4 | Supabase → Settings → API |
| `SUPABASE_ANON_KEY` | Day 4 | Supabase → Settings → API |
| `SUPABASE_SERVICE_KEY` | Day 4 | Supabase → Settings → API |
| `DATABASE_URL` | Day 4 | Supabase → Settings → Database → URI |

---

## Important Anti-Patterns (Never Do These)

| Don't | Do instead |
|---|---|
| `os.getenv("KEY")` anywhere in code | Import `settings` from `core.config` |
| `print()` for debugging | `log = get_logger("component"); log.info(...)` |
| `raise Exception("error")` | Raise specific typed exception from `core.exceptions` |
| `except Exception: pass` | Catch specific exceptions, log them |
| Hardcode model names as strings | Use `settings.default_model` |
| Store state in agent objects | Pass context in, return response out |
| Synchronous DB calls | Always use async drivers (asyncpg) |
| Import `Settings()` directly | Import the `settings` singleton |

---

## Notes for the AI Resuming This Session

1. **Teaching is the priority** — before every new component, explain the concept, alternatives, trade-offs
2. **Step by step** — one day at a time, no rushing
3. **Infra steps** — user does these manually; provide exact numbered instructions
4. **Code** — write it yourself; user reviews and asks questions
5. **No LangChain, No LlamaIndex** — ever
6. **uv for all Python commands** — `uv run pytest`, `uv sync`, never bare `pip`
7. **All code has inline comments** explaining the "why", not just the "what"
8. **Tests alongside code** — every module gets unit tests on the same day
