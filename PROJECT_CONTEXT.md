# Nexus — Session Context File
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

## Design Principles

1. **No LangChain, no LlamaIndex** — we build thin wrappers to actually learn the concepts
2. **Everything is async** — Discord bot, DB calls, HTTP requests — all non-blocking
3. **Everything is typed** — Pydantic models for all data boundaries
4. **Observability from day one** — every agent run logged to `agent_runs` table
5. **Provider-agnostic** — agents never import a specific LLM SDK, only the registry
6. **Tests on the same day** — every module gets unit tests the day it's built

---

## Locked Architecture Decisions

| Decision | Choice | Reason |
|---|---|---|
| Hosting | Railway (free tier) | Always-on, Python-native, GitHub deploy |
| Primary LLM (FAST tier) | Gemini 2.0 Flash | Free, fast, 1M context, vision support — all conversational responses |
| Heavy LLM (HEAVY tier) | `nvidia/nemotron-3-ultra-550b-a55b:free` | MoE 550B/55B-active; ONLY for planning, deep research, code review — infrequent, high-reasoning |
| Model tiering | `settings.default_model` / `settings.heavy_model` | Config-driven, swappable — agents never hardcode model names |
| Embeddings | Gemini `text-embedding-004` | 768-dim, free, already have API key |
| Database | Supabase (PostgreSQL + pgvector) | Free tier, managed, vector search built in |
| Discord bot | `discord.py` | Python-native, async |
| Config | Pydantic Settings | Type-safe, validates at startup |
| Logging | structlog | JSON in production, pretty in dev |
| Repo structure | Monorepo | All agents in one repo |
| Constraint | No paid models | OpenRouter: only `:free` suffix models |

---

## Agent Roster (Anime Names)

| **Orchestrator / Planner** | **Shikamaru** (Naruto) | Strategic roadmap scheduling. Runs in `#planner`. |
| **Research Agent** | **Senku** (Dr. Stone) | Paper search, GitHub crawling. Runs in `#papers` & `#github`. |
| **Learning Agent** | **Korosensei** (Assassination Classroom) | Explanations, lessons, quizzes. Runs in `#learning` & `#revision`. |
| **Coding Agent** | **Edward** (FMA) | Code generation, refactoring. Runs in `#coding` & `#review`. |
| **News Agent** | **Morgans** (One Piece) | "BIG NEWS!" Daily automated updates. Runs in `#ai-news`. |
| **Memory Agent** | **Robin** (One Piece) | Deciphering and querying historical embeddings. |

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

## Database Schema (Supabase PostgreSQL + pgvector)

Migration file: `migrations/001_initial_schema.sql`

| Table | Purpose |
|---|---|
| `learning_topics` | Track which AI topics are studied/completed/needs-revision |
| `memory_entries` | Semantic memory store (pgvector, 768-dim Gemini embeddings) |
| `research_items` | Papers, repos, models, blogs saved for later |
| `agent_runs` | Observability — every agent execution logged with latency/tokens |
| `tasks` | Goals and tasks with priority/status tracking |

---

## Environment Variables

See `.env.example` for full documentation. Minimum needed to start:

| Variable | When needed | Where to get it |
|---|---|---|
| `GEMINI_API_KEY` | Day 2 | [aistudio.google.com](https://aistudio.google.com) |
| `GROQ_API_KEY` | Day 2 | [console.groq.com](https://console.groq.com) |
| `OPENROUTER_API_KEY` | Day 2 | [openrouter.ai/keys](https://openrouter.ai/keys) |
| `DISCORD_TOKEN` | Day 3 | Discord Developer Portal → Bot → Token |
| `DISCORD_GUILD_ID` | Day 3 | Right-click server in Discord (Developer Mode on) |
| `SUPABASE_URL` | Day 4 | Supabase → Settings → API |
| `SUPABASE_ANON_KEY` | Day 4 | Supabase → Settings → API |
| `SUPABASE_SERVICE_KEY` | Day 4 | Supabase → Settings → API |
| `DATABASE_URL` | Day 4 | Supabase → Settings → Database → URI |

`DATABASE_URL` format: `postgresql://postgres:<password>@<host>:5432/postgres`

---

## Infra Setup Steps (User Does These Manually)

### Step 1 — Create `.env` file
```powershell
Copy-Item .env.example .env
# Then fill in values as you get them
```

### Step 2 — Create Supabase project
1. Go to [supabase.com](https://supabase.com) → Sign up → New Project
2. Name: `personal-ai-os`, Region: Singapore (closest to India)
3. Save the DB password somewhere safe
4. Go to **Settings → API** → copy into `.env`:
   - Project URL → `SUPABASE_URL`
   - `anon` public key → `SUPABASE_ANON_KEY`
   - `service_role` key → `SUPABASE_SERVICE_KEY`
5. Go to **Settings → Database → Connection String → URI** → copy as `DATABASE_URL`

### Step 3 — Run DB migration
1. Supabase Dashboard → **SQL Editor**
2. Copy contents of `migrations/001_initial_schema.sql`
3. Paste → click **Run**
4. Verify: Table Editor → confirm all tables exist

### Step 4 — Create Discord Application (before Day 3)
1. Go to [discord.com/developers/applications](https://discord.com/developers/applications)
2. Click **New Application** → name it `Nexus`
3. Go to **Bot** tab → click **Add Bot**
4. Under **Privileged Gateway Intents**, enable:
   - Server Members Intent
   - Message Content Intent
5. Click **Reset Token** → copy → save as `DISCORD_TOKEN` in `.env`

### Step 5 — Create Discord Server (before Day 3)
1. In Discord app → click `+` → Create My Own → For me and my friends
2. Name it: `AI HQ` (or your preference)
3. Enable Developer Mode: User Settings → Advanced → Developer Mode ON
4. Right-click your server name → **Copy Server ID** → save as `DISCORD_GUILD_ID` in `.env`

### Step 6 — Create Discord channels (before Day 3)
```
📚 LEARNING:   #planner, #learning, #revision
🔬 RESEARCH:   #papers, #github, #benchmarks
💻 CODING:     #coding, #review, #architecture
📁 PROJECTS:   #project-ai-os, #experiments
📰 NEWS:       #ai-news
🧠 PERSONAL:   #journal, #ideas
⚙️ ADMIN:      #logs, #status
```

### Step 7 — Invite the bot to your server (before Day 3)
1. Discord Developer Portal → your app → **OAuth2 → URL Generator**
2. Scopes: `bot` and `applications.commands`
3. Bot Permissions: `Send Messages`, `Embed Links`, `Read Message History`, `Use Slash Commands`
4. Copy the URL → open in browser → select your server → Authorize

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
├── INFRA_SETUP.md         ← Full setup guide (all API keys, Discord, Supabase steps)
├── PROJECT_CONTEXT.md     ← This file — resume point for new sessions
├── .env.example           ← Template with descriptions for every variable
└── pyproject.toml         ← uv project (Python 3.11+, all deps)
```

---

## What Was Built Each Day

### Day 1 — Core Foundation ✅ (2026-07-14)
- `core/config.py` — Pydantic Settings with all env vars
- `core/exceptions.py` — Typed exception hierarchy
- `core/logging.py` — structlog with dev/prod modes
- `core/types.py` — Message, MessageRole, ModelConfig, AgentType Pydantic models
- `migrations/001_initial_schema.sql` — memories, conversations, agents tables with pgvector
- `docker-compose.yml` — local pgvector dev database
- `tests/unit/test_core.py` — 15 tests
- `INFRA_SETUP.md` — full setup guide
- **15/15 tests passed**

### Day 2 — LLM Provider Abstraction Layer ✅ (2026-07-15)
- `providers/base.py` — LLMProvider + RerankProvider Protocols (structural typing)
- `providers/gemini.py` — Gemini adapter (migrated from deprecated `google-generativeai` to `google-genai` mid-session)
- `providers/groq.py` — Groq via direct httpx (OpenAI-compat, no SDK)
- `providers/openrouter.py` — OpenRouter with APPROVED_FREE_MODELS guard
- `providers/registry.py` — Facade: failover chat, fixed embed, rerank degradation
- `tests/unit/test_providers.py` — 22 tests with AsyncMock + patch()
- `core/config.py` — default model updated to `gemini-2.0-flash`
- **22/22 tests passed**

### Day 3 — Discord Bot Foundation ✅ (2026-07-17)
- `bot/client.py` — NexusBot class (discord.py 2.x async context manager)
- `bot/personas.py` — System prompt personas for all 6 agents (Shikamaru, Edward, Korosensei, Senku, Morgans, Robin)
- `bot/router.py` — Channel-to-agent routing dict with fallback to Shikamaru
- `bot/memory.py` — WorkingMemory Layer 1: Discord history with token budget
- `bot/cogs/conversation.py` — on_message natural chat handler with 2000-char chunking
- `bot/cogs/commands.py` — !ask, !status, !agents, !nexus prefix commands
- `main.py` — Async entry point (`uv run python main.py`)
- `tests/unit/test_bot.py` — 36 tests: router, personas, token estimation, working memory
- **76/76 total tests passed** (36 new + 40 existing)

### Day 4 — Memory Foundation (Robin / pgvector) ✅ (2026-07-18)
- `memory/db.py` — asyncpg connection pool + pgvector type codec registration
- `memory/models.py` — MemoryEntry and MemorySearchResult Pydantic models
- `memory/store.py` — MemoryStore CRUD: save (embed + insert), delete, list, count
- `memory/retriever.py` — MemoryRetriever semantic search using `<=>` cosine distance
- `bot/memory.py` — Updated to Layer 2: injects pgvector memories before Discord history
- `bot/client.py` — DB pool init in setup_hook; close() for clean asyncpg shutdown
- `bot/cogs/commands.py` — Added !remember and !memories commands
- `tests/unit/test_memory.py` — 20 tests with mocked asyncpg pool (asynccontextmanager pattern)
- **96/96 total tests passed** (20 new + 76 existing)

---

## Day-by-Day Roadmap

| Day | Focus | Concepts |
|---|---|---|
| ✅ 1 | Foundation: config, types, logging, exceptions, DB schema | Pydantic Settings, structlog, typed exceptions |
| ✅ 2 | LLM Provider abstraction: Gemini, Groq, OpenRouter adapters + registry | Python Protocol, adapter pattern, failover, API mocking |
| ✅ 3 | Discord bot: Nexus online, natural chat, !commands, working memory | Cogs, on_message, token budgeting, async generator mocking |
| ✅ 4 | Memory foundation (Robin) — pgvector store + retrieval | asyncpg, connection pool, cosine distance, Repository pattern |
| ⬜ 5 | Orchestrator + Planner (Shikamaru) — `/plan today` works | Intent classification, structured output, model tiering (`heavy_model` for plan generation) |
| ⬜ 6 | Learning Agent (Korosensei) — `/learn`, `/quiz`, `/revise` | Prompt engineering, context injection |
| ⬜ 7 | Research Agent (Senku) — `/research` | Tool calling basics |
| ⬜ 8 | Coding Agent (Edward) — `/review`, `/debug` | Multi-turn context management |
| ⬜ 9 | News Agent — daily auto-posts | Cron jobs, stateless agents |
| ⬜ 10+ | RAG, MCP, evaluation, observability, fine-tuning | Ongoing as concepts are learned |

---

## Learning Log (AI Engineering Concepts)

### Day 1 Concepts
- **Pydantic Settings** — type-safe config with validation at startup; `Field(...)` = required field
- **Exception hierarchy** — why `except Exception` is bad; typed exceptions enable precise handling
- **structlog** — structured (key=value) logging vs unstructured strings; JSON in prod, pretty in dev
- **Pydantic models** — data validation and serialization; `model_validate()` not raw `__init__()`
- **pgvector** — vector similarity search in PostgreSQL; `<=>` cosine distance operator; IVFFlat index
- **uv** — modern Python package manager replacing pip/poetry; lockfile-based, fast
- **Agent statelessness** — agents receive all context in, return response out; no stored state → enables parallel execution + testability

### Day 2 Concepts
- **Python Protocol vs ABC** — structural typing (shape-based) vs nominal typing (inheritance-based); `@runtime_checkable` enables `isinstance()` checks without inheritance
- **Adapter Pattern** — each provider adapter translates its native API to our uniform interface; Gemini, Groq, OpenRouter all look the same to agents
- **Anti-Corruption Layer** — SDK exceptions mapped to our typed hierarchy at the adapter boundary; agents never see `google.api_core.exceptions.ResourceExhausted`, only `ProviderRateLimitError`
- **Facade Pattern** — `registry` hides all provider complexity behind one object; agents only `from providers.registry import registry`
- **Failover chain** — try A → B → C → raise; simplified circuit breaker; logs when fallback used
- **Embedding consistency invariant** — you can NEVER mix embedding models in the same pgvector column; vectors from different models are in different semantic spaces
- **RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY** — Gemini applies different internal optimizations per task type; using the wrong type measurably degrades recall
- **`asyncio.to_thread`** — run synchronous blocking code in a thread pool without freezing the event loop; critical for sync SDK calls in async bots
- **API mocking** — `unittest.mock.AsyncMock` + `patch()` replaces real APIs in tests; no network calls, no API quota consumed
- **SDK deprecation handling** — mid-session migrated `google-generativeai` → `google-genai`; Client-based vs global `configure()`; how to read deprecation warnings
- **OpenAI-compatible API standard** — Groq, OpenRouter, and many providers share the same `/v1/chat/completions` format; httpx calls teach the underlying protocol

### Day 3 Concepts
- **discord.py Cogs** — modular bot controllers (like MVC controllers); `ConversationCog` = natural chat, `CommandsCog` = structured commands
- **`on_message` vs Commands** — `on_message` fires on every message; commands fire on prefix; both coexist in separate Cogs
- **The Infinite Loop Problem** — bots see their own messages; `if message.author.bot: return` is ALWAYS the first guard in `on_message`
- **`setup_hook` vs `on_ready`** — `setup_hook()` = one-time async init before connecting; `on_ready()` = fires on connect AND reconnects; never put one-time setup in `on_ready`
- **Discord Intents** — must declare which events to receive; `message_content=True` needed to read message text; missing intent = silently missing events
- **`async with channel.typing()`** — shows typing indicator during LLM generation; auto-starts and stops with the block
- **Context Window Assembly** — layered prompt: system_prompt → long-term memories → short-term history → current message; newest content at the end (LLMs attend more to recent context)
- **Token Budgeting** — 1 token ≈ 4 chars; budget per layer prevents prompt explosion; reserve space for Day 4 memories
- **Discord 2000-char limit** — messages silently fail above 2000 chars; chunking on newline boundaries preserves readability
- **Async generator mocking** — `channel.history()` is `async for`; mock with `async def fake_history(): yield msg` pattern
- **System prompts as personas** — no fine-tuning needed; same Gemini model becomes Edward or Korosensei purely through system prompt

### Day 4 Concepts
- **asyncpg vs psycopg2** — asyncpg is built for asyncio (non-blocking); psycopg2 is sync and would freeze the event loop; always use asyncpg in async bots
- **Connection pooling** — pool of N connections lent via `async with pool.acquire() as conn:`; prevents queuing in concurrent async code; min_size=2 keeps connections warm
- **pgvector codec registration** — asyncpg doesn't know the `vector` type natively; must register encoder/decoder via `conn.set_type_codec("vector", ...)` at startup
- **Parameterized queries** — asyncpg uses `$1, $2` (PostgreSQL style), not `%s`; NEVER use f-strings in SQL — that's SQL injection
- **`<=>` cosine distance operator** — pgvector's cosine distance; `ORDER BY embedding <=> $1::vector LIMIT 5` is the core semantic search query; lower score = more similar
- **Cosine vs Euclidean distance** — cosine measures direction (meaning), Euclidean measures magnitude (length); text embeddings encode meaning in direction, not magnitude → use cosine
- **RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY** — Gemini optimizes embedding vectors differently per task; DOCUMENT for storage, QUERY for search; wrong task type degrades recall
- **Top-K vs threshold search** — top-K gives predictable context size; threshold is hard to tune; we do both: top-K with a loose max_score filter (0.7) as a sanity check
- **Repository pattern** — MemoryStore hides all SQL/asyncpg; callers never touch the DB directly; if we swap PostgreSQL for SQLite, only the store changes
- **Best-effort memory injection** — DB errors in memory retrieval are caught and logged; bot responds without memory rather than failing — resilience over completeness
- **`async with asynccontextmanager`** — mocking asyncpg's pool.acquire() requires an async context manager; `@asynccontextmanager` + `async def` + `yield` creates one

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
| Cog Architecture (MVC) | `bot/cogs/conversation.py`, `bot/cogs/commands.py` |
| Channel Routing (Router Pattern) | `bot/router.py` |
| Token Budget Assembly | `bot/memory.py` |
| Persona via System Prompt | `bot/personas.py` |
| Repository Pattern | `memory/store.py`, `memory/retriever.py` |
| Connection Pool Singleton | `memory/db.py` |
| pgvector Cosine Search | `memory/retriever.py` (`<=>` operator) |
| Async Context Manager Mocking | `tests/unit/test_memory.py` |

---

## Anti-Patterns (Never Do These)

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
| `from providers.gemini import GeminiProvider` in agents | `from providers.registry import registry` |
| Use paid OpenRouter models | Only models in `APPROVED_FREE_MODELS` |

---

## Run Commands

```powershell
# Install / sync all dependencies
uv sync

# Run all tests
uv run pytest -v

# Run specific test file
uv run pytest tests/unit/test_providers.py -v

# Local postgres for DB work (mirrors Supabase locally)
docker-compose up -d
docker-compose down

# Start the Nexus Discord bot
uv run python main.py

# Lint + format
uv run ruff check .
uv run black .
```

---

## Notes for the AI Resuming This Session

1. **Teaching is the priority** — before every new component, explain the concept, why it exists, and alternatives considered
2. **Step by step, one day at a time** — no rushing ahead
3. **Infra steps** — user does these manually; provide exact numbered instructions
4. **All code has inline teaching comments** explaining the "why", not just the "what"
5. **Tests on the same day** — every module gets unit tests the day it's built
6. **No LangChain, no LlamaIndex** — ever
7. **uv for all Python commands** — `uv run pytest`, `uv sync`, never bare `pip`
8. **End of each day = working, testable output** with passing test suite
9. **Model tiering — implement on Day 5 (Shikamaru):**
   - Add `heavy_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"` to `core/config.py` Settings
   - Add model ID to `APPROVED_FREE_MODELS` in `providers/openrouter.py`
   - Shikamaru's `/plan` command uses `settings.heavy_model`; conversation in `#planner` uses `settings.default_model`
   - Senku's `/research` command (Day 7) also uses `settings.heavy_model`
   - Edward's `/review` command (Day 8) also uses `settings.heavy_model`
   - Natural Discord chat = ALWAYS `settings.default_model` (never heavy tier)
   - Rule: if user expects to WAIT for quality output, use heavy. If real-time, use fast.
10. **Architecture is not final** — if a better model emerges or rate limits are a problem in practice, update `heavy_model` in config and everything adapts automatically

---

## Important Notes

- `DISCORD_GUILD_ID` still needs to be set in `.env` before running the bot
- `DATABASE_URL` (Supabase connection string) needed for Robin's memory features
- `google-generativeai` package still installed but fully deprecated — we use `google-genai` now
- `uv.lock` is committed — always run `uv sync` after pulling
- Default model is `gemini-2.0-flash` (updated from 1.5-flash during Day 2)
- **`heavy_model` not yet added to config** — planned for Day 5 (Shikamaru). Model: `nvidia/nemotron-3-ultra-550b-a55b:free` (MoE 550B/55B-active, OpenRouter free tier)
