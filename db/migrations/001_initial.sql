-- ==============================================================================
-- db/migrations/001_initial.sql — Initial Database Schema
-- ==============================================================================
--
-- HOW TO RUN:
--   Option A (Supabase): Go to supabase.com → SQL Editor → paste this → Run
--   Option B (Local):    docker compose up -d → runs automatically on first start
--
-- IMPORTANT CONCEPTS:
--   - UUID: We use UUIDs (not auto-increment integers) as primary keys.
--     Why? UUIDs can be generated anywhere (client, server, worker) without
--     a database round-trip. They're also safer to expose in URLs.
--
--   - JSONB: A binary JSON column type in PostgreSQL.
--     Fast to query, flexible schema. Used for metadata that varies per row.
--
--   - vector(768): This is pgvector. Stores a 768-dimensional float array.
--     Used for semantic similarity search (find similar memories by meaning).
--     768 = Gemini text-embedding-004 output dimensions.
--
--   - timestamptz: Timestamp with timezone. Always store times in UTC.
-- ==============================================================================

-- Enable the pgvector extension (needed once per database)
-- This gives us the `vector` data type and similarity search operators
CREATE EXTENSION IF NOT EXISTS vector;

-- Enable UUID generation
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";


-- ==============================================================================
-- Learning Progress Tracker
-- ==============================================================================
-- Tracks what topics you've studied, their status, and notes.
-- The Learning Agent reads and writes this table.

CREATE TABLE IF NOT EXISTS learning_topics (
    id           UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    topic        VARCHAR     NOT NULL UNIQUE,    -- e.g. "RAG", "transformers", "MCP"
    status       VARCHAR     NOT NULL DEFAULT 'not_started'
                   CONSTRAINT learning_status_check
                   CHECK (status IN ('not_started', 'in_progress', 'completed', 'needs_revision')),
    notes        TEXT,                           -- Your personal notes on this topic
    resources    JSONB       DEFAULT '[]',       -- [{"title": "...", "url": "..."}]
    completed_at TIMESTAMPTZ,                    -- When you marked it as completed
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    updated_at   TIMESTAMPTZ DEFAULT NOW()
);

-- Automatically update updated_at when the row changes
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER learning_topics_updated_at
    BEFORE UPDATE ON learning_topics
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();


-- ==============================================================================
-- Semantic Memory Store (the Vector / RAG layer)
-- ==============================================================================
-- Every piece of knowledge the system remembers lives here.
-- The embedding column enables "find memories similar to this query" search.

CREATE TABLE IF NOT EXISTS memory_entries (
    id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    content    TEXT        NOT NULL,             -- The actual text to remember
    category   VARCHAR     NOT NULL,             -- From MemoryCategory enum in types.py
    metadata   JSONB       DEFAULT '{}',         -- Flexible extra data per entry
    embedding  vector(768),                      -- Gemini text-embedding-004 vector
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- IVFFlat index: approximate nearest-neighbor search (fast, slight accuracy tradeoff)
-- 'lists = 100' is a good starting point. Increase as your dataset grows.
-- vector_cosine_ops: uses cosine similarity (standard for text embeddings)
CREATE INDEX IF NOT EXISTS memory_entries_embedding_idx
    ON memory_entries USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- Index for filtering by category (common query pattern)
CREATE INDEX IF NOT EXISTS memory_entries_category_idx ON memory_entries (category);


-- ==============================================================================
-- Research Items
-- ==============================================================================
-- Papers, repos, models, benchmarks you want to track.

CREATE TABLE IF NOT EXISTS research_items (
    id        UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    title     VARCHAR     NOT NULL,
    type      VARCHAR     NOT NULL
                CONSTRAINT research_type_check
                CHECK (type IN ('paper', 'repo', 'model', 'benchmark', 'blog')),
    url       VARCHAR,
    summary   TEXT,                              -- AI-generated or manual summary
    tags      TEXT[]      DEFAULT '{}',          -- e.g. ['rag', 'gemini', 'free']
    metadata  JSONB       DEFAULT '{}',          -- authors, date, citations, etc.
    embedding vector(768),                       -- for semantic search
    saved_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS research_items_type_idx ON research_items (type);
CREATE INDEX IF NOT EXISTS research_items_tags_idx ON research_items USING GIN (tags);


-- ==============================================================================
-- Agent Observability
-- ==============================================================================
-- Every time an agent runs, we log it here.
-- This is how you answer: "Which agent is slowest? Which model uses most tokens?"

CREATE TABLE IF NOT EXISTS agent_runs (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_name  VARCHAR     NOT NULL,
    command     VARCHAR     NOT NULL,            -- The slash command that triggered it
    model_used  VARCHAR     NOT NULL,
    tokens_in   INTEGER,
    tokens_out  INTEGER,
    latency_ms  INTEGER,
    success     BOOLEAN     NOT NULL,
    error       TEXT,                            -- Error message if success=false
    metadata    JSONB       DEFAULT '{}',
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

-- Index for querying by agent and time range (common analytics queries)
CREATE INDEX IF NOT EXISTS agent_runs_agent_idx  ON agent_runs (agent_name);
CREATE INDEX IF NOT EXISTS agent_runs_time_idx   ON agent_runs (created_at DESC);
CREATE INDEX IF NOT EXISTS agent_runs_success_idx ON agent_runs (success);


-- ==============================================================================
-- Tasks and Goals
-- ==============================================================================

CREATE TABLE IF NOT EXISTS tasks (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    title       VARCHAR     NOT NULL,
    description TEXT,
    priority    INTEGER     DEFAULT 3 CHECK (priority BETWEEN 1 AND 5),
    -- 1=critical, 2=high, 3=medium, 4=low, 5=someday
    status      VARCHAR     NOT NULL DEFAULT 'pending',
    due_date    DATE,
    tags        TEXT[]      DEFAULT '{}',
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    updated_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE TRIGGER tasks_updated_at
    BEFORE UPDATE ON tasks
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();
