CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, digest TEXT NOT NULL, ready INTEGER NOT NULL DEFAULT 0,
    lineage TEXT, cells INTEGER NOT NULL, visible INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS run_lineage ON runs(lineage, cells);
CREATE TABLE IF NOT EXISTS archive_names (
    id TEXT PRIMARY KEY, filename TEXT NOT NULL UNIQUE COLLATE NOCASE,
    stored INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS summaries (
    id TEXT NOT NULL, part INTEGER NOT NULL, data TEXT NOT NULL, PRIMARY KEY(id, part)
);
-- Only fingerprints of measured cells, kept in chunks below the SQLite per-row limit.
CREATE TABLE IF NOT EXISTS coverage (
    id TEXT NOT NULL, part INTEGER NOT NULL, fingerprints TEXT NOT NULL,
    PRIMARY KEY(id, part)
);
CREATE TABLE IF NOT EXISTS superseded (id TEXT PRIMARY KEY);
CREATE VIEW IF NOT EXISTS public_runs AS SELECT id FROM runs
WHERE ready AND visible AND id NOT IN (SELECT id FROM superseded);
