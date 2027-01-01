-- 009_job_graph.sql: one graph of jobs, kinds of work and tags, shared by everyone
-- (docs/job_graph.md). New tables only.
--
-- General knowledge only. No column says who an idea came from or when, because a time
-- could be matched with a conversation.

CREATE TABLE IF NOT EXISTS graph_nodes (
    node_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name       TEXT NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('tag', 'area', 'job', 'own')),
    about      TEXT NOT NULL DEFAULT '',
    embedding  vector(384) NOT NULL
);

-- Every wording that means the same idea points at one node.
CREATE TABLE IF NOT EXISTS graph_names (
    key      TEXT PRIMARY KEY,
    node_id  UUID NOT NULL REFERENCES graph_nodes(node_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_graph_names_node ON graph_names(node_id);

-- 'holds': an area holds an area, a job or something to start.
-- 'gives': work gives what the tag names, stored as tag -> work.
CREATE TABLE IF NOT EXISTS graph_links (
    from_id   UUID NOT NULL REFERENCES graph_nodes(node_id) ON DELETE CASCADE,
    to_id     UUID NOT NULL REFERENCES graph_nodes(node_id) ON DELETE CASCADE,
    relation  TEXT NOT NULL CHECK (relation IN ('holds', 'gives')),
    PRIMARY KEY (from_id, to_id, relation),
    CHECK (from_id <> to_id)
);
CREATE INDEX IF NOT EXISTS idx_graph_links_to ON graph_links(to_id);

-- Row-level security with no policy: only the server reads or writes these tables.
ALTER TABLE graph_nodes ENABLE ROW LEVEL SECURITY;
ALTER TABLE graph_names ENABLE ROW LEVEL SECURITY;
ALTER TABLE graph_links ENABLE ROW LEVEL SECURITY;
