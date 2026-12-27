-- migrate: no-transaction
-- Migration 049: cover the active-sources filter on documents.
--
-- GET /documents defaults to active_sources_only, which adds
--   NOT EXISTS (SELECT 1 FROM sources s WHERE s.platform = documents.platform
--               AND s.identifier = documents.author_id AND s.is_active = FALSE)
-- to both the page query and its total count. The page query walks the
-- timestamp index and stops after one page, but the count has to visit every
-- row, and with no index holding both columns it seq-scans the whole heap.
-- This index lets the count anti-join from an index-only scan instead.
-- Built CONCURRENTLY so ingestion keeps writing during the build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_documents_platform_author
    ON documents (platform, author_id);

-- idx_documents_platform (platform), from 001, is a prefix of the index above,
-- so every platform filter it served can use the new one. Dropped after the
-- build so those filters always have an index, and so documents keeps the
-- same number of indexes to maintain on each insert and non-HOT update.
DROP INDEX CONCURRENTLY IF EXISTS idx_documents_platform;
