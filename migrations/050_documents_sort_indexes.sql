-- migrate: no-transaction
-- Migration 050: index the Documents page's "Authority" and "Spam" sorts.
--
-- GET /documents?sort=authority_score|spam_score runs
--   ORDER BY <column> <order> LIMIT n
-- over every document. With no index that matches, Postgres reads the whole
-- heap, computes each row's projection (including LEFT(content, 300), which
-- detoasts content) and keeps the top n: about 9 s at 500k documents. With an
-- index on the sort column it walks the index and stops after one page.
--
-- idx_documents_authority_score (from 003) is partial (WHERE authority_score
-- IS NOT NULL), so it cannot serve an ORDER BY over all rows. The full index
-- below serves both directions of the sort (NULLs first for DESC, last for ASC,
-- matching ORDER BY's defaults) and every authority_score >= $n filter the
-- partial one served, so the partial one is dropped once it is built.
-- Built CONCURRENTLY so ingestion keeps writing during the build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_documents_authority_score_all
    ON documents (authority_score DESC);

DROP INDEX CONCURRENTLY IF EXISTS idx_documents_authority_score;

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_documents_spam_score
    ON documents (spam_score);
