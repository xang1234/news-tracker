-- migrate: no-transaction
-- Migration 048: indexes for array containment, the claim-embedding backlog,
-- and intel read-model filters. Additive and idempotent (IF NOT EXISTS).
-- Built CONCURRENTLY so writes continue during the build: the marker above
-- makes the runner run each statement outside a transaction, and it drops an
-- INVALID index left by a failed build before rebuilding it.

-- documents.theme_ids @> ARRAY[...]: theme documents, theme sentiment and
-- attribution, and theme-filtered claim retrieval.
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_documents_theme_ids_gin
    ON documents USING GIN (theme_ids);

-- ClaimRetrievalRepository.list_unembedded: the embedding backfill queue.
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_claims_unembedded
    ON news_intel.evidence_claims (created_at)
    WHERE embedding IS NULL AND status = 'active';

-- intel_pub.read_model: the list routes pre-filter dedupe IDs through these
-- expression indexes, then look the IDs' versions back up. Not partial on
-- purpose: the planner only reads expression statistics from full indexes, and
-- without them it misjudges the pre-filter and scans every claim.
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_assertion_dedupe_id
    ON intel_pub.read_model ((COALESCE(NULLIF(payload->>'assertion_id', ''), object_id)));

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_claim_dedupe_id
    ON intel_pub.read_model ((COALESCE(NULLIF(payload->>'claim_id', ''), object_id)));

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_payload_assertion_id
    ON intel_pub.read_model ((payload->>'assertion_id'));

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_payload_linked_assertion_id
    ON intel_pub.read_model ((payload->>'linked_assertion_id'));

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_payload_assertion_ids
    ON intel_pub.read_model USING GIN ((payload->'assertion_ids'));

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_payload_links
    ON intel_pub.read_model USING GIN ((payload->'links') jsonb_path_ops);

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_payload_subject_concept
    ON intel_pub.read_model ((payload->>'subject_concept_id'));

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_payload_object_concept
    ON intel_pub.read_model ((payload->>'object_concept_id'));

CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_read_model_payload_source_id
    ON intel_pub.read_model ((payload->>'source_id'));
