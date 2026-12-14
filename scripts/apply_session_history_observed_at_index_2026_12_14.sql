-- Session-history observed-at index for the hourly observability anomaly scan.
--
-- The scan filters public.session_history on
-- COALESCE(end_time, start_time, created_at) >= NOW() - lookback, which
-- otherwise sequentially scans the whole table every run. This expression
-- index preserves the exact COALESCE semantics, including late end_time values.
--
-- Manual operator-run psql step only. Nothing executes it automatically at
-- request time, container startup, or alpha reload. CREATE INDEX CONCURRENTLY
-- requires running outside a transaction block, so this file has no
-- BEGIN/COMMIT. An existing or invalid index of the same name fails the build
-- for operator inspection instead of being reused or replaced.
--
--   psql --set=ON_ERROR_STOP=1 --dbname=aawm_tristore \
--     --file=scripts/apply_session_history_observed_at_index_2026_12_14.sql

\set ON_ERROR_STOP on

DO $$
BEGIN
    IF current_database() <> 'aawm_tristore' THEN
        RAISE EXCEPTION 'session-history-observed-at abort: target must be aawm_tristore, got %', current_database();
    END IF;
END
$$;

CREATE INDEX CONCURRENTLY session_history_observed_at_idx
    ON public.session_history ((COALESCE(end_time, start_time, created_at)) DESC);

-- Refresh planner statistics so the bounded range scan is costed accurately.
ANALYZE public.session_history;

SELECT pg_get_indexdef('public.session_history_observed_at_idx'::regclass) AS index_definition;
