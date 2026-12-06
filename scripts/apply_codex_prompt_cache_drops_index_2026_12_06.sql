-- D1-802. Run outside a transaction on aawm_tristore as the table owner.
-- The view filters this namespace before expanding attempts from JSONB.
CREATE INDEX CONCURRENTLY IF NOT EXISTS session_history_codex_prompt_cache_env_idx
    ON public.session_history (litellm_environment)
    WHERE (metadata -> 'codex_prompt_cache_v1' ->> 'version') = '1';
