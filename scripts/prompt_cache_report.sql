-- Read-only PC16 prompt-cache report. One jsonb parameter, one column: report.
-- Primary scan is litellm_environment plus start_time in (since, until].
-- Null start_time is a count-only gap, bounded by created_at in (since, until].
-- Gap objects never carry call or session identifiers.
-- Lookbehind is a second start_time branch. A missing lookbehind predecessor is unknown.
-- end_time is never a scan predicate. Rates are sums over the measured population.
WITH params AS (
    SELECT CASE
        WHEN jsonb_typeof($1::jsonb) = 'object' THEN $1::jsonb
        ELSE '{}'::jsonb
    END AS raw
),
parsed AS (
    SELECT
        raw,
        CASE
            WHEN NULLIF(raw->>'since', '') IS NULL THEN NULL
            ELSE (raw->>'since')::timestamptz
        END AS since_ts,
        CASE
            WHEN NULLIF(raw->>'until', '') IS NULL THEN NULL
            ELSE (raw->>'until')::timestamptz
        END AS until_ts,
        NULLIF(raw->>'environment', '') AS environment,
        NULLIF(raw->>'since', '') AS since_text,
        NULLIF(raw->>'until', '') AS until_text,
        NULLIF(raw->>'provider', '') AS provider_filter,
        NULLIF(raw->>'model', '') AS model_filter,
        NULLIF(raw->>'endpoint', '') AS endpoint_filter,
        NULLIF(raw->>'alias', '') AS alias_filter,
        NULLIF(raw->>'account_scope', '') AS account_filter,
        NULLIF(raw->>'revision', '') AS revision_filter,
        NULLIF(raw->>'workload', '') AS workload_filter,
        NULLIF(raw->>'phase', '') AS phase_filter,
        NULLIF(raw->>'session_id', '') AS session_filter,
        NULLIF(raw->>'attempt_id', '') AS attempt_filter,
        COALESCE(NULLIF(raw->>'details', '')::boolean, FALSE) AS details_requested,
        LEAST(
            GREATEST(COALESCE(NULLIF(raw->>'limit', '')::integer, 50), 1),
            200
        ) AS detail_limit,
        LEAST(
            GREATEST(COALESCE(NULLIF(raw->>'group_limit', '')::integer, 1000), 1),
            2000
        ) AS group_limit,
        COALESCE(NULLIF(raw->>'lookbehind_seconds', '')::numeric, 1800) AS lookbehind_seconds,
        COALESCE(NULLIF(raw->>'comparison_gap_seconds', '')::numeric, 600) AS comparison_gap_seconds
    FROM params
),
bounds AS (
    SELECT
        parsed.*,
        (
            parsed.since_ts IS NOT NULL
            AND parsed.until_ts IS NOT NULL
            AND parsed.since_ts < parsed.until_ts
            AND parsed.until_ts - parsed.since_ts <= interval '31 days'
            AND parsed.environment IS NOT NULL
            AND parsed.lookbehind_seconds >= 0
            AND parsed.lookbehind_seconds <= 31 * 86400
            AND NOT EXISTS (
                SELECT 1
                FROM jsonb_each_text(parsed.raw) AS field(key, value)
                WHERE field.key IN (
                    'environment', 'provider', 'model', 'endpoint', 'alias',
                    'account_scope', 'revision', 'workload', 'phase',
                    'session_id', 'attempt_id'
                )
                  AND btrim(field.value) = ''
            )
        ) AS ok
    FROM parsed
),
window_rows AS MATERIALIZED (
    SELECT
        sh.id,
        sh.litellm_call_id,
        sh.session_id,
        sh.provider,
        sh.model,
        sh.inbound_model_alias,
        sh.call_type,
        sh.start_time,
        sh.end_time,
        sh.input_tokens,
        sh.cache_read_input_tokens,
        sh.provider_cache_status,
        sh.provider_cache_miss,
        sh.provider_cache_miss_reason,
        sh.response_cost_usd,
        sh.litellm_fork_version,
        sh.client_name,
        sh.client_user_agent,
        -- the scan keeps only metadata keys this statement reads.
        CASE
            WHEN sh.metadata IS NULL THEN NULL
            WHEN jsonb_typeof(sh.metadata) IS DISTINCT FROM 'object' THEN sh.metadata
            ELSE COALESCE((
                SELECT jsonb_object_agg(closed_key, sh.metadata -> closed_key)
                FROM unnest(ARRAY[
                    'mirrored_observation',
                    'attempt_id',
                    'logical_call_id',
                    'attempt_ordinal',
                    'dispatch_kind',
                    'terminal_outcome',
                    'user_api_key_request_route',
                    'grok_side_channel',
                    'pc16_cache_evidence_v1',
                    'codex_prompt_cache_v1',
                    'grok_prompt_cache_v1'
                ]::text[]) AS closed_key
                WHERE sh.metadata ? closed_key
            ), '{}'::jsonb)
        END AS metadata,
        sh.llm_upstream_elapsed_ms,
        sh.empty_completion_failure,
        sh.is_compact_summary,
        'window'::text AS scan_role
    FROM public.session_history AS sh
    CROSS JOIN bounds AS b
    WHERE b.ok
      AND sh.litellm_environment = b.environment
      AND sh.start_time > b.since_ts
      AND sh.start_time <= b.until_ts
      AND (b.session_filter IS NULL OR sh.session_id = b.session_filter)
),
null_start_count AS (
    SELECT COUNT(*) AS gap_count
    FROM public.session_history AS sh
    CROSS JOIN bounds AS b
    WHERE b.ok
      AND sh.litellm_environment = b.environment
      AND sh.created_at > b.since_ts
      AND sh.created_at <= b.until_ts
      AND sh.start_time IS NULL
      AND (b.session_filter IS NULL OR sh.session_id = b.session_filter)
),
lookbehind_rows AS MATERIALIZED (
    SELECT
        sh.id,
        sh.litellm_call_id,
        sh.session_id,
        sh.provider,
        sh.model,
        sh.inbound_model_alias,
        sh.call_type,
        sh.start_time,
        sh.end_time,
        sh.input_tokens,
        sh.cache_read_input_tokens,
        sh.provider_cache_status,
        sh.provider_cache_miss,
        sh.provider_cache_miss_reason,
        sh.response_cost_usd,
        sh.litellm_fork_version,
        sh.client_name,
        sh.client_user_agent,
        -- the scan keeps only metadata keys this statement reads.
        CASE
            WHEN sh.metadata IS NULL THEN NULL
            WHEN jsonb_typeof(sh.metadata) IS DISTINCT FROM 'object' THEN sh.metadata
            ELSE COALESCE((
                SELECT jsonb_object_agg(closed_key, sh.metadata -> closed_key)
                FROM unnest(ARRAY[
                    'mirrored_observation',
                    'attempt_id',
                    'logical_call_id',
                    'attempt_ordinal',
                    'dispatch_kind',
                    'terminal_outcome',
                    'user_api_key_request_route',
                    'grok_side_channel',
                    'pc16_cache_evidence_v1',
                    'codex_prompt_cache_v1',
                    'grok_prompt_cache_v1'
                ]::text[]) AS closed_key
                WHERE sh.metadata ? closed_key
            ), '{}'::jsonb)
        END AS metadata,
        sh.llm_upstream_elapsed_ms,
        sh.empty_completion_failure,
        sh.is_compact_summary,
        'lookbehind'::text AS scan_role
    FROM public.session_history AS sh
    CROSS JOIN bounds AS b
    WHERE b.ok
      AND sh.litellm_environment = b.environment
      AND sh.start_time > b.since_ts - make_interval(secs => b.lookbehind_seconds::double precision)
      AND sh.start_time <= b.since_ts
      AND (
          sh.session_id IN (
              SELECT DISTINCT window_rows.session_id
              FROM window_rows
              WHERE window_rows.session_id IS NOT NULL
          )
          OR EXISTS (
              SELECT 1
              FROM (
                  SELECT attempt.value AS evidence
                  FROM jsonb_each(
                      CASE
                          WHEN jsonb_typeof(sh.metadata->'pc16_cache_evidence_v1'->'attempts') = 'object'
                          THEN sh.metadata->'pc16_cache_evidence_v1'->'attempts'
                          ELSE '{}'::jsonb
                      END
                  ) AS attempt(key, value)
                  WHERE jsonb_typeof(attempt.value) = 'object'
                  UNION ALL
                  SELECT sh.metadata->'pc16_cache_evidence_v1' AS evidence
                  WHERE jsonb_typeof(sh.metadata->'pc16_cache_evidence_v1') = 'object'
                    AND jsonb_typeof(sh.metadata->'pc16_cache_evidence_v1'->'attempts') IS DISTINCT FROM 'object'
              ) AS candidate
              WHERE CASE
                  WHEN jsonb_typeof(candidate.evidence->'started_at') = 'number'
                   AND (candidate.evidence->>'started_at')::numeric >= 0
                  THEN to_timestamp((candidate.evidence->>'started_at')::numeric)
                  WHEN jsonb_typeof(candidate.evidence->'started_at') = 'string'
                   AND btrim(candidate.evidence->>'started_at') ~ '^[0-9]+(\.[0-9]+)?$'
                  THEN to_timestamp(btrim(candidate.evidence->>'started_at')::numeric)
                  ELSE NULL
              END > b.since_ts
                AND CASE
                  WHEN jsonb_typeof(candidate.evidence->'started_at') = 'number'
                   AND (candidate.evidence->>'started_at')::numeric >= 0
                  THEN to_timestamp((candidate.evidence->>'started_at')::numeric)
                  WHEN jsonb_typeof(candidate.evidence->'started_at') = 'string'
                   AND btrim(candidate.evidence->>'started_at') ~ '^[0-9]+(\.[0-9]+)?$'
                  THEN to_timestamp(btrim(candidate.evidence->>'started_at')::numeric)
                  ELSE NULL
              END <= b.until_ts
          )
      )
      AND (b.session_filter IS NULL OR sh.session_id = b.session_filter)
),
session_floor AS (
    SELECT
        seeds.session_id,
        COALESCE(older.has_older, FALSE) AS has_older
    FROM (
        SELECT DISTINCT window_rows.session_id
        FROM window_rows
        WHERE window_rows.session_id IS NOT NULL
        UNION
        SELECT DISTINCT lookbehind_rows.session_id
        FROM lookbehind_rows
        WHERE lookbehind_rows.session_id IS NOT NULL
    ) AS seeds
    CROSS JOIN bounds AS b
    LEFT JOIN LATERAL (
        SELECT TRUE AS has_older
        FROM public.session_history AS sh
        WHERE sh.session_id = seeds.session_id
          AND sh.litellm_environment = b.environment
          AND sh.start_time IS NOT NULL
          AND COALESCE(sh.start_time, sh.created_at) <= b.since_ts - make_interval(secs => b.lookbehind_seconds::double precision)
        LIMIT 1
    ) AS older ON TRUE
),
combined AS NOT MATERIALIZED (
    SELECT * FROM window_rows
    UNION ALL
    SELECT * FROM lookbehind_rows
),
scanned_floor AS (
    SELECT combined.session_id, MIN(combined.start_time) AS first_start
    FROM combined
    WHERE combined.session_id IS NOT NULL
      AND combined.start_time IS NOT NULL
    GROUP BY combined.session_id
),
evidence_root AS (
    SELECT
        combined.*,
        CASE
            WHEN evidence_raw.raw_object IS NULL THEN NULL
            WHEN jsonb_typeof(evidence_raw.raw_object->'schema_version') = 'number'
             AND (evidence_raw.raw_object->>'schema_version')::numeric = 1
            THEN evidence_raw.raw_object
            WHEN jsonb_typeof(evidence_raw.raw_object->'schema_version') = 'string'
             AND btrim(evidence_raw.raw_object->>'schema_version') ~ '^[+-]?[0-9]+(\.[0-9]+)?$'
             AND btrim(evidence_raw.raw_object->>'schema_version')::numeric = 1
            THEN evidence_raw.raw_object
            ELSE NULL
        END AS evidence_root,
        CASE
            WHEN jsonb_typeof(COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1') = 'object'
             AND jsonb_typeof((COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1')->'attempts') = 'object'
            THEN (
                SELECT COUNT(*)
                FROM jsonb_each((COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1')->'attempts') AS attempt(key, value)
                WHERE jsonb_typeof(attempt.value) = 'object'
            )
            ELSE 0
        END AS attempt_map_size,
        CASE
            WHEN jsonb_typeof(COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1') = 'object'
             AND jsonb_typeof((COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1')->'attempts') = 'object'
            THEN (
                SELECT COUNT(*)
                FROM jsonb_each((COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1')->'attempts') AS attempt(key, value)
                WHERE jsonb_typeof(attempt.value) = 'object'
                  AND (
                      jsonb_typeof(attempt.value->'started_at') = 'number'
                      OR (
                          jsonb_typeof(attempt.value->'started_at') = 'string'
                          AND btrim(attempt.value->>'started_at') ~ '^[0-9]+(\.[0-9]+)?$'
                      )
                  )
            )
            ELSE 0
        END AS attempts_with_clock,
        CASE
            WHEN jsonb_typeof(COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1') = 'object'
             AND jsonb_typeof((COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1')->'attempts') = 'object'
            THEN (
                SELECT COUNT(*)
                FROM jsonb_each((COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1')->'attempts') AS attempt(key, value)
                WHERE jsonb_typeof(attempt.value) = 'object'
                  AND (
                      attempt.value ? 'started_at'
                      OR attempt.value ? 'completed_at'
                  )
            )
            ELSE 0
        END AS attempts_with_clock_key
    FROM combined
    CROSS JOIN LATERAL (
        SELECT CASE
            WHEN jsonb_typeof(COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1') = 'object'
            THEN COALESCE(combined.metadata, '{}'::jsonb)->'pc16_cache_evidence_v1'
            ELSE NULL
        END AS raw_object
    ) AS evidence_raw
),
annotated AS (
    SELECT
        evidence_root.*,
        expanded.evidence,
        expanded.attempt_conflict
    FROM evidence_root
    CROSS JOIN LATERAL (
        SELECT
            attempt.evidence,
            COALESCE(
                evidence_root.evidence_root->'conflicts'->attempt.attempt_key = 'true'::jsonb,
                FALSE
            ) AS attempt_conflict
        FROM (
            SELECT
                attempt.key AS attempt_key,
                CASE
                    WHEN NULLIF(attempt.value->>'attempt_id', '') IS NULL
                     AND NULLIF(attempt.key, '') IS NOT NULL
                    THEN attempt.value || jsonb_build_object('attempt_id', attempt.key)
                    ELSE attempt.value
                END AS evidence
            FROM jsonb_each(
                CASE
                    WHEN jsonb_typeof(evidence_root.evidence_root->'attempts') = 'object'
                    THEN evidence_root.evidence_root->'attempts'
                    ELSE '{}'::jsonb
                END
            ) AS attempt(key, value)
            WHERE jsonb_typeof(evidence_root.evidence_root->'attempts') = 'object'
              AND jsonb_typeof(attempt.value) = 'object'
            UNION ALL
            SELECT
                COALESCE(evidence_root.evidence_root->>'attempt_id', '') AS attempt_key,
                evidence_root.evidence_root AS evidence
            WHERE evidence_root.evidence_root IS NULL
               OR jsonb_typeof(evidence_root.evidence_root->'attempts') IS DISTINCT FROM 'object'
        ) AS attempt
    ) AS expanded
),
keyed AS (
    SELECT
        annotated.*,
        (
            COALESCE(
                annotated.evidence->'mirrored_observation',
                annotated.metadata->'mirrored_observation',
                'false'::jsonb
            ) = 'true'::jsonb
            OR lower(COALESCE(
                annotated.evidence->>'mirrored_observation',
                annotated.metadata->>'mirrored_observation',
                ''
            )) IN ('true', 't', '1')
        ) AS mirrored,
        COALESCE(
            NULLIF(annotated.evidence->>'attempt_id', ''),
            NULLIF(annotated.metadata->>'attempt_id', ''),
            CASE
                WHEN NULLIF(COALESCE(
                    annotated.evidence->>'logical_call_id',
                    annotated.metadata->>'logical_call_id'
                ), '') IS NOT NULL
                 AND NULLIF(COALESCE(
                    annotated.evidence->>'attempt_ordinal',
                    annotated.metadata->>'attempt_ordinal'
                ), '') IS NOT NULL
                THEN CONCAT_WS(
                    '#',
                    COALESCE(annotated.evidence->>'logical_call_id', annotated.metadata->>'logical_call_id'),
                    COALESCE(annotated.evidence->>'attempt_ordinal', annotated.metadata->>'attempt_ordinal'),
                    COALESCE(
                        NULLIF(annotated.evidence->>'dispatch_kind', ''),
                        NULLIF(annotated.metadata->>'dispatch_kind', ''),
                        'primary'
                    )
                )
            END,
            NULLIF(annotated.litellm_call_id, ''),
            'row:' || annotated.id::text
        ) AS attempt_key,
        CASE
            WHEN annotated.evidence->'account_scope'->>'status' = 'trustworthy'
             AND NULLIF(annotated.evidence->'account_scope'->>'scope_digest', '') IS NOT NULL
            THEN annotated.evidence->'account_scope'->>'scope_digest'
            ELSE COALESCE(
                codex_pick.account_hash,
                CASE
                    WHEN jsonb_typeof(annotated.metadata->'codex_prompt_cache_v1'->'attempts') IS DISTINCT FROM 'object'
                    THEN NULLIF(annotated.metadata #>> '{codex_prompt_cache_v1,account_hash}', '')
                    ELSE NULL
                END
            )
        END AS dedup_account,
        codex_pick.ordinal AS codex_attempt_ordinal
    FROM annotated
    LEFT JOIN LATERAL (
        SELECT
            NULLIF(picked.value->>'account_hash', '') AS account_hash,
            CASE
                WHEN picked.key ~ '^[0-9]+$' THEN picked.key::integer
                ELSE NULL
            END AS ordinal
        FROM jsonb_each(
            CASE
                WHEN jsonb_typeof(annotated.metadata->'codex_prompt_cache_v1'->'attempts') = 'object'
                THEN annotated.metadata->'codex_prompt_cache_v1'->'attempts'
                ELSE '{}'::jsonb
            END
        ) AS picked(key, value)
        CROSS JOIN LATERAL (
            SELECT COUNT(*) AS attempt_count
            FROM jsonb_each(
                CASE
                    WHEN jsonb_typeof(annotated.metadata->'codex_prompt_cache_v1'->'attempts') = 'object'
                    THEN annotated.metadata->'codex_prompt_cache_v1'->'attempts'
                    ELSE '{}'::jsonb
                END
            ) AS sized(key, value)
            WHERE jsonb_typeof(sized.value) = 'object'
        ) AS sized
        WHERE jsonb_typeof(picked.value) = 'object'
          AND (
              (
                  COALESCE(annotated.evidence->>'attempt_ordinal', '') ~ '^[0-9]+$'
                  AND picked.key = annotated.evidence->>'attempt_ordinal'
                  AND (
                      NULLIF(picked.value->>'ordinal', '') IS NULL
                      OR picked.value->>'ordinal' = picked.key
                  )
                  AND (
                      NULLIF(picked.value->>'litellm_call_id', '') IS NULL
                      OR NULLIF(picked.value->>'litellm_call_id', '') = NULLIF(annotated.litellm_call_id, '')
                  )
              )
              OR (
                  COALESCE(annotated.evidence->>'attempt_ordinal', '') !~ '^[0-9]+$'
                  AND sized.attempt_count = 1
              )
          )
    ) AS codex_pick ON TRUE
),
scoped AS (
    SELECT
        keyed.*,
        CONCAT_WS(
            '|',
            COALESCE(NULLIF(keyed.evidence->>'resolved_provider', ''), NULLIF(keyed.provider, ''), ''),
            COALESCE(NULLIF(keyed.evidence->>'wire_model', ''), NULLIF(keyed.model, ''), ''),
            COALESCE(
                NULLIF(keyed.evidence->>'endpoint', ''),
                NULLIF(keyed.metadata->>'user_api_key_request_route', ''),
                NULLIF(keyed.call_type, ''),
                ''
            ),
            COALESCE(keyed.dedup_account, 'row:' || keyed.id::text),
            CASE
                WHEN keyed.session_id IS NULL THEN 'session-row:' || keyed.id::text
                ELSE 'session:' || keyed.session_id
            END,
            keyed.attempt_key
        ) AS dedup_key
    FROM keyed
),
deduped AS (
    SELECT DISTINCT ON (scoped.dedup_key)
        scoped.*
    FROM scoped
    WHERE NOT scoped.mirrored
    ORDER BY
        scoped.dedup_key,
        CASE WHEN scoped.scan_role = 'window' THEN 0 ELSE 1 END,
        scoped.start_time ASC NULLS LAST,
        scoped.id ASC
),
features AS (
    SELECT
        deduped.*,
        b.since_ts,
        b.until_ts,
        b.comparison_gap_seconds,
        b.provider_filter,
        b.model_filter,
        b.endpoint_filter,
        b.alias_filter,
        b.account_filter,
        b.revision_filter,
        b.workload_filter,
        b.phase_filter,
        b.attempt_filter,
        CASE
            WHEN deduped.evidence IS NULL THEN NULL
            ELSE COALESCE(
                CASE
                    WHEN jsonb_typeof(deduped.evidence->'classification') = 'object'
                    THEN deduped.evidence->'classification'
                    ELSE '{}'::jsonb
                END,
                '{}'::jsonb
            ) || COALESCE((
                SELECT jsonb_object_agg(field.key, field.value)
                FROM jsonb_each(
                    jsonb_build_object(
                        'workload', deduped.evidence->'workload',
                        'phase', deduped.evidence->'phase',
                        'first_followup', deduped.evidence->'first_followup',
                        'workload_source', deduped.evidence->'workload_source',
                        'workload_reason', deduped.evidence->'workload_reason',
                        'workload_confidence', deduped.evidence->'workload_confidence',
                        'session_relation', deduped.evidence->'session_relation'
                    )
                ) AS field(key, value)
                WHERE jsonb_typeof(field.value) IS DISTINCT FROM 'null'
            ), '{}'::jsonb)
        END AS classification,
        CASE
            WHEN jsonb_typeof(deduped.evidence->'comparison') = 'object'
            THEN deduped.evidence->'comparison'
            ELSE NULL
        END AS comparison,
        NULLIF(deduped.evidence->>'attempt_id', '') AS attempt_id,
        NULLIF(deduped.evidence->>'logical_call_id', '') AS logical_call_id,
        COALESCE(
            NULLIF(deduped.evidence->>'dispatch_kind', ''),
            NULLIF(deduped.metadata->>'dispatch_kind', '')
        ) AS dispatch_kind,
        COALESCE(
            NULLIF(deduped.evidence->>'terminal_outcome', ''),
            NULLIF(deduped.metadata->>'terminal_outcome', '')
        ) AS terminal_outcome,
        deduped.evidence->'cached_read'->>'state' AS cached_state,
        deduped.evidence->'cached_read'->>'presence' AS cached_presence,
        CASE
            WHEN jsonb_typeof(deduped.evidence->'cached_read'->'count') = 'number'
            THEN (deduped.evidence->'cached_read'->>'count')::numeric
            ELSE NULL
        END AS cached_count,
        deduped.evidence->'input'->>'presence' AS input_presence,
        CASE
            WHEN jsonb_typeof(deduped.evidence->'input'->'count') = 'number'
            THEN (deduped.evidence->'input'->>'count')::numeric
            ELSE NULL
        END AS input_count_native,
        deduped.evidence->'cache_write'->>'presence' AS write_presence_native,
        CASE
            WHEN jsonb_typeof(deduped.evidence->'cache_write'->'count') = 'number'
            THEN (deduped.evidence->'cache_write'->>'count')::numeric
            ELSE NULL
        END AS write_count_native,
        CASE
            WHEN jsonb_typeof(deduped.evidence->'started_at') = 'number'
             AND (deduped.evidence->>'started_at')::numeric >= 0
            THEN (deduped.evidence->>'started_at')::numeric
            WHEN jsonb_typeof(deduped.evidence->'started_at') = 'string'
             AND btrim(deduped.evidence->>'started_at') ~ '^[0-9]+(\.[0-9]+)?$'
            THEN btrim(deduped.evidence->>'started_at')::numeric
            ELSE NULL
        END AS started_epoch,
        CASE
            WHEN jsonb_typeof(deduped.evidence->'completed_at') = 'number'
             AND (deduped.evidence->>'completed_at')::numeric >= 0
            THEN (deduped.evidence->>'completed_at')::numeric
            WHEN jsonb_typeof(deduped.evidence->'completed_at') = 'string'
             AND btrim(deduped.evidence->>'completed_at') ~ '^[0-9]+(\.[0-9]+)?$'
            THEN btrim(deduped.evidence->>'completed_at')::numeric
            ELSE NULL
        END AS completed_epoch,
        CASE
            WHEN jsonb_typeof(deduped.evidence->'started_at') = 'number'
              OR (
                  jsonb_typeof(deduped.evidence->'started_at') = 'string'
                  AND btrim(deduped.evidence->>'started_at') ~ '^[0-9]+(\.[0-9]+)?$'
              )
            THEN to_timestamp(
                CASE
                    WHEN jsonb_typeof(deduped.evidence->'started_at') = 'number'
                    THEN (deduped.evidence->>'started_at')::numeric
                    ELSE btrim(deduped.evidence->>'started_at')::numeric
                END
            )
            WHEN deduped.evidence IS NULL THEN deduped.start_time
            WHEN COALESCE(deduped.evidence ? 'started_at', FALSE) THEN NULL
            WHEN COALESCE(deduped.attempt_map_size, 0) > 1
             AND (
                COALESCE(deduped.attempts_with_clock, 0) > 0
                OR COALESCE(deduped.attempts_with_clock_key, 0) > 0
             )
            THEN NULL
            ELSE deduped.start_time
        END AS dispatch_ts,
        CASE
            WHEN jsonb_typeof(deduped.evidence->'completed_at') = 'number'
              OR (
                  jsonb_typeof(deduped.evidence->'completed_at') = 'string'
                  AND btrim(deduped.evidence->>'completed_at') ~ '^[0-9]+(\.[0-9]+)?$'
              )
            THEN to_timestamp(
                CASE
                    WHEN jsonb_typeof(deduped.evidence->'completed_at') = 'number'
                    THEN (deduped.evidence->>'completed_at')::numeric
                    ELSE btrim(deduped.evidence->>'completed_at')::numeric
                END
            )
            WHEN deduped.evidence IS NULL THEN deduped.end_time
            WHEN COALESCE(deduped.evidence ? 'completed_at', FALSE) THEN NULL
            WHEN COALESCE(deduped.attempt_map_size, 0) > 1
             AND (
                COALESCE(deduped.attempts_with_clock, 0) > 0
                OR COALESCE(deduped.attempts_with_clock_key, 0) > 0
             )
            THEN NULL
            ELSE deduped.end_time
        END AS complete_ts
    FROM deduped
    CROSS JOIN bounds AS b
),
classed AS (
    SELECT
        features.*,
        COALESCE(
            NULLIF(features.evidence->>'resolved_provider', ''),
            NULLIF(features.provider, '')
        ) AS provider_name,
        COALESCE(
            NULLIF(features.evidence->>'wire_model', ''),
            NULLIF(features.model, '')
        ) AS model_name,
        COALESCE(
            NULLIF(features.evidence->>'endpoint', ''),
            NULLIF(features.metadata->>'user_api_key_request_route', ''),
            NULLIF(features.call_type, '')
        ) AS endpoint_name,
        CASE
            WHEN features.evidence IS NOT NULL THEN NULLIF(features.evidence->>'alias', '')
            ELSE NULLIF(features.inbound_model_alias, '')
        END AS alias_name,
        features.dedup_account AS account_scope,
        NULLIF(features.metadata #>> '{codex_prompt_cache_v1,predecessor,litellm_call_id}', '') AS codex_pred_call_id,
        CASE
            WHEN COALESCE(features.metadata #>> '{codex_prompt_cache_v1,predecessor,ordinal}', '') ~ '^[0-9]+$'
            THEN (features.metadata #>> '{codex_prompt_cache_v1,predecessor,ordinal}')::integer
            ELSE NULL
        END AS codex_pred_ordinal,
        COALESCE(
            CASE
                WHEN COALESCE(features.evidence->>'attempt_ordinal', '') ~ '^[0-9]+$'
                THEN (features.evidence->>'attempt_ordinal')::integer
                ELSE NULL
            END,
            features.codex_attempt_ordinal
        ) AS attempt_ordinal,
        (
            (
                features.dispatch_ts IS NOT NULL
                AND features.dispatch_ts > features.since_ts
                AND features.dispatch_ts <= features.until_ts
            )
            OR (
                features.dispatch_ts IS NULL
                AND features.start_time IS NOT NULL
                AND features.start_time > features.since_ts
                AND features.start_time <= features.until_ts
                AND (
                    COALESCE(
                        NULLIF(features.evidence->>'dispatch_kind', ''),
                        NULLIF(features.metadata->>'dispatch_kind', '')
                    ) = 'reservation'
                    OR COALESCE(
                        NULLIF(features.evidence->>'terminal_outcome', ''),
                        NULLIF(features.metadata->>'terminal_outcome', '')
                    ) = 'unsent'
                )
            )
        ) AS in_window,
        COALESCE(
            NULLIF(features.evidence->>'deployed_revision', ''),
            NULLIF(features.litellm_fork_version, '')
        ) AS revision_name,
        CASE
            WHEN features.evidence IS NULL THEN 'unknown'
            WHEN features.classification->>'workload_source' = 'inferred'
             AND (
                NULLIF(features.classification->>'workload_reason', '') IS NULL
                OR features.classification->>'workload_confidence' NOT IN ('high', 'low')
             ) THEN 'unknown'
            WHEN features.classification->>'workload' IN (
                'ordinary', 'subagent', 'auto_review', 'memory', 'validation', 'synthetic', 'unknown'
            ) THEN features.classification->>'workload'
            ELSE 'unknown'
        END AS workload_name,
        CASE
            WHEN features.evidence IS NULL THEN NULL
            WHEN features.classification->>'workload_source' = 'inferred'
             AND NULLIF(features.classification->>'workload_reason', '') IS NOT NULL
             AND features.classification->>'workload_confidence' IN ('high', 'low')
            THEN 'inferred'
            WHEN features.classification->>'workload_source' IN ('trusted_launch', 'ingress')
            THEN features.classification->>'workload_source'
            ELSE NULL
        END AS workload_source_name,
        CASE
            WHEN features.classification->>'phase' IN (
                'cold', 'warm', 'compaction', 'post_compaction', 'overlap', 'unknown'
            ) THEN features.classification->>'phase'
            ELSE NULL
        END AS producer_phase,
        CASE
            WHEN jsonb_typeof(features.classification->'first_followup') = 'boolean'
            THEN (features.classification->>'first_followup')::boolean
            ELSE NULL
        END AS explicit_ff,
        NULLIF(features.comparison->>'reason', '') AS comp_reason,
        NULLIF(features.comparison->>'predecessor_attempt_id', '') AS wanted_pred,
        CASE
            WHEN features.evidence IS NULL THEN 'historical'
            WHEN features.comparison->>'availability' = 'available'
             AND COALESCE(features.comparison->>'reason', '') NOT IN (
                'scope_mismatch', 'identity_unavailable', 'retry', 'fallback', 'parallel_branch'
             )
             AND NULLIF(features.comparison->>'predecessor_attempt_id', '') IS NOT NULL
            THEN 'producer'
            ELSE 'none'
        END AS link_mode,
        CASE
            WHEN features.evidence IS NULL THEN 'low'
            ELSE 'high'
        END AS history_confidence,
        CASE
            WHEN features.evidence IS NULL THEN 'missing_producer_evidence'
            ELSE NULLIF(BTRIM(features.classification->>'workload_reason'), '')
        END AS history_reason,
        CASE
            WHEN features.evidence IS NULL THEN 'historical'
            ELSE 'producer'
        END AS row_estimate_quality,
        CASE
            WHEN jsonb_typeof(features.evidence->'paid') = 'boolean' THEN features.evidence->>'paid'
            WHEN jsonb_typeof(features.evidence->'route') = 'object'
             AND jsonb_typeof(features.evidence->'route'->'paid') = 'boolean'
            THEN features.evidence->'route'->>'paid'
            WHEN features.evidence->>'tier' = 'paid' THEN 'true'
            WHEN features.evidence->>'tier' = 'free' THEN 'false'
            ELSE NULL
        END AS paid_state,
        (
            POSITION(':free' IN COALESCE(
                NULLIF(features.evidence->>'wire_model', ''),
                NULLIF(features.model, ''),
                ''
            )) > 0
        ) AS free_route,
        (
            lower(COALESCE(
                NULLIF(features.evidence->>'resolved_provider', ''),
                NULLIF(features.provider, ''),
                ''
            )) IN ('xai', 'grok')
            AND (
                lower(COALESCE(features.client_name, '')) LIKE '%codex%'
                OR lower(COALESCE(features.client_user_agent, '')) LIKE '%codex%'
                OR lower(COALESCE(features.evidence->>'route', '')) LIKE '%codex%'
                OR lower(COALESCE(features.metadata->>'user_api_key_request_route', '')) LIKE '%codex%'
                OR lower(COALESCE(features.call_type, '')) LIKE '%codex%'
            )
        ) AS codex_via_grok,
        CASE
            WHEN COALESCE(
                NULLIF(features.evidence->>'dispatch_kind', ''),
                NULLIF(features.metadata->>'dispatch_kind', '')
            ) = 'reservation'
              OR COALESCE(
                NULLIF(features.evidence->>'terminal_outcome', ''),
                NULLIF(features.metadata->>'terminal_outcome', '')
            ) = 'unsent'
            THEN 'unsent'
            WHEN features.cached_state = 'proxy_response_cache'
              OR features.evidence->>'native_state' = 'proxy_response_cache'
            THEN 'proxy'
            WHEN COALESCE(features.metadata->'grok_side_channel', 'false'::jsonb) = 'true'::jsonb
              OR lower(COALESCE(features.metadata->>'grok_side_channel', '')) IN ('true', 't', '1')
              OR COALESCE(features.metadata->'grok_prompt_cache_v1'->'side_channel', 'false'::jsonb) = 'true'::jsonb
              OR lower(COALESCE(features.metadata->'grok_prompt_cache_v1'->>'side_channel', '')) IN ('true', 't', '1')
              OR COALESCE(features.classification->'timing_only_side_channel', 'false'::jsonb) = 'true'::jsonb
            THEN 'timing_only'
            WHEN lower(COALESCE(features.call_type, '')) ~ '^(a|async_)?(embedding|image|rerank|moderation|transcription|speech|ocr|search|wait_accounting)($|_)'
            THEN 'non_generation'
            WHEN COALESCE(
                NULLIF(features.evidence->>'terminal_outcome', ''),
                NULLIF(features.metadata->>'terminal_outcome', '')
            ) = 'incomplete'
            THEN 'incomplete'
            WHEN COALESCE(
                NULLIF(features.evidence->>'dispatch_kind', ''),
                NULLIF(features.metadata->>'dispatch_kind', '')
            ) = 'retry' THEN 'retry'
            WHEN COALESCE(
                NULLIF(features.evidence->>'dispatch_kind', ''),
                NULLIF(features.metadata->>'dispatch_kind', '')
            ) = 'fallback' THEN 'fallback'
            WHEN COALESCE(
                NULLIF(features.evidence->>'terminal_outcome', ''),
                NULLIF(features.metadata->>'terminal_outcome', '')
            ) IN ('failed', 'cancelled', 'error')
              OR features.empty_completion_failure IS TRUE
            THEN 'failed'
            WHEN features.complete_ts IS NULL
             AND (
                NULLIF(features.call_type, '') IS NOT NULL
                OR NULLIF(features.evidence->>'attempt_id', '') IS NOT NULL
                OR NULLIF(features.evidence->>'dispatch_kind', '') IS NOT NULL
                OR NULLIF(features.metadata->>'dispatch_kind', '') IS NOT NULL
                OR NULLIF(features.evidence->>'terminal_outcome', '') IS NOT NULL
                OR NULLIF(features.metadata->>'terminal_outcome', '') IS NOT NULL
                OR NULLIF(features.provider_cache_status, '') IS NOT NULL
                OR features.evidence IS NOT NULL
             )
            THEN 'incomplete'
            WHEN features.complete_ts IS NULL THEN 'unconfirmed'
            ELSE 'sent'
        END AS attempt_class,
        CASE
            WHEN features.evidence IS NULL THEN 'column'
            WHEN features.cached_state IN ('unsupported', 'ineligible')
              OR features.cached_presence IN ('unsupported', 'ineligible')
            THEN NULL
            WHEN (
                features.cached_presence = 'present'
                AND features.cached_count IS NOT NULL
            ) OR features.cached_state = 'explicit_zero'
            THEN 'native'
            WHEN COALESCE(features.attempt_map_size, 0) <= 1
             AND COALESCE(features.cache_read_input_tokens, 0) > 0
             AND lower(COALESCE(
                NULLIF(features.evidence->>'resolved_provider', ''),
                NULLIF(features.provider, ''),
                ''
             )) IN ('xai', 'grok')
             AND features.cached_count IS NULL
             AND COALESCE(features.cached_state, 'missing') IN ('missing', 'absent')
             AND COALESCE(features.cached_presence, 'missing') IN ('missing', 'absent')
             AND (
                features.provider_cache_status = 'partial_cache_hit'
                OR (
                    features.provider_cache_status = 'hit'
                    AND features.provider_cache_miss IS TRUE
                    AND features.provider_cache_miss_reason = 'partial_cache_hit'
                )
             )
            THEN 'column'
            ELSE NULL
        END AS token_source
    FROM features
),
measured AS MATERIALIZED (
    SELECT
        classed.id,
        classed.litellm_call_id,
        classed.session_id,
        classed.provider,
        classed.model,
        classed.inbound_model_alias,
        classed.call_type,
        classed.start_time,
        classed.end_time,
        classed.input_tokens,
        classed.cache_read_input_tokens,
        classed.provider_cache_status,
        classed.provider_cache_miss,
        classed.provider_cache_miss_reason,
        classed.response_cost_usd,
        classed.litellm_fork_version,
        classed.client_name,
        classed.client_user_agent,
        classed.llm_upstream_elapsed_ms,
        classed.empty_completion_failure,
        classed.is_compact_summary,
        classed.scan_role,
        classed.attempt_map_size,
        classed.attempts_with_clock,
        classed.attempts_with_clock_key,
        (classed.evidence IS NULL) AS evidence_missing,
        classed.attempt_conflict,
        classed.mirrored,
        classed.attempt_key,
        classed.dedup_account,
        classed.codex_attempt_ordinal,
        classed.dedup_key,
        classed.since_ts,
        classed.until_ts,
        classed.comparison_gap_seconds,
        classed.provider_filter,
        classed.model_filter,
        classed.endpoint_filter,
        classed.alias_filter,
        classed.account_filter,
        classed.revision_filter,
        classed.workload_filter,
        classed.phase_filter,
        classed.attempt_filter,
        classed.classification->>'session_relation' AS session_relation,
        classed.comparison,
        classed.attempt_id,
        classed.logical_call_id,
        classed.dispatch_kind,
        classed.terminal_outcome,
        classed.cached_state,
        classed.cached_presence,
        classed.cached_count,
        classed.input_presence,
        classed.input_count_native,
        classed.write_presence_native,
        classed.write_count_native,
        classed.started_epoch,
        classed.completed_epoch,
        classed.dispatch_ts,
        classed.complete_ts,
        classed.provider_name,
        classed.model_name,
        classed.endpoint_name,
        classed.alias_name,
        classed.account_scope,
        classed.codex_pred_call_id,
        classed.codex_pred_ordinal,
        classed.attempt_ordinal,
        classed.in_window,
        classed.revision_name,
        classed.workload_name,
        classed.workload_source_name,
        classed.producer_phase,
        classed.explicit_ff,
        classed.comp_reason,
        classed.wanted_pred,
        classed.link_mode,
        classed.history_confidence,
        classed.history_reason,
        classed.row_estimate_quality,
        classed.paid_state,
        classed.free_route,
        classed.codex_via_grok,
        classed.attempt_class,
        classed.token_source,
        (
            classed.attempt_class IN ('sent', 'retry', 'fallback', 'failed')
            AND classed.dispatch_ts IS NOT NULL
        ) AS is_send,
        (classed.alias_name IS NULL AND NOT classed.codex_via_grok) AS direct_route,
        (classed.alias_name IS NOT NULL) AS aliased_route,
        (
            classed.workload_name = 'ordinary'
            AND classed.attempt_class = 'sent'
            AND classed.workload_source_name IN ('trusted_launch', 'ingress')
        ) AS baseline,
        CASE
            WHEN classed.attempt_class <> 'sent' THEN 'unmeasured'
            WHEN classed.cached_state IN ('cache_creation', 'proxy_response_cache') THEN 'ineligible'
            WHEN classed.cached_state IN ('unsupported', 'ineligible')
              OR classed.cached_presence IN ('unsupported', 'ineligible')
            THEN 'ineligible'
            WHEN classed.token_source = 'native' AND classed.cached_count > 0 THEN 'hit'
            WHEN classed.token_source = 'native'
             AND classed.cached_presence = 'present'
             AND classed.cached_state = 'explicit_zero'
             AND classed.cached_count = 0
            THEN 'miss'
            WHEN classed.token_source = 'native' THEN 'unknown'
            WHEN classed.token_source = 'column' AND classed.cache_read_input_tokens > 0 THEN 'hit'
            WHEN classed.token_source = 'column'
             AND classed.provider_cache_status IN ('unsupported', 'ineligible')
            THEN 'ineligible'
            WHEN classed.token_source = 'column'
             AND classed.provider_cache_status = 'miss'
             AND classed.provider_cache_miss IS TRUE
             AND NULLIF(BTRIM(classed.provider_cache_miss_reason), '') IS NOT NULL
             AND classed.cache_read_input_tokens = 0
            THEN 'miss'
            ELSE 'unknown'
        END AS outcome,
        (
            (classed.token_source = 'native' AND classed.input_count_native IS NOT NULL)
            OR (classed.token_source = 'column' AND classed.input_tokens IS NOT NULL)
        ) AS input_present,
        CASE classed.token_source
            WHEN 'native' THEN classed.input_count_native
            WHEN 'column' THEN classed.input_tokens::numeric
            ELSE NULL
        END AS input_count,
        (
            (classed.token_source = 'native' AND classed.cached_count IS NOT NULL)
            OR (classed.token_source = 'column' AND classed.cache_read_input_tokens IS NOT NULL)
        ) AS read_present,
        CASE classed.token_source
            WHEN 'native' THEN classed.cached_count
            WHEN 'column' THEN classed.cache_read_input_tokens::numeric
            ELSE NULL
        END AS read_count,
        CASE
            WHEN classed.evidence IS NOT NULL
            THEN classed.write_presence_native = 'present' AND classed.write_count_native IS NOT NULL
            ELSE FALSE
        END AS write_present,
        CASE
            WHEN classed.evidence IS NOT NULL THEN classed.write_count_native
            ELSE NULL
        END AS write_count,
        COALESCE(
            NULLIF(classed.attempt_id, ''),
            NULLIF(classed.logical_call_id, ''),
            NULLIF(classed.litellm_call_id, ''),
            classed.id::text
        ) AS call_id,
        (
            classed.evidence IS NOT NULL
            AND classed.comparison->>'availability' = 'available'
        ) AS prefix_known,
        (
            classed.evidence IS NOT NULL
            AND classed.comparison->>'availability' = 'available'
            AND (
                classed.comparison->'append_only' = 'false'::jsonb
                OR jsonb_typeof(classed.comparison->'first_changed_position') = 'number'
                OR EXISTS (
                    SELECT 1
                    FROM jsonb_each_text(
                        CASE
                            WHEN jsonb_typeof(classed.comparison->'fields') = 'object'
                            THEN classed.comparison->'fields'
                            ELSE '{}'::jsonb
                        END
                    ) AS field(key, value)
                    WHERE field.value IN ('changed', 'new', 'removed')
                )
            )
        ) AS prefix_changed
    FROM classed
),
send_lag AS (
    SELECT
        measured.id,
        measured.attempt_id,
        CASE
            WHEN measured.session_id IS NULL THEN NULL
            ELSE LAG(measured.id) OVER attempt_order
        END AS prior_send_id,
        CASE
            WHEN measured.session_id IS NULL THEN NULL
            ELSE LAG(measured.attempt_id) OVER attempt_order
        END AS prior_attempt_id
    FROM measured
    WHERE measured.is_send
    WINDOW attempt_order AS (
        PARTITION BY measured.session_id
        ORDER BY
            measured.dispatch_ts,
            measured.attempt_ordinal ASC NULLS LAST,
            measured.id,
            measured.attempt_id
    )
),
with_lag AS (
    SELECT
        measured.*,
        send_lag.prior_send_id,
        send_lag.prior_attempt_id
    FROM measured
    LEFT JOIN send_lag
      ON send_lag.id = measured.id
     AND send_lag.attempt_id IS NOT DISTINCT FROM measured.attempt_id
),
pred_keys AS (
    SELECT
        measured.id,
        measured.session_id,
        measured.attempt_id,
        measured.start_time,
        measured.complete_ts AS end_time,
        measured.dispatch_ts,
        measured.is_compact_summary,
        measured.provider_name,
        measured.model_name,
        measured.endpoint_name,
        measured.account_scope,
        measured.input_count,
        measured.input_present,
        measured.read_count,
        measured.read_present,
        measured.write_count,
        measured.write_present,
        measured.call_id,
        measured.attempt_ordinal
    FROM measured
    WHERE measured.is_send
),
producer_ranked AS (
    SELECT
        current_row.id AS current_id,
        current_row.attempt_id AS current_attempt_id,
        pred.id AS pred_row_id,
        pred.end_time AS pred_end,
        COALESCE(pred.is_compact_summary, FALSE) AS pred_compact,
        pred.provider_name AS pred_provider,
        pred.model_name AS pred_model,
        pred.endpoint_name AS pred_endpoint,
        pred.account_scope AS pred_account,
        pred.input_count AS pred_input_count,
        pred.input_present AS pred_input_present,
        pred.read_count AS pred_read_count,
        pred.read_present AS pred_read_present,
        pred.write_count AS pred_write_count,
        pred.write_present AS pred_write_present,
        pred.call_id AS pred_call_id,
        ROW_NUMBER() OVER (
            PARTITION BY current_row.id, current_row.attempt_id
            ORDER BY pred.dispatch_ts, pred.attempt_ordinal ASC NULLS LAST, pred.id, pred.attempt_id
        ) AS pred_rank
    FROM with_lag AS current_row
    JOIN pred_keys AS pred
      ON current_row.link_mode = 'producer'
     AND current_row.session_id IS NOT NULL
     AND current_row.wanted_pred IS NOT NULL
     AND pred.session_id = current_row.session_id
     AND pred.attempt_id = current_row.wanted_pred
     AND pred.attempt_id IS DISTINCT FROM current_row.attempt_id
),
codex_ranked AS (
    SELECT
        current_row.id AS current_id,
        current_row.attempt_id AS current_attempt_id,
        pred.id AS pred_row_id,
        pred.end_time AS pred_end,
        COALESCE(pred.is_compact_summary, FALSE) AS pred_compact,
        pred.provider_name AS pred_provider,
        pred.model_name AS pred_model,
        pred.endpoint_name AS pred_endpoint,
        pred.account_scope AS pred_account,
        pred.input_count AS pred_input_count,
        pred.input_present AS pred_input_present,
        pred.read_count AS pred_read_count,
        pred.read_present AS pred_read_present,
        pred.write_count AS pred_write_count,
        pred.write_present AS pred_write_present,
        pred.call_id AS pred_call_id,
        ROW_NUMBER() OVER (
            PARTITION BY current_row.id, current_row.attempt_id
            ORDER BY pred.dispatch_ts, pred.attempt_ordinal ASC NULLS LAST, pred.id, pred.attempt_id
        ) AS pred_rank
    FROM with_lag AS current_row
    JOIN pred_keys AS pred
      ON current_row.evidence_missing
     AND current_row.codex_pred_call_id IS NOT NULL
     AND pred.call_id = current_row.codex_pred_call_id
     AND current_row.session_id IS NOT NULL
     AND pred.session_id IS NOT NULL
     AND pred.session_id = current_row.session_id
     AND pred.account_scope IS NOT NULL
     AND pred.account_scope = current_row.account_scope
     AND pred.provider_name IS NOT DISTINCT FROM current_row.provider_name
     AND pred.model_name IS NOT DISTINCT FROM current_row.model_name
     AND pred.endpoint_name IS NOT DISTINCT FROM current_row.endpoint_name
     AND pred.id IS DISTINCT FROM current_row.id
     AND current_row.codex_pred_ordinal IS NOT NULL
     AND pred.attempt_ordinal IS NOT NULL
     AND pred.attempt_ordinal = current_row.codex_pred_ordinal
),
linked AS (
    SELECT
        current_row.*,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_row_id
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_row_id
            ELSE hist.id
        END AS pred_row_id,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_end
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_end
            ELSE hist.end_time
        END AS pred_end,
        CASE
            WHEN current_row.link_mode = 'producer' THEN COALESCE(producer_ranked.pred_compact, FALSE)
            WHEN codex_ranked.pred_row_id IS NOT NULL THEN COALESCE(codex_ranked.pred_compact, FALSE)
            ELSE COALESCE(hist.is_compact_summary, FALSE)
        END AS pred_compact,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_provider
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_provider
            ELSE hist.provider_name
        END AS pred_provider,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_model
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_model
            ELSE hist.model_name
        END AS pred_model,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_endpoint
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_endpoint
            ELSE hist.endpoint_name
        END AS pred_endpoint,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_account
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_account
            ELSE hist.account_scope
        END AS pred_account,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_input_count
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_input_count
            ELSE hist.input_count
        END AS pred_input_count,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_input_present
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_input_present
            ELSE hist.input_present
        END AS pred_input_present,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_read_count
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_read_count
            ELSE hist.read_count
        END AS pred_read_count,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_read_present
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_read_present
            ELSE hist.read_present
        END AS pred_read_present,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_write_count
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_write_count
            ELSE hist.write_count
        END AS pred_write_count,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_write_present
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_write_present
            ELSE hist.write_present
        END AS pred_write_present,
        CASE
            WHEN current_row.link_mode = 'producer' OR current_row.wanted_pred IS NOT NULL THEN producer_ranked.pred_call_id
            WHEN current_row.codex_pred_call_id IS NOT NULL THEN codex_ranked.pred_call_id
            ELSE hist.call_id
        END AS pred_call_id,
        scanned_floor.first_start AS session_first_start,
        COALESCE(session_floor.has_older, FALSE) AS session_has_older
    FROM with_lag AS current_row
    LEFT JOIN session_floor ON session_floor.session_id = current_row.session_id
    LEFT JOIN scanned_floor ON scanned_floor.session_id = current_row.session_id
    LEFT JOIN producer_ranked
      ON producer_ranked.current_id = current_row.id
     AND producer_ranked.current_attempt_id IS NOT DISTINCT FROM current_row.attempt_id
     AND producer_ranked.pred_rank = 1
    LEFT JOIN codex_ranked
      ON codex_ranked.current_id = current_row.id
     AND codex_ranked.current_attempt_id IS NOT DISTINCT FROM current_row.attempt_id
     AND codex_ranked.pred_rank = 1
    LEFT JOIN pred_keys AS hist
      ON current_row.link_mode = 'historical'
     AND current_row.prior_send_id IS NOT NULL
     AND hist.id = current_row.prior_send_id
     AND hist.attempt_id IS NOT DISTINCT FROM current_row.prior_attempt_id
),
evaluated AS (
    SELECT
        linked.*,
        COALESCE(
            linked.pred_row_id IS NOT NULL
            AND linked.provider_name IS NOT DISTINCT FROM linked.pred_provider
            AND linked.model_name IS NOT DISTINCT FROM linked.pred_model
            AND linked.endpoint_name IS NOT DISTINCT FROM linked.pred_endpoint
            AND linked.account_scope IS NOT NULL
            AND linked.pred_account IS NOT NULL
            AND linked.account_scope = linked.pred_account
            AND (
                linked.link_mode = 'producer'
                OR (
                    linked.codex_pred_call_id IS NOT NULL
                    AND linked.pred_call_id = linked.codex_pred_call_id
                )
            ),
            FALSE
        ) AS project_predecessor,
        (
            linked.pred_row_id IS NOT NULL
            AND (
                linked.provider_name IS DISTINCT FROM linked.pred_provider
                OR linked.model_name IS DISTINCT FROM linked.pred_model
                OR linked.endpoint_name IS DISTINCT FROM linked.pred_endpoint
                OR (
                    linked.account_scope IS NOT NULL
                    AND linked.pred_account IS NOT NULL
                    AND linked.account_scope <> linked.pred_account
                )
            )
        ) AS identity_switched,
        CASE
            WHEN linked.pred_end IS NOT NULL AND linked.dispatch_ts IS NOT NULL
            THEN EXTRACT(EPOCH FROM (linked.dispatch_ts - linked.pred_end))
            ELSE NULL
        END AS gap_seconds
    FROM linked
),
phased AS (
    SELECT
        evaluated.*,
        (
            evaluated.comp_reason IS DISTINCT FROM 'identity_unavailable'
            AND (
                COALESCE(evaluated.comp_reason = 'scope_mismatch', FALSE)
                OR COALESCE(evaluated.identity_switched, FALSE)
            )
        ) AS scope_break,
        CASE
            WHEN evaluated.is_compact_summary IS TRUE THEN 'compaction'
            WHEN evaluated.pred_row_id IS NOT NULL
             AND (evaluated.pred_end IS NULL OR evaluated.pred_end > evaluated.dispatch_ts)
            THEN 'overlap'
            WHEN evaluated.pred_compact IS TRUE THEN 'post_compaction'
            WHEN evaluated.comp_reason = 'identity_unavailable' THEN 'unknown'
            WHEN evaluated.comp_reason = 'scope_mismatch'
              OR evaluated.identity_switched IS TRUE
            THEN 'unknown'
            WHEN evaluated.producer_phase IN ('compaction', 'post_compaction')
            THEN evaluated.producer_phase
            WHEN evaluated.comp_reason = 'compaction_boundary' THEN 'post_compaction'
            WHEN evaluated.session_relation = 'new_session' THEN 'cold'
            WHEN evaluated.session_relation = 'idle_gap' THEN 'cold'
            WHEN (
                evaluated.wanted_pred IS NOT NULL
                OR evaluated.codex_pred_call_id IS NOT NULL
            ) AND evaluated.project_predecessor IS NOT TRUE
            THEN 'unknown'
            WHEN evaluated.producer_phase IS NOT NULL THEN evaluated.producer_phase
            WHEN evaluated.comp_reason = 'first_request'
              OR (
                  evaluated.pred_row_id IS NULL
                  AND evaluated.session_first_start IS NOT NULL
                  AND evaluated.dispatch_ts = evaluated.session_first_start
                  AND NOT evaluated.session_has_older
              )
            THEN 'cold'
            WHEN evaluated.pred_row_id IS NULL THEN 'unknown'
            WHEN evaluated.gap_seconds > evaluated.comparison_gap_seconds THEN 'cold'
            WHEN evaluated.gap_seconds >= 0
             AND evaluated.gap_seconds <= evaluated.comparison_gap_seconds
             AND NOT evaluated.identity_switched
             AND (
                (
                    evaluated.evidence_missing
                    AND evaluated.wanted_pred IS NULL
                    AND evaluated.codex_pred_call_id IS NULL
                )
                OR evaluated.project_predecessor
             )
            THEN 'warm'
            ELSE 'unknown'
        END AS phase,
        CASE
            WHEN evaluated.comp_reason = 'identity_unavailable' THEN 'unknown'
            WHEN evaluated.comp_reason = 'scope_mismatch'
              OR evaluated.identity_switched IS TRUE
            THEN 'unknown'
            WHEN evaluated.session_relation = 'new_session' THEN 'new'
            WHEN evaluated.session_relation = 'idle_gap' THEN 'idle'
            WHEN (
                evaluated.wanted_pred IS NOT NULL
                OR evaluated.codex_pred_call_id IS NOT NULL
            ) AND evaluated.project_predecessor IS NOT TRUE
            THEN 'unknown'
            WHEN evaluated.comp_reason = 'first_request'
              OR (
                  evaluated.pred_row_id IS NULL
                  AND evaluated.session_first_start IS NOT NULL
                  AND evaluated.dispatch_ts = evaluated.session_first_start
                  AND NOT evaluated.session_has_older
              )
            THEN 'new'
            WHEN evaluated.pred_row_id IS NULL THEN 'unknown'
            WHEN evaluated.gap_seconds > evaluated.comparison_gap_seconds THEN 'idle'
            WHEN evaluated.gap_seconds >= 0
             AND evaluated.gap_seconds <= evaluated.comparison_gap_seconds
             AND NOT evaluated.identity_switched
             AND (
                (
                    evaluated.evidence_missing
                    AND evaluated.wanted_pred IS NULL
                    AND evaluated.codex_pred_call_id IS NULL
                )
                OR evaluated.project_predecessor
             )
            THEN 'continuing'
            ELSE 'unknown'
        END AS history_kind
    FROM evaluated
),
sequenced AS (
    SELECT
        bounded.*,
        CASE
            WHEN bounded.phase IS DISTINCT FROM 'warm' OR NOT bounded.is_send THEN FALSE
            WHEN bounded.explicit_ff IS NOT NULL THEN bounded.explicit_ff
            ELSE ROW_NUMBER() OVER (
                PARTITION BY bounded.session_id, bounded.boundary_n, (
                    bounded.phase = 'warm' AND bounded.is_send
                )
                ORDER BY
                    bounded.dispatch_ts,
                    bounded.attempt_ordinal ASC NULLS LAST,
                    bounded.id,
                    bounded.attempt_id
            ) = 1
        END AS first_followup
    FROM (
        SELECT
            phased.*,
            SUM(
                CASE
                    WHEN phased.is_send AND phased.phase IN ('cold', 'compaction') THEN 1
                    ELSE 0
                END
            ) OVER (
                PARTITION BY phased.session_id
                ORDER BY
                    phased.dispatch_ts,
                    phased.attempt_ordinal ASC NULLS LAST,
                    phased.id,
                    phased.attempt_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS boundary_n
        FROM phased
    ) AS bounded
),
population AS (
    SELECT sequenced.*
    FROM sequenced
    WHERE sequenced.in_window
      AND (sequenced.provider_filter IS NULL OR sequenced.provider_name = sequenced.provider_filter)
      AND (sequenced.model_filter IS NULL OR sequenced.model_name = sequenced.model_filter)
      AND (sequenced.endpoint_filter IS NULL OR sequenced.endpoint_name = sequenced.endpoint_filter)
      AND (sequenced.alias_filter IS NULL OR sequenced.alias_name = sequenced.alias_filter)
      AND (sequenced.account_filter IS NULL OR sequenced.account_scope = sequenced.account_filter)
      AND (sequenced.revision_filter IS NULL OR sequenced.revision_name = sequenced.revision_filter)
      AND (sequenced.workload_filter IS NULL OR sequenced.workload_name = sequenced.workload_filter)
      AND (sequenced.phase_filter IS NULL OR sequenced.phase = sequenced.phase_filter)
      AND (
          sequenced.attempt_filter IS NULL
          OR sequenced.attempt_id = sequenced.attempt_filter
          OR (
              NULLIF(sequenced.attempt_id, '') IS NULL
              AND (
                  sequenced.litellm_call_id = sequenced.attempt_filter
                  OR sequenced.id::text = sequenced.attempt_filter
              )
          )
      )
),
labeled AS (
    SELECT
        population.*,
        CASE
            WHEN population.evidence_missing AND population.pred_row_id IS NOT NULL
            THEN 'inferred_session_order'
            WHEN population.evidence_missing THEN 'missing_producer_evidence'
            ELSE population.history_reason
        END AS group_history_reason
    FROM population
),
referenced AS (
    SELECT
        labeled.*,
        md5(jsonb_build_object(
            'account_scope', labeled.account_scope,
            'alias', labeled.alias_name,
            'aliased', labeled.aliased_route,
            'attempt_class', labeled.attempt_class,
            'baseline', labeled.baseline,
            'codex_via_grok', labeled.codex_via_grok,
            'direct', labeled.direct_route,
            'endpoint', labeled.endpoint_name,
            'estimate_quality', labeled.row_estimate_quality,
            'first_followup', labeled.first_followup,
            'free', labeled.free_route,
            'history_confidence', labeled.history_confidence,
            'history_kind', labeled.history_kind,
            'history_reason', labeled.group_history_reason,
            'model', labeled.model_name,
            'paid', labeled.paid_state,
            'phase', labeled.phase,
            'provider', labeled.provider_name,
            'revision', labeled.revision_name,
            'scope_break', labeled.scope_break,
            'workload', labeled.workload_name,
            'workload_source', labeled.workload_source_name
        )::text) AS group_ref
    FROM labeled
),
grouped AS (
    SELECT
        referenced.group_ref,
        referenced.provider_name,
        referenced.model_name,
        referenced.endpoint_name,
        referenced.workload_name,
        referenced.workload_source_name,
        referenced.phase,
        referenced.first_followup,
        referenced.history_kind,
        referenced.history_confidence,
        referenced.group_history_reason AS history_reason,
        referenced.attempt_class,
        referenced.baseline,
        referenced.scope_break,
        referenced.paid_state,
        referenced.free_route,
        referenced.direct_route,
        referenced.aliased_route,
        referenced.codex_via_grok,
        referenced.alias_name,
        referenced.account_scope,
        referenced.revision_name,
        referenced.row_estimate_quality,
        COUNT(*) AS attempts,
        COUNT(*) FILTER (WHERE referenced.outcome IN ('hit', 'miss')) AS measured,
        COUNT(*) FILTER (WHERE referenced.outcome = 'hit') AS hits,
        COUNT(*) FILTER (WHERE referenced.outcome = 'miss') AS misses,
        COUNT(*) FILTER (WHERE referenced.outcome = 'unknown') AS unknown_count,
        COUNT(*) FILTER (WHERE referenced.outcome = 'ineligible') AS ineligible_count,
        COUNT(*) FILTER (WHERE referenced.outcome IN ('hit', 'miss') AND referenced.prefix_known) AS prefix_change_measured,
        COUNT(*) FILTER (
            WHERE referenced.outcome IN ('hit', 'miss')
              AND referenced.prefix_known
              AND referenced.prefix_changed
              AND NOT COALESCE(
                  NULLIF(BTRIM(referenced.comparison->>'provider_reported_cause'), '') IN (
                      'identity_changed', 'prefix_changed', 'tool_or_key_changed',
                      'settings_changed', 'changed', 'new', 'removed',
                      'compaction_boundary', 'retention_expired', 'scope_mismatch'
                  ),
                  FALSE
              )
        ) AS unexplained_prefix_changes,
        BOOL_AND(referenced.input_present AND referenced.read_present) FILTER (
            WHERE referenced.outcome IN ('hit', 'miss')
        ) AS tokens_complete,
        SUM(referenced.input_count) FILTER (WHERE referenced.outcome IN ('hit', 'miss')) AS input_sum,
        SUM(referenced.read_count) FILTER (WHERE referenced.outcome IN ('hit', 'miss')) AS cached_sum,
        SUM(referenced.write_count) FILTER (
            WHERE referenced.attempt_class = 'sent' AND referenced.write_present
        ) AS write_sum,
        COUNT(*) FILTER (
            WHERE referenced.attempt_class = 'sent' AND referenced.write_present
        ) AS write_n,
        SUM(referenced.llm_upstream_elapsed_ms::numeric) FILTER (
            WHERE referenced.outcome IN ('hit', 'miss')
              AND referenced.llm_upstream_elapsed_ms IS NOT NULL
              AND COALESCE(referenced.attempt_map_size, 0) <= 1
        ) AS latency_sum,
        COUNT(*) FILTER (
            WHERE referenced.outcome IN ('hit', 'miss')
              AND referenced.llm_upstream_elapsed_ms IS NOT NULL
              AND COALESCE(referenced.attempt_map_size, 0) <= 1
        ) AS latency_n,
        BOOL_AND(referenced.response_cost_usd IS NOT NULL) FILTER (
            WHERE referenced.outcome IN ('hit', 'miss')
              AND COALESCE(referenced.attempt_map_size, 0) <= 1
        ) AS cost_complete,
        SUM(referenced.response_cost_usd::numeric) FILTER (
            WHERE referenced.outcome IN ('hit', 'miss')
              AND COALESCE(referenced.attempt_map_size, 0) <= 1
        ) AS cost_sum
    FROM referenced
    GROUP BY
        referenced.group_ref,
        referenced.provider_name,
        referenced.model_name,
        referenced.endpoint_name,
        referenced.workload_name,
        referenced.workload_source_name,
        referenced.phase,
        referenced.first_followup,
        referenced.history_kind,
        referenced.history_confidence,
        referenced.group_history_reason,
        referenced.attempt_class,
        referenced.baseline,
        referenced.scope_break,
        referenced.paid_state,
        referenced.free_route,
        referenced.direct_route,
        referenced.aliased_route,
        referenced.codex_via_grok,
        referenced.alias_name,
        referenced.account_scope,
        referenced.revision_name,
        referenced.row_estimate_quality
),
numbered_groups AS (
    SELECT
        grouped.*,
        ROW_NUMBER() OVER (
            ORDER BY
                grouped.provider_name NULLS FIRST,
                grouped.model_name NULLS FIRST,
                grouped.endpoint_name NULLS FIRST,
                grouped.workload_name,
                grouped.workload_source_name NULLS FIRST,
                grouped.phase,
                grouped.first_followup NULLS FIRST,
                grouped.history_kind,
                grouped.history_confidence,
                grouped.history_reason NULLS FIRST,
                grouped.attempt_class,
                grouped.baseline,
                grouped.scope_break,
                grouped.alias_name NULLS FIRST,
                grouped.account_scope NULLS FIRST,
                grouped.revision_name NULLS FIRST,
                grouped.row_estimate_quality,
                grouped.paid_state NULLS FIRST,
                grouped.free_route,
                grouped.direct_route,
                grouped.aliased_route,
                grouped.codex_via_grok
        ) AS ord,
        COUNT(*) OVER () AS group_count
    FROM grouped
),
miss_rows AS (
    SELECT
        referenced.*,
        ROW_NUMBER() OVER (
            ORDER BY
                referenced.dispatch_ts,
                referenced.attempt_ordinal ASC NULLS LAST,
                referenced.id,
                referenced.attempt_id
        ) AS ord,
        COUNT(*) OVER () AS miss_count
    FROM referenced
    WHERE referenced.outcome = 'miss'
),
coverage_stats AS (
    SELECT
        COUNT(*) FILTER (WHERE population.is_send) AS counted_sends,
        COUNT(*) FILTER (
            WHERE population.is_send
              AND population.row_estimate_quality = 'producer'
        ) AS producer_sends,
        COUNT(*) FILTER (
            WHERE population.is_send
              AND population.row_estimate_quality = 'historical'
        ) AS historical_sends
    FROM population
),
clock_gaps AS (
    SELECT COUNT(*) AS gap_count
    FROM features
    WHERE features.scan_role = 'window'
      AND features.evidence IS NOT NULL
      AND COALESCE(features.evidence ? 'started_at', FALSE)
      AND features.started_epoch IS NULL
      AND COALESCE(
            NULLIF(features.evidence->>'dispatch_kind', ''),
            NULLIF(features.metadata->>'dispatch_kind', '')
          ) IS DISTINCT FROM 'reservation'
      AND COALESCE(
            NULLIF(features.evidence->>'terminal_outcome', ''),
            NULLIF(features.metadata->>'terminal_outcome', '')
          ) IS DISTINCT FROM 'unsent'
),
summary_stats AS (
    SELECT
        COALESCE(SUM(grouped.attempts), 0) AS attempts,
        COALESCE(SUM(grouped.measured), 0) AS measured,
        COALESCE(SUM(grouped.hits), 0) AS hits,
        COALESCE(SUM(grouped.misses), 0) AS misses,
        COALESCE(SUM(grouped.unknown_count), 0) AS unknown_count,
        COALESCE(SUM(grouped.ineligible_count), 0) AS ineligible_count,
        COALESCE(SUM(grouped.prefix_change_measured), 0) AS prefix_change_measured,
        COALESCE(SUM(grouped.unexplained_prefix_changes), 0) AS unexplained_prefix_changes,
        COUNT(*) AS groups_total
    FROM grouped
)
SELECT jsonb_build_object(
    'schema_version', 1,
    'since', CASE WHEN bounds.ok THEN bounds.since_text ELSE NULL END,
    'until', CASE WHEN bounds.ok THEN bounds.until_text ELSE NULL END,
    'environment', CASE WHEN bounds.ok THEN bounds.environment ELSE NULL END,
    'groups', COALESCE((
        SELECT jsonb_agg(
            jsonb_build_object(
                'group_ref', numbered_groups.group_ref,
                'provider', numbered_groups.provider_name,
                'model', numbered_groups.model_name,
                'endpoint', numbered_groups.endpoint_name,
                'workload', numbered_groups.workload_name,
                'workload_source', numbered_groups.workload_source_name,
                'phase', numbered_groups.phase,
                'first_followup', numbered_groups.first_followup,
                'history_kind', numbered_groups.history_kind,
                'history_confidence', numbered_groups.history_confidence,
                'history_reason', numbered_groups.history_reason,
                'attempt_class', numbered_groups.attempt_class,
                'baseline', numbered_groups.baseline,
                'scope_break', numbered_groups.scope_break,
                'route', jsonb_build_object(
                    'paid', CASE numbered_groups.paid_state
                        WHEN 'true' THEN 'true'::jsonb
                        WHEN 'false' THEN 'false'::jsonb
                        ELSE 'null'::jsonb
                    END,
                    'free', numbered_groups.free_route,
                    'direct', numbered_groups.direct_route,
                    'aliased', numbered_groups.aliased_route,
                    'codex_via_grok', numbered_groups.codex_via_grok
                ),
                'alias', numbered_groups.alias_name,
                'account_scope', numbered_groups.account_scope,
                'revision', numbered_groups.revision_name,
                'estimate_quality', numbered_groups.row_estimate_quality,
                'attempts', numbered_groups.attempts,
                'measured', numbered_groups.measured,
                'hits', numbered_groups.hits,
                'misses', numbered_groups.misses,
                'unknown', numbered_groups.unknown_count,
                'ineligible', numbered_groups.ineligible_count,
                'input_tokens', CASE
                    WHEN numbered_groups.tokens_complete THEN to_jsonb(trim_scale(numbered_groups.input_sum))
                    ELSE 'null'::jsonb
                END,
                'cached_tokens', CASE
                    WHEN numbered_groups.tokens_complete THEN to_jsonb(trim_scale(numbered_groups.cached_sum))
                    ELSE 'null'::jsonb
                END,
                'write_tokens', CASE
                    WHEN numbered_groups.write_n > 0 THEN to_jsonb(trim_scale(numbered_groups.write_sum))
                    ELSE 'null'::jsonb
                END,
                'uncached_input_tokens', CASE
                    WHEN numbered_groups.tokens_complete
                    THEN to_jsonb(trim_scale(numbered_groups.input_sum - numbered_groups.cached_sum))
                    ELSE 'null'::jsonb
                END,
                'hit_rate', CASE
                    WHEN numbered_groups.measured = 0 THEN 'null'::jsonb
                    WHEN numbered_groups.hits < 0 OR numbered_groups.hits > numbered_groups.measured THEN 'null'::jsonb
                    ELSE to_jsonb(trim_scale(round(
                        numbered_groups.hits::numeric / numbered_groups.measured::numeric,
                        6
                    )))
                END,
                'hit_rate_numerator', numbered_groups.hits,
                'hit_rate_denominator', numbered_groups.measured,
                'token_reuse', CASE
                    WHEN numbered_groups.tokens_complete IS NOT TRUE THEN 'null'::jsonb
                    WHEN numbered_groups.input_sum IS NULL OR numbered_groups.input_sum = 0 THEN 'null'::jsonb
                    WHEN numbered_groups.cached_sum < 0
                      OR numbered_groups.cached_sum > numbered_groups.input_sum
                    THEN 'null'::jsonb
                    ELSE to_jsonb(trim_scale(round(
                        numbered_groups.cached_sum / numbered_groups.input_sum,
                        6
                    )))
                END,
                'token_reuse_numerator', CASE
                    WHEN numbered_groups.tokens_complete THEN to_jsonb(trim_scale(numbered_groups.cached_sum))
                    ELSE 'null'::jsonb
                END,
                'token_reuse_denominator', CASE
                    WHEN numbered_groups.tokens_complete THEN to_jsonb(trim_scale(numbered_groups.input_sum))
                    ELSE 'null'::jsonb
                END,
                'prefix_change_measured', CASE
                    WHEN numbered_groups.prefix_change_measured = 0 THEN 'null'::jsonb
                    ELSE to_jsonb(numbered_groups.prefix_change_measured)
                END,
                'unexplained_prefix_changes', CASE
                    WHEN numbered_groups.prefix_change_measured = 0 THEN 'null'::jsonb
                    ELSE to_jsonb(numbered_groups.unexplained_prefix_changes)
                END,
                'latency_ms', CASE
                    WHEN numbered_groups.latency_n > 0
                    THEN to_jsonb(trim_scale(round(numbered_groups.latency_sum, 6)))
                    ELSE 'null'::jsonb
                END,
                'latency_samples', CASE
                    WHEN numbered_groups.latency_n > 0 THEN to_jsonb(numbered_groups.latency_n)
                    ELSE 'null'::jsonb
                END,
                'estimated_cost_usd', 'null'::jsonb,
                'observed_cost_usd', CASE
                    WHEN numbered_groups.measured > 0 AND numbered_groups.cost_complete IS TRUE
                    THEN to_jsonb(trim_scale(round(numbered_groups.cost_sum, 6)))
                    ELSE 'null'::jsonb
                END,
                'price_basis', CASE
                    WHEN numbered_groups.measured > 0 AND numbered_groups.cost_complete IS TRUE
                    THEN 'observed_response_cost'
                    ELSE NULL
                END
            )
            ORDER BY numbered_groups.ord
        )
        FROM numbered_groups
        WHERE numbered_groups.ord <= bounds.group_limit
    ), '[]'::jsonb),
    'summary', (
        SELECT jsonb_build_object(
            'attempts', summary_stats.attempts,
            'measured', summary_stats.measured,
            'hits', summary_stats.hits,
            'misses', summary_stats.misses,
            'unknown', summary_stats.unknown_count,
            'ineligible', summary_stats.ineligible_count,
            'groups_total', summary_stats.groups_total,
            'groups_returned', LEAST(summary_stats.groups_total, bounds.group_limit),
            'details_total', CASE
                WHEN bounds.details_requested
                THEN COALESCE((SELECT MAX(miss_rows.miss_count) FROM miss_rows), 0)
                ELSE 0
            END,
            'details_returned', CASE
                WHEN bounds.details_requested
                THEN LEAST(
                    COALESCE((SELECT MAX(miss_rows.miss_count) FROM miss_rows), 0),
                    bounds.detail_limit
                )
                ELSE 0
            END,
            'prefix_change_measured', CASE
                WHEN summary_stats.prefix_change_measured = 0 THEN 'null'::jsonb
                ELSE to_jsonb(summary_stats.prefix_change_measured)
            END,
            'unexplained_prefix_changes', CASE
                WHEN summary_stats.prefix_change_measured = 0 THEN 'null'::jsonb
                ELSE to_jsonb(summary_stats.unexplained_prefix_changes)
            END,
            'conflict_attempts', COALESCE((
                SELECT COUNT(*) FROM population WHERE population.attempt_conflict
            ), 0)
        )
        FROM summary_stats
    ),
    'details', CASE
        WHEN NOT bounds.details_requested THEN '[]'::jsonb
        ELSE COALESCE((
            SELECT jsonb_agg(
                jsonb_build_object(
                    'group_ref', miss_rows.group_ref,
                    'call_id', miss_rows.call_id,
                    'attempt_id', NULLIF(miss_rows.attempt_id, ''),
                    'predecessor_call_id', CASE
                        WHEN miss_rows.project_predecessor IS TRUE THEN miss_rows.pred_call_id
                        ELSE NULL
                    END,
                    'session_id', miss_rows.session_id,
                    'gap_seconds', CASE
                        WHEN miss_rows.project_predecessor IS NOT TRUE OR miss_rows.gap_seconds IS NULL THEN 'null'::jsonb
                        ELSE to_jsonb(trim_scale(round(miss_rows.gap_seconds, 6)))
                    END,
                    'token_source', miss_rows.token_source,
                    'comparison_reason', CASE
                        WHEN miss_rows.comp_reason IN (
                            'scope_mismatch', 'compaction_boundary', 'retention_expired',
                            'identity_unavailable', 'retry', 'fallback', 'parallel_branch',
                            'first_request', 'comparison_exceeded_bound', 'missing_baseline',
                            'diagnostic_failure', 'final_wire_unavailable'
                        ) THEN miss_rows.comp_reason
                        ELSE 'unknown'
                    END,
                    'observed_difference', CASE
                        WHEN miss_rows.comparison->>'observed_difference' IN (
                            'identity_changed', 'prefix_changed', 'tool_or_key_changed',
                            'settings_changed', 'changed', 'new', 'removed', 'unchanged', 'identical'
                        ) THEN miss_rows.comparison->>'observed_difference'
                        WHEN EXISTS (
                            SELECT 1
                            FROM jsonb_each_text(
                                CASE
                                    WHEN jsonb_typeof(miss_rows.comparison->'fields') = 'object'
                                    THEN miss_rows.comparison->'fields'
                                    ELSE '{}'::jsonb
                                END
                            ) AS field(key, value)
                            WHERE field.value = 'removed'
                        ) THEN 'removed'
                        WHEN EXISTS (
                            SELECT 1
                            FROM jsonb_each_text(
                                CASE
                                    WHEN jsonb_typeof(miss_rows.comparison->'fields') = 'object'
                                    THEN miss_rows.comparison->'fields'
                                    ELSE '{}'::jsonb
                                END
                            ) AS field(key, value)
                            WHERE field.value IN ('changed', 'new')
                        ) THEN 'changed'
                        ELSE 'unknown'
                    END,
                    'attributed_cause', CASE
                        WHEN NULLIF(BTRIM(miss_rows.comparison->>'provider_reported_cause'), '') IN (
                            'identity_changed', 'prefix_changed', 'tool_or_key_changed',
                            'settings_changed', 'changed', 'new', 'removed',
                            'compaction_boundary', 'retention_expired', 'scope_mismatch'
                        ) THEN NULLIF(BTRIM(miss_rows.comparison->>'provider_reported_cause'), '')
                        ELSE 'unknown'
                    END,
                    'outcome', miss_rows.outcome,
                    'miss_reason', CASE
                        WHEN NOT miss_rows.evidence_missing
                         AND miss_rows.cached_presence = 'present'
                         AND miss_rows.cached_state = 'explicit_zero'
                         AND miss_rows.cached_count = 0
                        THEN 'explicit_zero'
                        ELSE NULLIF(BTRIM(miss_rows.provider_cache_miss_reason), '')
                    END,
                    'current', jsonb_build_object(
                        'input_tokens', CASE
                            WHEN miss_rows.input_present THEN to_jsonb(trim_scale(miss_rows.input_count))
                            ELSE 'null'::jsonb
                        END,
                        'cached_tokens', CASE
                            WHEN miss_rows.read_present THEN to_jsonb(trim_scale(miss_rows.read_count))
                            ELSE 'null'::jsonb
                        END,
                        'write_tokens', CASE
                            WHEN miss_rows.write_present THEN to_jsonb(trim_scale(miss_rows.write_count))
                            ELSE 'null'::jsonb
                        END
                    ),
                    'predecessor', jsonb_build_object(
                        'input_tokens', CASE
                            WHEN miss_rows.project_predecessor IS TRUE AND miss_rows.pred_input_present
                            THEN to_jsonb(trim_scale(miss_rows.pred_input_count))
                            ELSE 'null'::jsonb
                        END,
                        'cached_tokens', CASE
                            WHEN miss_rows.project_predecessor IS TRUE AND miss_rows.pred_read_present
                            THEN to_jsonb(trim_scale(miss_rows.pred_read_count))
                            ELSE 'null'::jsonb
                        END,
                        'write_tokens', CASE
                            WHEN miss_rows.project_predecessor IS TRUE AND miss_rows.pred_write_present
                            THEN to_jsonb(trim_scale(miss_rows.pred_write_count))
                            ELSE 'null'::jsonb
                        END
                    ),
                    'first_divergence_index', CASE
                        WHEN jsonb_typeof(miss_rows.comparison->'first_changed_position') = 'number'
                        THEN miss_rows.comparison->'first_changed_position'
                        ELSE 'null'::jsonb
                    END,
                    'settings_changed', COALESCE((
                        SELECT jsonb_agg(field.key ORDER BY field.key)
                        FROM jsonb_each_text(
                            CASE
                                WHEN jsonb_typeof(miss_rows.comparison->'fields') = 'object'
                                THEN miss_rows.comparison->'fields'
                                ELSE '{}'::jsonb
                            END
                        ) AS field(key, value)
                        WHERE field.value IN ('changed', 'new', 'removed')
                    ), '[]'::jsonb),
                    'route', jsonb_build_object(
                        'paid', CASE miss_rows.paid_state
                            WHEN 'true' THEN 'true'::jsonb
                            WHEN 'false' THEN 'false'::jsonb
                            ELSE 'null'::jsonb
                        END,
                        'free', miss_rows.free_route,
                        'direct', miss_rows.direct_route,
                        'aliased', miss_rows.aliased_route,
                        'codex_via_grok', miss_rows.codex_via_grok
                    ),
                    'timing', jsonb_build_object(
                        'start_time', CASE
                            WHEN miss_rows.dispatch_ts IS NULL THEN NULL
                            ELSE to_char(miss_rows.dispatch_ts AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"')
                        END,
                        'predecessor_end_time', CASE
                            WHEN miss_rows.project_predecessor IS NOT TRUE OR miss_rows.pred_end IS NULL THEN NULL
                            ELSE to_char(miss_rows.pred_end AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"')
                        END
                    ),
                    'evidence_limits', jsonb_build_array(
                        'no_raw_content',
                        'no_credentials',
                        'no_arbitrary_sql'
                    )
                )
                ORDER BY miss_rows.ord
            )
            FROM miss_rows
            WHERE miss_rows.ord <= bounds.detail_limit
        ), '[]'::jsonb)
    END,
    'coverage', jsonb_build_object(
        'completeness', CASE
            WHEN NOT bounds.ok THEN 'gapped'
            WHEN COALESCE((SELECT MAX(numbered_groups.group_count) > bounds.group_limit FROM numbered_groups), FALSE)
              OR (
                  bounds.details_requested
                  AND COALESCE((SELECT MAX(miss_rows.miss_count) > bounds.detail_limit FROM miss_rows), FALSE)
              )
            THEN 'truncated'
            WHEN COALESCE((SELECT null_start_count.gap_count FROM null_start_count), 0) > 0
              OR COALESCE((SELECT clock_gaps.gap_count FROM clock_gaps), 0) > 0
              OR COALESCE((
                  SELECT COUNT(*) FROM population WHERE population.comp_reason = 'identity_unavailable'
              ), 0) > 0
            THEN 'gapped'
            ELSE 'complete'
        END,
        'truncation', jsonb_build_object(
            'groups', COALESCE((SELECT MAX(numbered_groups.group_count) > bounds.group_limit FROM numbered_groups), FALSE),
            'details', bounds.details_requested AND COALESCE(
                (SELECT MAX(miss_rows.miss_count) > bounds.detail_limit FROM miss_rows),
                FALSE
            )
        ),
        'gaps', CASE
            WHEN NOT bounds.ok THEN jsonb_build_array(jsonb_build_object('kind', 'missing_bounds'))
            ELSE (
                SELECT COALESCE(jsonb_agg(gap.item), '[]'::jsonb)
                FROM (
                    SELECT jsonb_build_object(
                        'kind', 'null_start_time',
                        'count', null_start_count.gap_count
                    ) AS item
                    FROM null_start_count
                    WHERE null_start_count.gap_count > 0
                    UNION ALL
                    SELECT jsonb_build_object(
                        'kind', 'identity_unavailable',
                        'count', identity_gaps.gap_count
                    ) AS item
                    FROM (
                        SELECT COUNT(*) AS gap_count
                        FROM population
                        WHERE population.comp_reason = 'identity_unavailable'
                    ) AS identity_gaps
                    WHERE identity_gaps.gap_count > 0
                    UNION ALL
                    SELECT jsonb_build_object(
                        'kind', 'unobservable_dispatch',
                        'count', clock_gaps.gap_count
                    ) AS item
                    FROM clock_gaps
                    WHERE clock_gaps.gap_count > 0
                ) AS gap
            )
        END,
        'comparison_gap_seconds', bounds.comparison_gap_seconds,
        'comparison_gap_is_provider_ttl', FALSE,
        'lookbehind_seconds', bounds.lookbehind_seconds,
        'estimate_quality', CASE
            WHEN COALESCE((SELECT coverage_stats.counted_sends FROM coverage_stats), 0) = 0 THEN 'historical'
            WHEN (SELECT coverage_stats.producer_sends FROM coverage_stats)
               = (SELECT coverage_stats.counted_sends FROM coverage_stats)
            THEN 'producer'
            WHEN (SELECT coverage_stats.historical_sends FROM coverage_stats)
               = (SELECT coverage_stats.counted_sends FROM coverage_stats)
            THEN 'historical'
            ELSE 'mixed'
        END,
        'producer_field_source', 'metadata.pc16_cache_evidence_v1',
        'group_reference', jsonb_build_object(
            'algorithm', 'md5-postgresql-jsonb-text-v1',
            'join', 'group_ref',
            'fields', jsonb_build_array(
                'account_scope',
                'alias',
                'aliased',
                'attempt_class',
                'baseline',
                'codex_via_grok',
                'direct',
                'endpoint',
                'estimate_quality',
                'first_followup',
                'free',
                'history_confidence',
                'history_kind',
                'history_reason',
                'model',
                'paid',
                'phase',
                'provider',
                'revision',
                'scope_break',
                'workload',
                'workload_source'
            )
        ),
        'scanned_in_window',
            COALESCE((SELECT COUNT(*) FROM window_rows), 0)
            + COALESCE((SELECT null_start_count.gap_count FROM null_start_count), 0),
        'counted_sends', COALESCE((SELECT coverage_stats.counted_sends FROM coverage_stats), 0),
        'predecessor_context_rows', COALESCE((
            SELECT COUNT(*) FROM deduped WHERE deduped.scan_role = 'lookbehind'
        ), 0),
        'ordinary_baseline_workloads', jsonb_build_array('ordinary'),
        'excluded_from_ordinary_baseline', jsonb_build_array(
            'validation',
            'synthetic',
            'unknown',
            'inferred',
            'retry',
            'fallback',
            'failed',
            'incomplete',
            'unconfirmed',
            'proxy',
            'timing_only',
            'non_generation',
            'unsent'
        )
    )
) AS report
FROM bounds
