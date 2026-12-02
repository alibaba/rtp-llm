"""Centralized OTel trace attribute schema for RTP-LLM.

Every span attribute key used by the Python frontend and its C++ mirror
(rtp_llm/cpp/telemetry/TraceAttributes.h) is registered here, so names and
units stay aligned and no string literals scatter across the frontend. Keys are
grouped in three layers:
  - OTel official candidate: standard keys every backend already understands
  - ARMS-Unitrace extension:  NOT current OTel semconv, kept for Unitrace
  - rtp_llm.* internal:       RTP-LLM own fields (mapped from AuxInfo)

The frontend HTTP SERVER span carries the request-level business summary;
per-role C++ spans carry topology, latency and their own per-hop token usage.
"""

# --- OTel official candidate ---
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
# Not in current OTel GenAI semconv (input/output only), but the platform LLM
# view aggregates "Total tokens" from it; kept for platform compatibility.
GEN_AI_USAGE_TOTAL_TOKENS = "gen_ai.usage.total_tokens"
# Legacy semconv aliases: some platform views only read these older names.
GEN_AI_USAGE_PROMPT_TOKENS = "gen_ai.usage.prompt_tokens"
GEN_AI_USAGE_COMPLETION_TOKENS = "gen_ai.usage.completion_tokens"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
# GenAI semconv classification keys: platforms commonly use these to decide
# whether a span is an LLM call at all (belt-and-braces alongside the platform
# classification trio below, since the LLM-view matching rule is not publicly
# documented).
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"  # e.g. "chat" or "embeddings"
GEN_AI_SYSTEM = "gen_ai.system"  # value: "rtp_llm"

# --- OTel stable server endpoint attributes (CLIENT spans) ---
# The address/port identify the logical peer selected by RTP-LLM, allowing the
# backend to render the P->D topology edge instead of UNSET_ENDPOINT.
SERVER_ADDRESS = "server.address"
SERVER_PORT = "server.port"

# --- ARMS-Unitrace extension: NOT official OTel semconv ---
# Logical-request TTFT observed at the HTTP/Dash SERVER boundary: SERVER span
# start to the first response carrying caller-visible output tokens. Unit: ms.
# Do not rename this span attribute to gen_ai.server.time_to_first_token: the
# latter is an OTel Histogram metric in seconds, not a per-trace attribute.
GEN_AI_TIME_TO_FIRST_TOKEN = "gen_ai.response.time_to_first_token"

# Logical-request delivery interval after the first caller-visible token. It is
# written only on streaming HTTP/Dash SERVER spans. Unit: milliseconds.
RTP_LLM_FRONTEND_TIME_PER_OUTPUT_TOKEN_MS = "rtp_llm.frontend.time_per_output_token_ms"

# Per-engine-stream latency copied from AuxInfo onto generate_stream_call CLIENT
# spans. first_token_cost_time/cost_time are already milliseconds on the Python
# side (model_rpc_client divides the protobuf microseconds by 1000).
RTP_LLM_ENGINE_TIME_TO_FIRST_TOKEN_MS = "rtp_llm.engine.time_to_first_token_ms"
RTP_LLM_ENGINE_TIME_PER_OUTPUT_TOKEN_MS = "rtp_llm.engine.time_per_output_token_ms"
# JSON array of the last engine response's aux_info, in output sequence order.
RTP_LLM_AUX_INFO = "rtp_llm.aux_info"

# Unit: NANOSECONDS. The platform expects nanoseconds for these two keys even
# though TTFT above stays in milliseconds; verified against the LLM view.
GEN_AI_LATENCY_TIME_IN_MODEL_PREFILL = "gen_ai.latency.time_in_model_prefill"
GEN_AI_LATENCY_TIME_IN_MODEL_DECODE = "gen_ai.latency.time_in_model_decode"

# --- LLM-view classification (platform compatibility) ---
# The platform LLM view only recognizes a span as an LLM call when it carries
# this trio, so the root SERVER span always sets all three together.
# NOTE: lingji_flag / acs.arms.* are platform-specific fields (not OTel
# semconv); semantics unconfirmed with the platform — revisit if the LLM view
# still ignores the span after this trio lands.
GEN_AI_SPAN_KIND = "gen_ai.span.kind"  # value: "LLM"
LINGJI_FLAG = "lingji_flag"  # value: True
ACS_ARMS_TENANT_SPAN_POLICY = "acs.arms.tenant.span.policy"  # value: "mask"

# --- rtp_llm.* internal ---
# Caller-supplied correlation id on transparent ingress/forwarding spans. Keep
# this distinct from the platform-indexed request_id key, which represents the
# generated engine request and creates a model-topology node in Unitrace.
RTP_LLM_EXTERNAL_REQUEST_ID = "rtp_llm.external_request_id"
# Explicit lookup companion to the standard OTel trace_id, not a business ID.
RTP_LLM_REQUEST_TRACE_ID = "rtp_llm.request_trace_id"
# Batch-level ViT work can serve multiple request IDs; per-media child spans
# still carry the singular request_id used by Unitrace indexing.
RTP_LLM_REQUEST_IDS = "rtp_llm.request_ids"
RTP_LLM_PD_SEP = "rtp_llm.pd_sep"
RTP_LLM_VIT_INPUT_COUNT = "rtp_llm.vit.input_count"
RTP_LLM_VIT_KEY_COUNT = "rtp_llm.vit.key_count"
RTP_LLM_VIT_CACHE_PROBE = "rtp_llm.vit.cache_probe"
RTP_LLM_VIT_ROUTE_ONLY = "rtp_llm.vit.route_only"
RTP_LLM_CACHE_TOTAL_REUSE_LEN = "rtp_llm.cache.total_reuse_len"
RTP_LLM_CACHE_LOCAL_REUSE_LEN = "rtp_llm.cache.local_reuse_len"
RTP_LLM_CACHE_REMOTE_REUSE_LEN = "rtp_llm.cache.remote_reuse_len"
# PD node selection outcome on the master_route span (low-cardinality enum:
# Final route-source chain. A request can provide a partial role list and then
# be completed by domain routing, hence the explicit combined values.
# "master" | "domain_fallback" | "master+domain_fallback" |
# "request" | "request+domain_fallback" | "none".
RTP_LLM_ROUTE_SOURCE = "rtp_llm.route.source"
RTP_LLM_ROUTE_SOURCE_VALUES = frozenset(
    {
        "master",
        "domain_fallback",
        "master+domain_fallback",
        "request",
        "request+domain_fallback",
        "none",
    }
)

# Proactive queue rejection diagnostics on the master_route span (set only on
# the TRAFFIC_LIMIT_ERROR path): cached FlexLB queue length observed at
# rejection time and the configured threshold it exceeded.
RTP_LLM_ROUTE_QUEUE_LENGTH = "rtp_llm.route.queue_length"
RTP_LLM_ROUTE_QUEUE_REJECT_THRESHOLD = "rtp_llm.route.queue_reject_threshold"

# FlexLB business status on the schedule CLIENT span. A non-SUCCESS value is a
# rejected schedule even when the gRPC transport closed OK, so it is recorded
# alongside RPC_RESPONSE_STATUS_CODE rather than instead of it. The Java master
# writes the same key on its SERVER span (FlexlbTrace.SCHEDULE_CODE).
RTP_LLM_SCHEDULE_CODE = "flexlb.schedule.code"

# --- C++-side span keys (single-source registry; C++ mirror lives in
# rtp_llm/cpp/telemetry/TraceAttributes.h and must stay in sync with this
# section). Resource attributes (service.name, service.instance.id, process.pid,
# rtp_llm.role, rtp_llm.dp_rank, rtp_llm.world_rank,
# gen_ai.instrumentation.sdk.name, host.name, host.ip, rtp_llm.pod_ip) are
# process identity written once per TracerProvider, so they are deliberately
# absent from this span-key registry. Note host.ip carries "{hostname}-{pid}"
# for per-process platform aggregation, while the real pod address lives in
# rtp_llm.pod_ip. ---
# Bailian Unitrace indexes spans by the internal ID's unprefixed string form.
REQUEST_ID = "request_id"
# Engine identity on C++-synthesized phase spans, sourced from world_rank alone
# (not a dp_rank/world_rank pair: the world rank is already unique per
# deployment). Written as an integer so the platform aggregates it numerically.
GEN_AI_ENGINE_INDEX = "gen_ai.engine.index"
# PD topology role of the measured phase. Only the compute phases carry it:
# `wait` (queueing) and `load_cache` (transfer) produce and consume nothing.
# A fused deployment reports "none" instead of omitting the key.
GEN_AI_PD_ROLE = "gen_ai.pd_role"
GEN_AI_PD_ROLE_PRODUCER = "producer"
GEN_AI_PD_ROLE_CONSUMER = "consumer"
GEN_AI_PD_ROLE_NONE = "none"
# Numeric gRPC status companion to error.type (GrpcStatusSpanGuard).
RTP_LLM_GRPC_STATUS_CODE = "rtp_llm.grpc_status_code"
# Stable application error identity on the operation that directly observed
# the failure. Values come from the bounded C++ ErrorCode enum; raw messages
# must not be written to either attribute.
RTP_LLM_ERROR_CODE = "rtp_llm.error.code"
RTP_LLM_ERROR_REASON = "rtp_llm.error.reason"
# Zero-based number of retries already performed before this physical P->D
# RemoteGenerate RPC. The initial attempt is 0, the first retry is 1.
RTP_LLM_RETRY_ATTEMPT = "rtp_llm.retry_attempt"
# P->D CLIENT span stage timings in microseconds.
RTP_LLM_ALLOCATE_RT_US = "rtp_llm.allocate_rt_us"
RTP_LLM_POLL_LOCAL_OUTPUT_RT_US = "rtp_llm.poll_local_output_rt_us"
RTP_LLM_POLL_REMOTE_OUTPUT_RT_US = "rtp_llm.poll_remote_output_rt_us"
# True only when a failed request cuts off a phase before its natural end.
RTP_LLM_PHASE_TRUNCATED = "rtp_llm.phase.truncated"
RTP_LLM_PREFILL_CACHE_EXPOSED_WAIT_US = "rtp_llm.prefill.cache_exposed_wait_us"
RTP_LLM_PREFILL_ADMISSION_QUEUE_WAIT_US = "rtp_llm.prefill.admission_queue_wait_us"
RTP_LLM_PREFILL_KV_CACHE_ACQUIRE_WALL_US = "rtp_llm.prefill.kv_cache_acquire_wall_us"
RTP_LLM_PREFILL_EARLY_BATCH_PREPARE_WALL_US = (
    "rtp_llm.prefill.early_batch_prepare_wall_us"
)
RTP_LLM_PREFILL_PREVIOUS_BATCH_WAIT_US = "rtp_llm.prefill.previous_batch_wait_us"
RTP_LLM_PREFILL_FINAL_PREPARE_WALL_US = "rtp_llm.prefill.final_prepare_wall_us"
RTP_LLM_PREFILL_TIMING_ERROR = "rtp_llm.prefill.timing_error"
# Frontend-to-prefill handoff delay on the master coalescing path, covering the
# FlexLB coalescing wait plus both network hops. Written by the C++ prefill node
# only; it subtracts two machines' wall clocks, so it is an approximation
# subject to NTP skew rather than a precise latency metric.
RTP_LLM_PREFILL_HANDOFF_DELAY_US = "rtp_llm.prefill_handoff_delay_us"

# --- HTTP semconv (root SERVER span only). Platform views read the two
# semconv generations with inconsistent priority, and the HTTP-error counter
# only reads the legacy key, so both are always written together. ---
HTTP_RESPONSE_STATUS_CODE = "http.response.status_code"
HTTP_STATUS_CODE = "http.status_code"  # legacy alias
HTTP_REQUEST_METHOD = "http.request.method"
HTTP_METHOD = "http.method"  # legacy alias

# --- error / status (low-cardinality enum values only, no raw error text on
# spans) ---
ERROR_TYPE = "error.type"

# --- RPC semconv: transport marker for real gRPC boundary spans. Only the
# C++ span factories (RpcTraceHelper.h) set it now: on the Python frontend
# CLIENT span it made the platform re-classify the span as an RPC client call,
# which broke the top-bar Total tokens aggregation (measured regression), so
# start_client_span deliberately omits it. Never on INTERNAL spans. ---
RPC_SYSTEM = "rpc.system"
RPC_SYSTEM_GRPC = "grpc"
RPC_METHOD = "rpc.method"
RPC_RESPONSE_STATUS_CODE = "rpc.response.status_code"

# --- span event names (platform UIs surface them under an Events(N) tab) ---
# first_response_chunk: fired when the first frontend response object for a
# streaming request becomes available, before SSE serialization and sending.
# The object may be a role-only chunk, so this is neither the engine first-token
# timestamp nor client-observed TTFT. Non-streaming requests do not emit it.
EVENT_FIRST_RESPONSE_CHUNK = "first_response_chunk"
