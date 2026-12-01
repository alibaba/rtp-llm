# Qwen MoE RL Serving Presets

This directory holds Qwen4 / Qwen3.8-Flash-Next serving argument presets for
native RL rollout.

The generic, model-agnostic RL runtime (topology, native process supervisor,
all-rank gRPC control client, token client, and multi-DP `RlEngineClient`)
lives in `rtp_llm/rl/`. Framework-specific glue for veRL lives in
`verl/workers/rollout/rtp_rollout/`.
