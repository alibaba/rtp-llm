## Benchmark
### Bench Server
```bash
# prepare test data
wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json

# launch start server
# please use GUARANTE_GENERATE_MEM to avoid lack of memory error when generate
# WEIGHT_TYPE can choose int8, fp16, bf16, fp32
# Use FP8_KV_CACHE=1 to store KV cache in FP8, default fp16
export TOKENIZER_PATH=/path/to/tokenizer
export CHECKPOINT_PATH=/path/to/model
export GUARANTE_GENERATE_MEM=1
export WEIGHT_TYPE=fp16
export FP8_KV_CACHE=0
python3 -m rtp_llm.start_server

# benchmark legacy native endpoint
python3 ./benchmark_serving.py \
    --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
    --tokenizer /path/to/tokenizer \
    --num-prompts 10000 \
    --trust-remote-code \
    --backend rtp-llm \
    --max-batch-size 64
```

### Streaming OpenAI & Anthropic API Benchmarks
`benchmark_serving.py` also supports the OpenAI Chat Completions (`/v1/chat/completions`) and Anthropic Messages (`/v1/messages`) endpoints with SSE streaming metrics (`TTFT`, `TPOT`, `ITL`, and `P50`/`P90`/`P99` percentiles):

```bash
# OpenAI-compatible streaming benchmark
python3 ./benchmark_serving.py \
    --backend openai-chat \
    --host localhost \
    --port 8000 \
    --model default \
    --stream \
    --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
    --tokenizer /path/to/tokenizer \
    --num-prompts 200 \
    --max-batch-size 32 \
    --save-result openai_benchmark.json

# Anthropic Messages API streaming benchmark (with optional thinking budget)
python3 ./benchmark_serving.py \
    --backend anthropic-messages \
    --host localhost \
    --port 8000 \
    --model default \
    --stream \
    --thinking-budget 1024 \
    --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
    --tokenizer /path/to/tokenizer \
    --num-prompts 200 \
    --max-batch-size 32 \
    --save-result anthropic_benchmark.json
```

Reported metrics include:
- Throughput (`requests/s`, `input/output/total tokens/s`) and completed/failed request counts.
- End-to-end latency, per-token latency, and per-output-token latency (`mean`, `p50`, `p90`, `p99`).
- When `--stream` is enabled on `openai-chat` or `anthropic-messages`: **TTFT** (Time to First Token), **TPOT** (Time Per Output Token), and **ITL** (Inter-Token Latency) across `mean`, `p50`, `p90`, `p99`.
- Use `--save-result <path>` to export the full aggregated summary as JSON.

## Performance

### Qwen-7B-Chat
test vllm-0.2.6 whl and rtp-llm
#### A10
<img src=../picture/A10_perf_data.png width="600px">



more test data are on the way!
