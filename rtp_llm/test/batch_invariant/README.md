# Batch-invariant text generation

Set `RTP_BATCH_INVARIANT=1` for text generation on one SM103 CUDA node with
BF16 activations, dynamic batching and chunked prefill. Qwen3 uses a BF16 KV
cache. Its physical page size defaults to 64 tokens and must be a positive
multiple of the kernel page size. The Qwen3 loader validates the TP size
against the weight partitions. The hybrid Qwen checkpoints use 64-token pages.
DeepSeek uses the native checkpoint and paged cache layouts described below.
Leave speculative decoding and prefix reuse disabled. An unset switch or `0`
selects the regular execution path.

| Checkpoint | Model type | TP / DP / EP | Weight format | Execution |
| --- | --- | --- | --- | --- |
| Qwen3-8B Dense | `qwen_3` | TP/1/1 | BF16 | Eager or decode CUDA Graph |
| Qwen3-30B-A3B | `qwen_3_moe` | TP/1/1 | BF16 | Eager or decode CUDA Graph |
| Qwen3.6-35B-A3B | `qwen35_moe` | 1/1/1, 1/4/4 | BF16, `FP8_PER_BLOCK` | Eager or decode CUDA Graph |
| Qwen3.5-397B-A17B | `qwen35_moe` | 4/1/1, 4/1/4 | BF16, `FP8_PER_BLOCK` | Eager or decode CUDA Graph |
| DeepSeek-V4-Flash | `deepseek_v4` | 2/1/2 | Native FP8 projections and FP4 routed experts | Eager or decode CUDA Graph |
| DeepSeek-V4.1-Flash (text) | `deepseek_v41` | 4/1/4 | Native MXFP8 projections and FP4 routed experts | Eager or decode CUDA Graph |
| GLM-5.1, GLM-5.2 | `glm_5` | N/1/N or 1/N/N, N = 1, 2, 4, 8 | Native BF16 or block FP8 | Eager or decode CUDA Graph |
| GLM-5.3 | `glm_5` | N/1/N or 1/N/N, N = 1, 2, 4, 8 | Native block FP8 or block FP8 with offline FP4/UE8M0 routed experts | Eager or decode CUDA Graph |

The L20D reports include operator timings, end-to-end throughput and observed
decode batch sizes. See the [64K/128K and operator measurements](performance_round2.md)
and the [first round of optimizations](performance.md).

For GLM-5.1, GLM-5.2 and GLM-5.3, set `RTP_BATCH_INVARIANT=1` and leave
`--moe_strategy auto`. Activations default to BF16. For GLM-5.1 and GLM-5.2,
load the original checkpoint for BF16 weights or the `-FP8` release for
128×128 block-FP8 weights. The runtime selects the expert strategy from the
checkpoint and the TP/DP/EP layout. Both BF16 and FP8 MLA caches are supported.
Full DSA layers score the paged indexer cache and select up to 2,048 causal
positions, breaking score ties by token position. GLM-5.1 computes indices
in all 78 layers. GLM-5.2 and GLM-5.3 compute them in 21 layers and reuse
the request-local positions in the other 57. Each layer reads its own MLA
cache in position order for chunked prefill and decode. The implementation
targets single-node PDFUSION with context parallelism and speculative decoding
disabled.

The official GLM-5.3 block-FP8 checkpoint with FP8 KV cache was verified on
four L20D GPUs at TP4/DP1/EP4. The 2,305-token service test matched the
unchunked eager reference bit for bit with the target first and last in
the batch, a prefill chunk budget of 2,048, and decode graph buckets 1 and 4.

The two `qwen35_moe` models use the text weights and rotary position
configuration from the multimodal checkpoint and keep Gated DeltaNet state in
FP32. Leave `--moe_strategy` at `auto`. For block FP8, add
`--quantization FP8_PER_BLOCK` to quantize the checkpoint at load time.

Qwen full-attention layers use native tiled Triton attention for prefill and decode.
Prefill groups query tokens by their absolute positions and visits KV tiles
in a fixed order across chunk boundaries. Decode groups the query heads
that share a KV head. Each decode graph replay reads the current sequence
lengths and page table.

On Qwen3-8B, the dense MLP's fused gate/up and down projections pack their
BF16 weights once at load time. The TP1 shapes can use a persistent GEMM from
64 input rows. Larger prefill tiles reuse weights across rows while preserving
the small-batch kernel’s 64-element K-reduction order.
Resident weight slots retain their published layout and use the original
projection path.

Use `--enable_cuda_graph 1` to capture pure decode batches. The runner pads
each batch to the smallest captured size that fits. Larger batches and
all prefill steps run eagerly. Use `--decode_capture_config` to select the
decode batch sizes and leave `--generation_prefill_capture_config` unset.
On hybrid DP4 all workers agree on the decode bucket or run eagerly together.

With tensor parallelism, each rank computes the existing BF16 projections on
its weight shards. Attention and MLP output projections use an all-gather and
a fixed rank-order FP32 sum, rounded once to BF16. Verify batch invariance
against a solo request at the same TP size. Changing TP size also changes the
weight shards and the rounding of their partial products.

For Qwen3-30B-A3B, leave `--moe_strategy` at `auto` or select `no_quant_cpp`.
The batch-invariant switch selects fixed-order projections in that BF16 backend.
Each TP rank owns a shard of all 128 experts. The gate selects and renormalizes
eight experts per token. Both expert GEMMs traverse fixed-width K tiles in
order and can share a weight tile across more rows during prefill. The rank
accumulates the eight weighted outputs in routing order before the TP reduction.

Use a CUDA 13 wheel built for SM103 and run the following from outside the
checkout so Python imports the installed package. Set `repo` and `checkpoint`
to absolute paths before running the commands.

```bash
set -e
# TP2 example. For TP8, select eight devices and set TP_SIZE=8.
export CUDA_VISIBLE_DEVICES=0,1 TP_SIZE=2
export WORLD_SIZE="$TP_SIZE" LOCAL_WORLD_SIZE="$TP_SIZE" WORLD_RANK=0 LOCAL_RANK=0
export DP_SIZE=1 EP_SIZE=1 PP_SIZE=1 ROLE_TYPE=PDFUSION
export RTP_BATCH_INVARIANT=1
export RTP_LLM_ENABLE_BATCH_RECORD=1 RTP_LLM_RECORD_DECODE_SAMPLE_RATE=1
model_type=qwen_3_moe  # Use qwen_3 with the Qwen3-8B checkpoint.
page_size=64         # Physical page size in tokens.
kernel_page_size=$page_size
chunk_pages=$((192 / page_size))
if ((chunk_pages < 2)); then chunk_pages=2; fi
chunk_size=$((chunk_pages * page_size))

python3 "$repo/rtp_llm/test/batch_invariant/attention_test.py"
python3 "$repo/rtp_llm/test/batch_invariant/moe_test.py"
python3 "$repo/rtp_llm/models_py/modules/factory/linear/test/linear_registration_test.py"

run_dir=$(mktemp -d "${TMPDIR:-/tmp}/qwen3-bi-tp${TP_SIZE}.XXXXXX")
check_service() (
    run="$run_dir/$1" port=$2 chunk=$3 graph=$4
    shift 4
    mkdir -p "$run/logs"
    cd "$run"
    if [ "$graph" = 1 ]; then export LOG_LEVEL=DEBUG; fi
    LOG_PATH="$run/logs" python3 -m rtp_llm.start_server \
        --checkpoint_path "$checkpoint" --tokenizer_path "$checkpoint" \
        --model_type "$model_type" --act_type bf16 --max_seq_len 1024 \
        --max_context_batch_size 4 --max_batch_tokens_size 8192 --concurrency_limit 12 \
        --kv_cache_mem_mb 4096 --start_port "$port" --prefill_chunk_size "$chunk" \
        --seq_size_per_block "$page_size" --kernel_seq_size_per_block "$kernel_page_size" \
        --enable_cuda_graph "$graph" --decode_capture_config 1,4 >server.log 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true; wait "$server" || true' EXIT
    python3 "$repo/rtp_llm/test/batch_invariant/service_test.py" \
        --checkpoint "$checkpoint" --address "127.0.0.1:$((port + 1))" \
        --log-dir "$run/logs" --page-size "$page_size" "$@"
)

reference="$run_dir/solo.npz"
check_service eager          19480   0 0 --save "$reference"
check_service eager-chunked  19580 "$chunk_size" 0 --reference "$reference"
check_service graph          19680   0 1 --reference "$reference" --decode-graph unchunked
check_service graph-chunked  19780 "$chunk_size" 1 --reference "$reference" --decode-graph chunked
```

Repeat the service runs for each model and TP size. For multi-GPU runs check
that the worker startup logs show all expected ranks and the requested world size.
Use the same page sizes for the reference and comparisons. A 256-token physical
page uses a 513-token target input so prefill and decode access three pages.
The test checks real prefill and decode co-batching,
target row placement and prefill grants. It compares the token IDs,
full-vocabulary FP32 logits, sampled-token softmax probabilities and token
logprobs returned by gRPC bit for bit. Graph runs match the target request's
batch records to completed decode replays, including batches of two or three
requests replayed in bucket four. Regenerate older reference files with `--save`.

For the hybrid models, use the same service comparison with `model_type=qwen35_moe`
and the topology from the table. Set `WORLD_SIZE=LOCAL_WORLD_SIZE=TP_SIZE*DP_SIZE`
and `PP_SIZE=1`. Use a fresh reference for each checkpoint, weight format and
topology. To compare eager and graph execution, save the unchunked reference
with `--enable_cuda_graph 0`, then restart with `--enable_cuda_graph 1` for the
chunked comparison. For hybrid DP4, inspect the replay log on every participating
rank, since the workers can vote for a larger common bucket. Add
`--peer-address HOST:PORT` to compare the target on a second worker while
the first worker serves a long request.

The hybrid operator tests cover both GDN head layouts, block FP8 projections
and four-rank expert routing. Run the four-rank checks with four visible GPUs.

```bash
tests="$repo/rtp_llm/test/batch_invariant"
python3 "$tests/gdn_test.py"
python3 "$tests/gdn_test.py" --tp4-397b
python3 "$tests/fp8_block_test.py"
python3 "$tests/fp8_block_test.py" --tp4-397b
for topology in "" "--tp"; do
    torchrun --standalone --nproc-per-node=4 "$tests/ep_test.py" $topology
    torchrun --standalone --nproc-per-node=4 "$tests/ep_test.py" $topology --fp8
done
```

For DeepSeek, use the release checkpoint with BF16 activations and leave
`--moe_strategy auto`. Enable `--fp8_kv_cache 1`. Set
`--seq_size_per_block 256 --kernel_seq_size_per_block 128` for V4, or
`--seq_size_per_block 128 --kernel_seq_size_per_block 128` for V4.1.
Use single-node PDFUSION with `TP_SIZE=EP_SIZE=WORLD_SIZE=LOCAL_WORLD_SIZE`
and `DP_SIZE=PP_SIZE=1`. Both Flash checkpoints support eager prefill and
pure decode CUDA Graph replay. The performance report includes measurements with
decode graphs enabled.
Keep context parallelism, speculative decoding and cache reuse disabled.
For V4.1, leave `DSV41_CED` and
`DSV41_SWA_BOUNDED_REPLAY` at zero.

Use `--max_seq_len 4096` and pass `--target-length 2305` to both service
comparisons. Save the solo reference with `--prefill_chunk_size 0`, then use
`--prefill_chunk_size 2304` for the chunked comparison. This target crosses
the V4 CSA top-512 cutoff after 4:1 compression and paged-cache boundaries
on both models. `deepseek_attention_test.py` contains the lower-level
comparisons for sparse attention and paged indexing.

The Linear and Attention factories select the fixed-order implementations
using the same separation between model code and backend selection as vLLM.
[vLLM Linear](https://github.com/vllm-project/vllm/blob/acb87186fa011e273f2d77af4a0517664e2c35a2/vllm/model_executor/layers/linear.py#L226-L236)
· [vLLM Attention](https://github.com/vllm-project/vllm/blob/acb87186fa011e273f2d77af4a0517664e2c35a2/vllm/v1/attention/backend.py#L350-L361)
