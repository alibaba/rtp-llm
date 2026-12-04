#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash run.sh {plan|start|create-roles|replay|run|stop} [config.sh]' \
        '  plan    Show card and port assignments without Docker.' \
        '  start   Create a container from the configured image and start EPD.' \
        '  create-roles  Create E, P and D containers for separate docker exec launches.' \
        '  replay  Wait for EPD readiness and replay the configured offline fixture.' \
        '  run     Start EPD and replay the fixture.' \
        '  stop    Stop the configured benchmark container.'
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

if (( $# == 0 || $# > 2 )); then
    usage >&2
    exit 2
fi
case "$1" in
    -h|--help) usage; exit 0 ;;
    plan|start|create-roles|replay|run|stop) action=$1 ;;
    *) usage >&2; exit 2 ;;
esac

suite=$(cd -- "$(dirname -- "$0")" && pwd)
source "${2:-$suite/config.sh}"

require_pair() {
    local name=$1 gpus=$2
    [[ "$gpus" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ && ${gpus%,*} != "${gpus#*,}" ]] \
        || fail "$name must contain two distinct GPU indices, for example 1,2"
}

validate_config() {
    require_pair E_GPUS "$E_GPUS"
    require_pair P_GPUS "$P_GPUS"
    require_pair D_GPUS "$D_GPUS"
    [[ "$PORT_BASE" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT_BASE >= 1024 && PORT_BASE <= 64900 )) \
        || fail "PORT_BASE must be in 1024..64900"
    local name
    for name in E_PREPROCESS_WORKERS E_VIT_STREAMS BENCH_CONCURRENCY BENCH_MAX_TOKENS; do
        [[ "${!name}" =~ ^[1-9][0-9]*$ ]] || fail "$name must be a positive integer"
    done
}

print_plan() {
    printf 'Image       %s\nContainer   %s\nOutput      %s\n' "$RTP_IMAGE" "$CONTAINER_NAME" "$OUTPUT_DIR"
    printf 'E/ViT       GPUs %s, two TP1 workers, gRPC %s and %s\n' "$E_GPUS" "$((PORT_BASE + 1))" "$((PORT_BASE + 101))"
    printf 'ViT proxy   gRPC %s\n' "$((PORT_BASE + 201))"
    printf 'P/Prefill   GPUs %s, TP2, gRPC %s\n' "$P_GPUS" "$((PORT_BASE + 301))"
    printf 'D/Decode    GPUs %s, TP2, gRPC %s\n' "$D_GPUS" "$((PORT_BASE + 401))"
    printf 'FE          CPU, HTTP %s, FE -> D -> P -> ViT proxy\n' "$((PORT_BASE + 500))"
    printf 'Replay      concurrency %s, max output tokens %s\n' "$BENCH_CONCURRENCY" "$BENCH_MAX_TOKENS"
}

deploy() {
    local entrypoint=$1 launch_argument=$2
    shift 2
    validate_config
    [[ -r "$MODEL_ROOT/$CHECKPOINT_SUBDIR/config.json" ]] || fail "Checkpoint not found under $MODEL_ROOT/$CHECKPOINT_SUBDIR"
    [[ -c /dev/kfd && -d /dev/dri ]] || fail "ROCm devices /dev/kfd and /dev/dri are unavailable"
    local name
    for name in "$@"; do
        if docker container inspect "$name" >/dev/null 2>&1; then
            fail "Container $name already exists. Choose another CONTAINER_NAME."
        fi
    done
    local image_id result model_root wheel
    local -a offline_mount=()
    image_id=$(docker image inspect --format '{{.Id}}' "$RTP_IMAGE")
    model_root=$(realpath -- "$MODEL_ROOT")
    if [[ -n "$OFFLINE_CACHE" ]]; then
        [[ -r "$OFFLINE_CACHE/mm-only.gz" && -r "$OFFLINE_CACHE/summary.json" \
            && -r "$OFFLINE_CACHE/manifest.json" && -d "$OFFLINE_CACHE/images" ]] \
            || fail "Incomplete offline fixture at $OFFLINE_CACHE"
        offline_mount=(--volume "$(realpath -- "$OFFLINE_CACHE"):/offline:ro")
    elif [[ "$action" == run ]]; then
        fail "Set OFFLINE_CACHE to use the replay fixture"
    fi
    if [[ -n "$RTP_WHEEL" ]]; then
        [[ -f "$RTP_WHEEL" && "$RTP_WHEEL" == *.whl ]] || fail "RTP_WHEEL must be a wheel file"
        wheel=$(realpath -- "$RTP_WHEEL")
    fi
    result=$(mkdir -p -- "$OUTPUT_DIR" && cd -- "$OUTPUT_DIR" && pwd)
    [[ ! -e "$result/deployment.sh" && ! -e "$result/performance" ]] \
        || fail "Output at $result already belongs to a benchmark. Choose another OUTPUT_DIR."
    mkdir -p "$result/home"
    if [[ -n "${wheel:-}" ]]; then
        docker run --rm --network none --user "$(id -u):$(id -g)" \
            --env HOME=/results/home --volume "$result:/results" \
            --volume "$wheel:/wheel/${wheel##*/}:ro" --entrypoint "$PYTHON_DIR/python" "$image_id" \
            -m pip install --no-deps --target /results/site "/wheel/${wheel##*/}"
    fi
    (
        set -o noclobber
        declare -p E_GPUS P_GPUS D_GPUS PORT_BASE PYTHON_DIR E_PREPROCESS_WORKERS E_VIT_STREAMS \
            E_ARGS P_ARGS D_ARGS FE_ARGS MODEL_ARGS BENCH_CONCURRENCY BENCH_MAX_TOKENS > "$result/deployment.sh"
    )
    printf '%s\n' "$image_id" > "$result/image-id.txt"
    print_plan | tee "$result/placement.txt"
    if command -v rocm-smi >/dev/null; then
        rocm-smi --showmemuse --showclocks > "$result/gpu-before.txt" || true
    fi

    for name in "$@"; do
        docker create --init --name "$name" --label rtp.epd-benchmark=multimodal \
            --network host --ipc host --security-opt label=disable --security-opt seccomp=unconfined \
            --device /dev/kfd --device /dev/dri --group-add "$(stat -c %g /dev/kfd)" \
            --user "$(id -u):$(id -g)" --env "USER=$(id -un)" --env HOME=/results/home \
            --volume "$suite:/bench:ro" --volume "$result:/results" "${offline_mount[@]}" \
            --volume "$model_root:/local_model_root:ro" \
            --entrypoint "$entrypoint" "$image_id" "$launch_argument"
        docker start "$name"
    done
}

require_benchmark_container() {
    local label
    label=$(docker container inspect --format '{{index .Config.Labels "rtp.epd-benchmark"}}' "$CONTAINER_NAME") \
        || fail "Benchmark container $CONTAINER_NAME does not exist"
    [[ "$label" == multimodal ]] || fail "Container $CONTAINER_NAME was not created by this benchmark"
}

replay() {
    require_benchmark_container
    docker exec "$CONTAINER_NAME" bash -euo pipefail -c '
        source /results/deployment.sh
        if [[ ! -r /offline/mm-only.gz ]]; then
            printf "Set OFFLINE_CACHE when creating the container to replay the fixture.\n" >&2
            exit 1
        fi
        if [[ -d /results/site ]]; then export PYTHONPATH="/results/site${PYTHONPATH:+:$PYTHONPATH}"; fi
        export NO_PROXY="*" no_proxy="*"
        export E_GPUS P_GPUS D_GPUS PORT_BASE E_PREPROCESS_WORKERS E_VIT_STREAMS
        export BENCH_CONCURRENCY BENCH_MAX_TOKENS
        "$PYTHON_DIR/python" -B /bench/replay.py 2>&1 | tee -a /results/replay.log
    '
}

case "$action" in
    plan) validate_config; print_plan ;;
    start) deploy bash /bench/services.sh "$CONTAINER_NAME" ;;
    create-roles)
        deploy /bin/sleep infinity "${CONTAINER_NAME}-e" "${CONTAINER_NAME}-p" "${CONTAINER_NAME}-d"
        ;;
    replay) replay ;;
    run) deploy bash /bench/services.sh "$CONTAINER_NAME"; replay ;;
    stop) require_benchmark_container; docker stop -t 8 "$CONTAINER_NAME" ;;
esac
