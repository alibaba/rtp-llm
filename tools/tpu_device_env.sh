#!/usr/bin/env bash
# Bazel --run_under wrapper for TPU tests (--config=tpu):
# ensures Py3.12 bundle via L0 _oss_io.py, sets LD_LIBRARY_PATH, acquires TPU device flock, probes vbar :8353.
set -u
BUNDLE_ROOT=/tmp/rtp_tpu_ci_py_v4
BUNDLE_LOCK=/tmp/rtp_tpu_ci_bundle.lock
LOCK=/tmp/rtp_tpu_ci_device.lock
BUNDLE_LOCK_TIMEOUT_S=960
DEVICE_LOCK_TIMEOUT_S=1800

[ "${TPU_NO_PY312_BUNDLE:-0}" = "1" ] && [ "${JAX_PLATFORMS:-tpu}" = "cpu" ] && exec "$@"
export JAX_PLATFORMS="${JAX_PLATFORMS:-tpu}"

_PROBE_PY=""
for _c in "${RTP_TPU_PYTHON3:-}" "$(command -v python3 2>/dev/null || true)" /opt/conda310/bin/python3 "$(command -v python 2>/dev/null || true)"; do
    [ -n "$_c" ] && [ -x "$_c" ] && { _PROBE_PY="$_c"; break; }
done

_resolve_oss_io() {
    local _here _b _c _rel="rtp_llm/tpu/_oss_io.py"
    _here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    for _c in "${TPU_OSS_IO_PY:-}" "$_here/../$_rel" "$PWD/$_rel"; do
        [ -n "$_c" ] && [ -f "$_c" ] && { printf '%s\n' "$_c"; return 0; }
    done
    for _b in "${TEST_SRCDIR:-}" "${RUNFILES_DIR:-}" "${BASH_SOURCE[0]}.runfiles"; do
        [ -z "$_b" ] && continue
        for _c in "$_b/$_rel" "$_b/rtp_llm/$_rel" "$_b/external/rtp_llm/$_rel"; do
            [ -f "$_c" ] && { printf '%s\n' "$_c"; return 0; }
        done
    done
    return 1
}

if [ ! -x "$BUNDLE_ROOT/py/bin/python3.12" ]; then
    exec 8>>"$BUNDLE_LOCK"
    _t0=$(date +%s)
    if ! flock -w "$BUNDLE_LOCK_TIMEOUT_S" 8; then
        _h="$(head -n 1 "$BUNDLE_LOCK" 2>/dev/null || true)"
        echo "tpu_device_env: FATAL bundle flock $BUNDLE_LOCK busy after $(($(date +%s) - _t0))s (timeout=${BUNDLE_LOCK_TIMEOUT_S}s, pid=$$${_h:+, holder=$_h})" >&2
        exit 75
    fi
    printf 'pid=%s ts=%s\n' "$$" "$(date -Is)" >"$BUNDLE_LOCK" 2>/dev/null || true
    if [ ! -x "$BUNDLE_ROOT/py/bin/python3.12" ]; then
        [ -z "${TPU_CI_PY_BUNDLE_URL:-}" ] && [ -z "${TPU_OSS_BUCKET:-}" ] && { echo "tpu_device_env: FATAL $BUNDLE_ROOT missing and TPU_CI_PY_BUNDLE_URL / TPU_OSS_BUCKET unset" >&2; exit 2; }
        rm -rf "$BUNDLE_ROOT.tmp" "$BUNDLE_ROOT.tar.gz" "$BUNDLE_ROOT.tar.gz.part."*
        _dl_ok=0; _OSS_IO="$(_resolve_oss_io || true)"
        if [ -n "$_PROBE_PY" ] && [ -n "$_OSS_IO" ]; then
            if "$_PROBE_PY" "$_OSS_IO" --download-bundle "$BUNDLE_ROOT.tar.gz"; then _dl_ok=1
            else
                _rc=$?; rm -f "$BUNDLE_ROOT.tar.gz.part."*
                [ -z "${TPU_CI_PY_BUNDLE_URL:-}" ] && { echo "tpu_device_env: FATAL direct OSS bundle download failed (rc=$_rc)" >&2; exit 2; }
                echo "tpu_device_env: falling back to curl (rc=$_rc)" >&2
            fi
        fi
        if [ "$_dl_ok" != "1" ]; then
            [ -z "${TPU_CI_PY_BUNDLE_URL:-}" ] && { echo "tpu_device_env: FATAL python3/_oss_io.py unavailable for direct OSS signing" >&2; exit 2; }
            _esc=${TPU_CI_PY_BUNDLE_URL//\\/\\\\}; _esc=${_esc//\"/\\\"}
            if ! printf 'url = "%s"\n' "$_esc" | curl -fSL --connect-timeout 30 --speed-time 30 --speed-limit 65536 --max-time 900 -o "$BUNDLE_ROOT.tar.gz" --config - >&2; then
                echo "tpu_device_env: FATAL bundle download failed" >&2; rm -f "$BUNDLE_ROOT.tar.gz"; unset _esc; exit 2
            fi
            unset _esc
        fi
        if ! mkdir -p "$BUNDLE_ROOT.tmp" || ! tar -xzf "$BUNDLE_ROOT.tar.gz" -C "$BUNDLE_ROOT.tmp" || ! rm -rf "$BUNDLE_ROOT" || ! mv "$BUNDLE_ROOT.tmp" "$BUNDLE_ROOT"; then
            echo "tpu_device_env: FATAL bundle install failed" >&2; rm -rf "$BUNDLE_ROOT.tmp" "$BUNDLE_ROOT.tar.gz"; exit 2
        fi
        rm -f "$BUNDLE_ROOT.tar.gz"
    fi
    flock -u 8 2>/dev/null || true; exec 8>&-
fi

export TPU_CI_PY312_PYTHON="$BUNDLE_ROOT/py/bin/python3.12"
export TPU_CI_PY312_SITE="$BUNDLE_ROOT/site"

if [ "${TPU_E2E_HOST_PY310:-0}" = "1" ]; then
    _roots=()
    [ -n "${TEST_SRCDIR:-}" ] && _roots+=("$TEST_SRCDIR")
    [ -n "${RUNFILES_DIR:-}" ] && _roots+=("$RUNFILES_DIR")
    [ "$#" -gt 0 ] && [ -d "$1.runfiles" ] && _roots+=("$1.runfiles")
    _r="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    for _ in 1 2 3 4 5 6 7 8 9 10; do _roots+=("$_r"); _r="$(dirname "$_r")"; [ "$_r" = "/" ] && break; done
    _ld=()
    for _b in "${_roots[@]}"; do for _c in "$_b/rtp_llm/rtp_llm/libs" "$_b/rtp_llm/libs" "$_b/external/rtp_llm/rtp_llm/libs"; do [ -d "$_c" ] && { _ld+=("$_c"); break 2; }; done; done
    for _b in "${_roots[@]}"; do for _c in "$_b"/pip_*_torch_torch/site-packages/torch/lib "$_b"/external/pip_*_torch_torch/site-packages/torch/lib; do [ -d "$_c" ] && { _ld+=("$_c"); break 2; }; done; done
    [ -n "$_PROBE_PY" ] && [ -d "$(dirname "$(dirname "$_PROBE_PY")")/lib" ] && _ld+=("$(dirname "$(dirname "$_PROBE_PY")")/lib")
    [ "${#_ld[@]}" -gt 0 ] && export LD_LIBRARY_PATH="$(IFS=:; echo "${_ld[*]}")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

[ "${JAX_PLATFORMS:-tpu}" = "cpu" ] && exec "$@"

exec 9>>"$LOCK"
_t0=$(date +%s); _wait_s="$DEVICE_LOCK_TIMEOUT_S"; _kind="device flock $LOCK"
[ "${TPU_MULTI_NODE_GANG:-0}" = "1" ] && { _wait_s="${TPU_GANG_LOCK_TIMEOUT_S:-90}"; _kind="multi-node gang run flock $LOCK"; }
if ! flock -w "$_wait_s" 9; then
    _h="$(head -n 1 "$LOCK" 2>/dev/null || true)"
    echo "tpu_device_env: FATAL $_kind busy after $(($(date +%s) - _t0))s (timeout=${_wait_s}s, pid=$$${_h:+, holder=$_h})" >&2
    exit 75
fi
printf 'pid=%s ts=%s\n' "$$" "$(date -Is)" >"$LOCK" 2>/dev/null || true

[ -z "$_PROBE_PY" ] && [ -x "$TPU_CI_PY312_PYTHON" ] && _PROBE_PY="$TPU_CI_PY312_PYTHON"
if [ -z "${LIBTPU_INIT_ARGS:-}" ] && [ -n "$_PROBE_PY" ]; then
    _vbar=$("$_PROBE_PY" -c 'import socket
def ok(h):
 try: socket.create_connection((h,8353),timeout=3.0).close(); return True
 except OSError: return False
if ok("127.0.0.1"): print("127.0.0.1:8353")
else:
 for ln in open("/proc/net/route").readlines()[1:]:
  f=ln.split()
  if len(f)>2 and f[1]=="00000000":
   r=int(f[2],16); gw=".".join(str(r>>(8*i)&255) for i in range(4))
   if ok(gw): print(f"{gw}:8353")
   break' 2>/dev/null || true)
    [ -n "$_vbar" ] && export LIBTPU_INIT_ARGS="--vbar_control_service_url=$_vbar" && echo "tpu_device_env: vbar endpoint $_vbar" >&2 || echo "tpu_device_env: WARNING no reachable vbar endpoint (:8353)" >&2
fi
exec "$@"
