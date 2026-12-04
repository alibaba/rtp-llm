# Breaking changes

本文档记录可能影响现有部署的默认行为或协议变更，便于撰写 release notes 与 PR 说明。英文摘要见各节 **Summary**。

---

## Requests on separate Prefill and Decode deployments

**Summary.** Decode uses a P2P handoff to Prefill. Requests that previously relied on local generation on the Prefill server now return `INVALID_PARAMS` (605). This includes prompt scoring, beam search, multiple return sequences, at most one new token, and requests that explicitly disable PD separation.

Route those requests to a combined Prefill/Decode (PDFUSION) deployment. Expand multimodal inputs before submitting them to a separated backend. Use Master admission for supported P2P batches. Clients should handle parameter rejection before retrying the same request on a separated backend.

## Expert load balancing

**Summary.** Expert rearrangement now defaults to off (`--eplb_update_time=0`). To enable it, select `EPLB` or `ALL` at startup and set a positive update interval. The statistics window defaults to 100 steps and must fit within the interval. For example, use `--eplb_mode EPLB --eplb_update_time 20 --eplb_stats_window_size 10`.

Remove `--balance_method`, `--eplb_balance_layer_per_step`, `--eplb_force_repack`, `--eplb_control_step` and `--eplb_test_mode` from launch commands. The runtime reads EPLB configuration at startup. Replace calls to `/update_eplb_config` with an updated launch configuration and restart.

## JIT cache unified local root and remote snapshot boundary

**Introduced in:** [PR #1112](https://github.com/alibaba/rtp-llm/pull/1112) (JIT remote cache).

**Summary:** Managed JIT toolchains write their compilation caches under
`<LOCAL_JIT_DIR>/v2/<scope_id>/<component>/`. The local root defaults to
`/tmp/rtp-llm/.jit_cache`. The scope ID includes this path, GPU architecture,
CUDA/ROCm toolkit, C++ runtime, torch ABI, compile flags, and managed package
versions. Set `REMOTE_JIT_DIR` to restore and publish snapshots under
`<REMOTE_JIT_DIR>/v2/<scope_id>/<time_ns>-<host>.jit_snapshot.tar.zst`.
Local redirection stays on when this setting is empty.

**Impact and migration:** Component cache variables you do not set explicitly are
redirected: `FLASHINFER_WORKSPACE_BASE`, `DG_JIT_CACHE_DIR`,
`TRTLLM_DG_CACHE_DIR`, `TILELANG_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`,
`AITER_JIT_DIR`, `FLYDSL_RUNTIME_CACHE_DIR`, `TVM_FFI_CACHE_DIR`,
`CUTE_DSL_CACHE_DIR`, and `TRITON_CACHE_DIR` — preset one to keep its existing
path. Retain old caches until the new layout is verified, and copy artifacts only
between identical `scope_id`s. `DG_JIT_REMOTE_CACHE_DIR` and `deep_gemm_python/`
are not migrated.

`REMOTE_JIT_DIR` must be a trusted, writable absolute path or FUSE URI and needs
capacity monitoring; the local root is shared under `/tmp` as `01777` plus a
default ACL, so artifacts and snapshots can fill a tmpfs. Production images need
`setfacl`/`getfacl` — without them setup fails open and stays local.
`JIT_CACHE_SETUP_TIMEOUT_S` (default `180`; `-1` waits without limit) bounds the
snapshot restore only: build-scope probing runs before it and can add tens of
seconds on a cold host. `JIT_CACHE_RESTORED`, `JIT_CACHE_FAIL_OPEN`, and a
`JIT shared root ... mode ...` line report status.

Use `--local_jit_dir` or `LOCAL_JIT_DIR` to select a writable absolute directory
on a mount that permits loading shared libraries. With cache management enabled,
a failed directory check stops backend startup. A failed build-environment probe
or unavailable ACL tools let the backend cold-start with the component caches.
Preset component paths remain in effect. Changing the root selects a new scope
because compiled artifacts embed absolute paths.

**Rollback:** Unset `REMOTE_JIT_DIR` to stop remote restore and publication.
`--manage_jit_cache=0` (`MANAGE_JIT_CACHE=0`) disables the feature outright: no
local redirection, no snapshot restore or publication, and neither the component
cache variables nor the local root is touched.

**Security:** Use this only inside a trusted, single-tenant container. Any
participating UID can replace artifacts that a peer process later `dlopen`s, and
remote snapshots carry no provenance check; the path, lock, and tar guards protect
against accidents, not against a malicious co-tenant. Trust a remote writer
exactly as much as you would trust it to execute code inside your container.

---

## `worker_info_port_num` default `8` → `9` (DashSc gRPC / port layout)

**Introduced in:** [PR #813](https://github.com/alibaba/rtp-llm/pull/813) (DashSc gRPC, `develop/dash_sc`).

**Summary:** The CLI/env default for `--worker_info_port_num` / `WORKER_INFO_PORT_NUM` changed from **8** to **9** (`rtp_llm/server/server_args/server_group_args.py`, `rtp_llm/config/py_config_modules.py` `MIN_WORKER_INFO_PORT_NUM`). Worker listen ports are laid out as
`base = start_port + rank_id * worker_info_port_num`, then fixed offsets (RPC, cache store, embedding RPC, DashSc gRPC at **base + 8**, etc.).

**Impact:**

- **Single rank (`rank_id = 0`)**: `base` is unchanged (still `start_port`). Offsets within the block still land on the same absolute ports as before **only if** you also did not rely on “next rank” occupying a specific slot; DashSc gRPC now uses **base + 8**, which required a wider stride so ranks do not overlap.
- **Multiple ranks / distributed setups** that relied on the **old stride 8**: bases for `rank_id ≥ 1` **shift** (`start_port + rank * 8` → `start_port + rank * 9`). Service discovery, firewalls, and docs that hard-coded old ports **must be updated**.

**Migration:**

1. Reconfigure discovery and firewall rules to the new layout (default `9`).
2. Do not set `--worker_info_port_num 8` or `WORKER_INFO_PORT_NUM=8` for services with DashSc gRPC enabled; startup validation requires `worker_info_port_num >= 9`.

See also: [DashSc gRPC — listen ports](../backend/DashSc-gRPC.md).
