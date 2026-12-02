
def extract_data(envs):
    data = []
    prefixes = [
        'internal_source/rtp_llm/test/smoke/',
        'rtp_llm/test/smoke/',
    ]
    for env in envs:
        if env.startswith('MULTI_TASK_PROMPT='):
            # Use index('=')+1 instead of split('=')[1] so a value containing
            # '=' (e.g. a query-string or kv-style fragment) is preserved in
            # full. Starlark has no maxsplit, so split() would silently drop
            # everything after the first '='.
            value = env[env.index('=') + 1:]
            for prefix in prefixes:
                if value.startswith(prefix):
                    data.append(value[len(prefix):])
                    break
    return data

def extract_multi_task_prompt_data(smoke_args):
    """Extract --multi_task_prompt paths from smoke_args for Bazel data dependencies"""
    data = []
    args_to_check = []

    # Collect all argument strings to check
    if type(smoke_args) == 'string':
        args_to_check = [smoke_args]
    elif type(smoke_args) == 'dict':
        args_to_check = smoke_args.values()

    # Extract --multi_task_prompt paths
    for args_str in args_to_check:
        if "--multi_task_prompt" in args_str:
            tokens = args_str.split(" ")
            for i in range(len(tokens)):
                if tokens[i] == '--multi_task_prompt' and i + 1 < len(tokens):
                    path = tokens[i + 1]
                    for prefix in [
                        'internal_source/rtp_llm/test/smoke/',
                        'rtp_llm/test/smoke/',
                    ]:
                        if path.startswith(prefix):
                            relative_path = path[len(prefix):]
                            if relative_path not in data:
                                data.append(relative_path)
                            break
                    break
    return data

def get_world_size_from_smoke_args(smoke_args):
    """Parse --tp_size, --dp_size, --pp_size, --world_size from smoke_args to compute gpu count."""
    if not smoke_args:
        return 1
    args_to_check = []
    if type(smoke_args) == "string":
        args_to_check = [smoke_args]
    elif type(smoke_args) == "dict":
        args_to_check = smoke_args.values()
    else:
        return 1
    max_world = 1
    for s in args_to_check:
        parts = s.split(" ")
        world_size = None
        tp = 1
        pp = 1
        dp = 1
        skip_until = -1
        for i in range(len(parts)):
            if i < skip_until:
                continue
            if parts[i] == "--world_size" and i + 1 < len(parts):
                world_size = int(parts[i + 1])
                skip_until = i + 2
                continue
            if parts[i] == "--tp_size" and i + 1 < len(parts):
                tp = int(parts[i + 1])
                skip_until = i + 2
                continue
            if parts[i] == "--dp_size" and i + 1 < len(parts):
                dp = int(parts[i + 1])
                skip_until = i + 2
                continue
            if parts[i] == "--pp_size" and i + 1 < len(parts):
                pp = int(parts[i + 1])
                skip_until = i + 2
                continue
        size = world_size if world_size != None else tp * pp * dp
        if size > max_world:
            max_world = size
    return max_world

def get_aiter_envs(name, envs):
    for env in envs:
        k, _ = env.split('=')
        if 'AITER_ASM_DIR' == k:
            return []
    # relative path to cwd where rtp_llm.start_server is launched in MagaServerManager
    # files in bazel-out/k8-opt/bin
    return ["AITER_ASM_DIR=../../../../../../../bin/internal_source/rtp_llm/test/smoke/" + name + ".runfiles/pip_gpu_rocm_torch_amd_aiter/site-packages/aiter_meta/hsa/"]

SMOKE_FRAMEWORK_DEPS = [
    "//rtp_llm/test/utils:maga_server_manager",
    "//rtp_llm/test/utils:test_util",  # smoke srcs import port_util/coredump_util
    "//rtp_llm:anthropic_api",
    "//rtp_llm:uvicorn",
    "//rtp_llm:fastapi",
    "//rtp_llm:psutil",
    "//rtp_llm:tiktoken",
    "//rtp_llm:testlib",
    "//rtp_llm:pydantic",
    "//rtp_llm:json5",
    "//rtp_llm:dashscope",
    "//rtp_llm:jieba",
    "//rtp_llm:partial_json_parser",
    "//rtp_llm:openai",
    "//rtp_llm/test/utils:device_resource",
]

SMOKE_CASE_TAGS = ["smoke_case", "manual"]

def _require_single_gpu_type(macro_name, name, gpu_type):
    if len(gpu_type) != 1:
        fail("%s %s: gpu_type must contain exactly one hardware tag, got %s" % (macro_name, name, gpu_type))
    return gpu_type[0]

def custom_smoke_test(name, main, smoke_args="", args=[], gpu_type=[], tags=[], data=[], deps=[], test_envs={}):
    """Defines a smoke_case py_test with its own unittest main.

    Bypasses the entry.py framework while inheriting the framework deps, tags,
    GPU exec_properties and legacy_create_init guarantees. smoke_args is the
    single source for GPU reservation, server arguments and WORLD_SIZE."""
    gpu = _require_single_gpu_type("custom_smoke_test", name, gpu_type)
    gpu_count = get_world_size_from_smoke_args(smoke_args)
    case_env = {
        "GPU_COUNT": str(gpu_count),
        "SMOKE_ARGS": smoke_args,
        "WORLD_SIZE": str(gpu_count),
        "PYTHONNOUSERSITE": "1",
    }
    case_env.update(test_envs)
    native.py_test(
        name = name,
        main = main,
        srcs = [main],
        args = args,
        timeout = "eternal",
        deps = SMOKE_FRAMEWORK_DEPS + deps,
        data = data,
        env = case_env,
        # Local runs inherit the shared root from the shell; CI overrides it with
        # --test_env. Declared here only: these are the remote-cache smoke cases.
        env_inherit = ["REMOTE_JIT_DIR"],
        exec_properties = {
            "gpu": gpu,
            "gpu_count": str(gpu_count),
        },
        tags = tags + SMOKE_CASE_TAGS + [gpu],
        legacy_create_init = 0,
        visibility = ["//visibility:public"],
    )
    return name

def _json_escape(value):
    return value.replace("\\", "\\\\").replace("\"", "\\\"")

def smoke_test(name, task_info, tags=[], envs=[], gpu_type=[], data=[], smoke_args="",
               kvcm_envs=[], sleep_time_qr=0, kill_remote=False, concurrency_test=False,
               test_envs={}, env_inherit=[], exec_gpu_count=None):
    gpu = _require_single_gpu_type("smoke_test", name, gpu_type)
    is_tpu = gpu == "Tv7x" or gpu.startswith("TPU")
    path = '/'.join(task_info.split('/')[:-1])
    data = data + native.glob([path + '/*.pt',
                               path + '/*.jpg',
                               path + '/*.jpeg',
                               path + '/*.mp4'])
    multi_task_data = extract_multi_task_prompt_data(smoke_args)
    for item in multi_task_data:
        if item not in data:
            data.append(item)
    gpu_count = 0
    if type(smoke_args) == 'dict':
        part_env_list = []
        for k, role_args in smoke_args.items():
            v = envs.get(k, []) if type(envs) == "dict" else []
            world_size = get_world_size_from_smoke_args(role_args)
            v = v + ['WORLD_SIZE=' + str(world_size)]
            if k != "frontend":
                gpu_count += world_size
            part_env_list.append("\"" + k + "\": " + "[" + ",".join(["\"" + _json_escape(x) + "\"" for x in v]) +  "]")
            data.extend(extract_data(v))
        env_str = "'{" + ','.join(part_env_list) + "}'"
    else:
        envs_list = envs if type(envs) == "list" else []
        world_size = get_world_size_from_smoke_args(smoke_args)
        envs_list = envs_list + ['WORLD_SIZE=' + str(world_size)]
        gpu_count += world_size
        env_str = "[" + ",".join(["\\\"" + _json_escape(x) + "\\\"" for x in envs_list]) +  "]"
        data.extend(extract_data(envs_list))

    if type(smoke_args) == 'string':
        smoke_args_str = "\"" + smoke_args + "\""
    elif type(smoke_args) == 'dict':
        part_args_list = []
        for k, v in smoke_args.items():
            part_args_list.append("\"" + k + "\": " + "\"" + _json_escape(v) + "\"")
        smoke_args_str = "'{" + ','.join(part_args_list) + "}'"
    elif type(smoke_args) == 'list':
        smoke_args_str = "\"" + " ".join(smoke_args) + "\""
    else:
        fail("unknown smoke_args type: " + str(type(smoke_args)))

    kvcm_envs_str = "[" + ",".join(["\\\"" + x + "\\\"" for x in kvcm_envs]) + "]"

    local_srcs = native.glob(["*.py", "mainse/*.py"])
    has_entry = bool([f for f in local_srcs if f == "entry.py" or f.endswith("/entry.py")])
    if has_entry:
        all_srcs = local_srcs
        entry_main = "entry.py"
        extra_deps = ["//rtp_llm/tpu:engine"] if is_tpu else []
    else:
        all_srcs = local_srcs + ["//rtp_llm/test/smoke:entry.py"]
        entry_main = "//rtp_llm/test/smoke:entry.py"
        extra_deps = ["//rtp_llm/tpu:engine"] if is_tpu else []
        data = data + ["//rtp_llm/test/smoke:smoke_framework_srcs"]

    eff_exec_gpu_count = exec_gpu_count if exec_gpu_count != None else (4 if is_tpu else gpu_count)
    test_env = {"GPU_COUNT": str(gpu_count)}
    test_env.update(test_envs)

    native.py_test(
        name = name,
        main = entry_main,
        srcs = all_srcs,
        timeout = "eternal",
        imports = [".."] if has_entry else ["../../../../rtp_llm/test", ".."],
        deps = SMOKE_FRAMEWORK_DEPS + extra_deps + select({
            "//conditions:default": [],
        }),
        data = data + [
            task_info,
            "data/prompt_candidates.json",
            "//rtp_llm:sdk",
        ],
        tags = tags + SMOKE_CASE_TAGS + [gpu],
        legacy_create_init=0,
        args = [
            "--suite_name", name,
            "--task_info", task_info,
            "--envs", env_str,
            "--gpu_card", gpu,
            "--smoke_args", smoke_args_str,
            "--kvcm_envs", kvcm_envs_str,
            "--sleep_time_qr", str(sleep_time_qr),
            "--kill_remote", str(kill_remote),
            "--concurrency_test", str(concurrency_test),
        ],
        exec_properties = {
            'gpu':gpu,
            'gpu_count': str(eff_exec_gpu_count),
        },
        env_inherit = env_inherit,
        env = test_env,
    )
    return name


def shared_smoke_test(name, test):
    """Reference an identical smoke case without creating another GPU test action.

    Suite expansion selects the canonical test once even when both names appear
    in a containing suite. The reference is not a distinct inference mode.
    """
    native.test_suite(
        name = name,
        tests = [test],
    )
    return name
