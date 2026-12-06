## Multimodal Part Debug and Separate Deployment

### Multimodal Development

A multimodal model refers to an LLM that incorporates multimodal inputs. Currently, the primary input format is URLs, which are distinguished by specific placeholders using OpenAI formatting. Each multimodal model has its unique preprocessing pipeline but must implement the following interfaces:

* The multimodal model must inherit from `MultimodalMixin` in `rtp_llm/models/multimodal/multimodal_mixin.py` and instantiate `mm_part` as the processing class for multimodal inputs.

* `mm_part` has various interface implementations based on input types, such as images, videos, or audio. The logic must be self-consistent, with the most critical interfaces being `process_input`, `get_preprocess_params`, and `embedding`:

    * `process_input` includes all CPU preprocessing tasks: such as downloading from URLs, resizing images, etc. These operations do not involve the GPU and are executed concurrently as subprocesses. It uses

    * `get_preprocess_params` provides additional model-related inputs for process_input as dict. Note that model itself should not be passed directly to avoid hidden additional GPU memory overhead in subprocesses.

    * `embedding` handles GPU-based transformation of preprocessed inputs into outputs.

* For model weights, the required weights must be registered in `ModelConfig` under `mm_related_params.vit_weights`. Refer to `BaseVitWeights` for specific implementation logic.

### Debug

Start multimodal part.

``` bash
START_PORT=12345 \
VIT_SEPARATION=1 \
ACT_TYPE=bf16 \
MODEL_TYPE=qwen2_5_vl \
CHECKPOINT_PATH=/path/to/Qwen2.5-VL-3B \
/opt/conda310/bin/python -m rtp_llm.start_server
```

Start a grpc client.

``` Python
from rtp_llm.cpp.proto.model_rpc_service_pb2_grpc import (
    MultimodalRpcServiceStub,
)

from rtp_llm.cpp.proto.model_rpc_service_pb2 import (
    MultimodalInputPB,
    MultimodalInputsPB
)

from rtp_llm.utils.grpc_util import trans_tensor

import grpc
import torch

def trans_multimodal_input(urls):
    input_pb = MultimodalInputsPB()
    for url in urls:
        mm_input_pb = MultimodalInputPB()
        mm_input_pb.multimodal_url = url
        mm_input_pb.multimodal_type = 1
        mm_input_pb.mm_preprocess_config.width = -1
        mm_input_pb.mm_preprocess_config.height = -1
        mm_input_pb.mm_preprocess_config.min_pixels = -1
        mm_input_pb.mm_preprocess_config.max_pixels = -1
        mm_input_pb.mm_preprocess_config.fps = -1
        mm_input_pb.mm_preprocess_config.min_frames = -1
        mm_input_pb.mm_preprocess_config.max_frames = -1

        input_pb.multimodal_inputs.append(mm_input_pb)

    return input_pb

def main():
    with grpc.insecure_channel('localhost:12346', options=[('grpc.max_receive_message_length', 1024 * 1024 * 1024),
                                                           ('grpc.max_send_message_length', 1024 * 1024 * 1024)]) as channel:
        stub = MultimodalRpcServiceStub(channel)
        response = stub.RemoteMultimodalEmbedding(trans_multimodal_input(['/mnt/nas1/hf/llava-v1.5-7b/1.jpg']))
    for res in response.multimodal_outputs:
        print(trans_tensor(res.multimodal_embedding))
        print(trans_tensor(res.multimodal_pos_id))

if __name__ == '__main__':
    main()
```

hints: Grpc port is START_PORT + 1.

### ATOM Qwen4 image workers on MI308X

For an independent ViT zone, start `rtp_llm.start_server` with `ROLE_TYPE=VIT` and
`--vit_separation 1`. The example below uses one service process on the selected
GPU. Its two C++ forward threads use distinct HIP streams and share the engine's
weights and embedding cache. `--mm_preprocess_max_workers` controls the C++ image
preprocessing pool independently.

```bash
ROLE_TYPE=VIT HIP_VISIBLE_DEVICES=4 python -m rtp_llm.start_server \
  --checkpoint_path "$CHECKPOINT" --tokenizer_path "$CHECKPOINT" \
  --model_type qwen4_exp --external_model_packages atom.plugin.rtpllm.models \
  --tp_size 1 --vit_separation 1 --vit_server_count 1 \
  --vit_cpp_streams 2 --mm_preprocess_max_workers 2
```

An MI308X ROCm deployment can include the external-weight, dynamic image
graph, runner bridge and preprocessing extension for Qwen3.8-Flash-Next-PTPC-FP8.
The worker matches the vision graph configuration, ATOM embedding and tower
classes, dtype, GPU target, and framework build versions. The vision signature
includes the LayerNorm epsilon that ATOM reads from `text_config`. Compatible
checkpoints share the compiled graph and bind their own ViT weights at runtime.
Legacy manifests use the same compatibility check once their original config
digest matches the packaged reference configuration. A matching deployment needs
no artifact paths, compiler or writable Torch extension cache for ViT.
With no stream count configured it uses one native lane. Set
`--vit_cpp_streams 4` for four lanes, or `--vit_cpp_streams 0` for the standard
scheduler. Without a matching bundle the default is the standard scheduler.
Explicit model and bridge paths together with a positive stream count still
override discovery.

A release bundle installs the graph, its weight manifest, the runner bridge
and the preprocessing extension under
`multimodal/native_vit/precompiled/qwen38_flash_next_mi308x/`.
The release compiler reads the packaged
`rtp_llm/multimodal/native_vit/configs/qwen38_flash_next_ptpc_fp8/config.json`
and uses temporary BF16 tensors. The serving model supplies the checkpoint
weights at runtime. To add a vision architecture, add a compatible export and
forward adapter and validate it against the serving tower before adding a
bundle.

### Run the ViT zone in the Decode container

Allocate two GPUs to the Decode container and run
`rtp_llm.start_decode_with_vit` as its entry point. The launcher inherits the
container's GPU visibility for both roles. It waits for Decode to finish
initializing its KV cache, then launches the ViT zone with one worker process on
each visible GPU and the C++ proxy from the ROCm wheel.

```bash
exec python -m rtp_llm.start_decode_with_vit \
  --decode-port 31600 --vit-port 30800 --health-port 30250 \
  --decode-args \
    --checkpoint_path "$CHECKPOINT" --tokenizer_path "$CHECKPOINT" \
    --model_type qwen4_exp --tp_size 2 --ep_size 2 --dp_size 1 \
    --kv_cache_mem_mb "$DECODE_KV_CACHE_MB" \
  --vit-args \
    --checkpoint_path "$CHECKPOINT" --tokenizer_path "$CHECKPOINT" \
    --model_type qwen4_exp --vit_cpp_streams 4 --mm_preprocess_max_workers 4 \
    --use_local_preprocess true
```

Include the deployment's existing Decode options and environment for P/D routing,
speculative decoding, and RDMA. Size Decode's KV cache to leave room on each GPU
for the ViT weights, workspace, and embedding cache. The launcher configures
inline gRPC for the ViT tensor transport and defaults to `split_idle` routing.

Use `GET :30250/health` as the container readiness probe. It returns 200 after
Decode and both ViT workers report ready and 503 during startup, degraded
readiness, and shutdown. Publish the Decode and ViT endpoints from the same
deployment instance. For this example, ViT discovery uses the external
`30800` service port and its proxy listens for gRPC on `30801`. Use instance
addresses reachable by the other EPD roles.

On termination the launcher withdraws readiness and stops Decode before ViT so
that in-flight image requests can finish. Set the deployment termination grace
period to cover both services' drain budgets. `--shutdown-timeout` bounds how
long the launcher waits for each service to stop.

### JPEG support when building outside the ROCm images

The image build supplies a JPEG-enabled torchvision. For a standalone
deployment, install a compatible JPEG-enabled torchvision in the Python
environment used by the release script and the serving process. The RTP-LLM wheel
contains the C++ resize implementation. When torchvision lacks libjpeg support,
the native worker logs a warning on its first JPEG fallback and the Python
preprocessor handles those images.

On MI308X with ROCm 7.2 and PyTorch `2.9.1+git7e1940d`, the following source
build uses torchvision commit `b919bd0c56abbb3c5ca056a3a458af9fd1cabf52`.
Activate the matching Python 3.10 environment with PyTorch, NumPy, Pillow,
setuptools and wheel installed. The build also needs GCC/G++ 12, Ninja, and
the system JPEG and PNG development headers (`libjpeg-turbo-devel` and
`libpng-devel` on ALinux 3).

```bash
git clone https://github.com/pytorch/vision.git
cd vision
git checkout --detach b919bd0c56abbb3c5ca056a3a458af9fd1cabf52

python - <<'PY'
from pathlib import Path

setup = Path("setup.py")
source = setup.read_text()
old = 'define_macros += [("WITH_HIP", None)]\n            nvcc_flags = []'
assert source.count(old) == 1
flags = '["--offload-arch=gfx942", "-fno-gpu-rdc"]'
setup.write_text(source.replace(old, old.replace("[]", flags)))
PY

export ROCM_HOME=/opt/rocm FORCE_CUDA=1 MAX_JOBS=4
export TORCHVISION_USE_JPEG=1 TORCHVISION_USE_PNG=1 TORCHVISION_USE_NVJPEG=0
export BUILD_VERSION=0.24.0+rocm7.2.0.gitb919bd0c.jpeg1
export PYTORCH_VERSION="$(python -c 'import torch; print(torch.__version__)')"
python setup.py bdist_wheel
python -m pip install --no-deps --force-reinstall dist/torchvision-*.whl
cd ..
```

Confirm that the installed package can actually decode a JPEG before building
or running RTP-LLM.

```bash
python - <<'PY'
from io import BytesIO
from PIL import Image
import torch
from torchvision.io import decode_jpeg

image = BytesIO()
Image.new("RGB", (8, 6)).save(image, format="JPEG")
data = torch.frombuffer(bytearray(image.getvalue()), dtype=torch.uint8)
assert tuple(decode_jpeg(data).shape) == (3, 6, 8)
PY
```

### Compiled vision execution

The graph binds its read-only inputs to the loaded ATOM tower at startup. Each
C++ lane dequeues tensors, submits the graph on its HIP stream and records an
event. RTP publishes embeddings to the cache and completes requests after that
event. These lanes share one set of weights inside the worker process. Startup
runs one forward on each worker thread and stream in sequence before advertising
readiness, so a burst of first requests can use already initialized lanes.
Previously exported embedded graphs can still use the rebuilt bridge. Old
bridges use the earlier Python callback path.

The default export accepts one BF16 image grid of `[1, 40, 18]` per item.
To export the dynamic still-image tower, the release precompiler emits `vit-dynamic.so` and its adjacent
`vit-dynamic.inputs.json`. The ViT processor supplies patches as `[N, 1536]` with
`N = H * W` for grid `[1, H, W]`. H and W must both be positive and even.
The graph accepts 8 through 65,536 patches in groups of four and returns
`[N / 4, 2560]`. The runtime computes ATOM-compatible position and rotary tables for each image
at execution time. A native job holds its
tables through completion on its HIP stream, then releases them. Each lane uses the
execution buffers allocated by AOTInductor for its input. Available GPU memory bounds concurrent image sizes.
Unsupported inputs retain the existing eager handling. The compiled and eager
backends can produce different BF16 embeddings and feature hashes.

For an inline-gRPC zone, the wheel built by
`bazel build --config=rocm //rtp_llm:rtp_llm` includes a CPU-built
`multimodal/native_vit/vit_rpc_proxy`. The build uses GCC, CMake and Ninja.
The proxy statically links its gRPC runtime. To launch through the ViT
supervisor, locate the installed executable and pass its path.

```bash
proxy=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("rtp_llm").origin).with_name("multimodal") / "native_vit" / "vit_rpc_proxy")')
# Include --vit_cpp_proxy_bin "$proxy" in the ViT server arguments.
```

The [MI308X EPD launcher](../../scripts/mi308x_vit_epd/run.sh) starts this
executable with two independent E workers. Set `E_GPUS`, `P_GPUS` and
`D_GPUS` to choose placement, then run `bash scripts/mi308x_vit_epd/run.sh plan`.
Use `start` to launch, or `create-roles` to create separate role containers.
Set `RTP_IMAGE` to an image with the wheel installed, or set `RTP_WHEEL` to
install the wheel into the configured image at launch time. Set
`OFFLINE_CACHE` to the fixture directory when using `replay` or `run`.

P uses the zone's normal gRPC address. With one ViT process, the supervisor
starts the proxy there and the worker on the next port. The worker serves HTTP
health and profiling on the usual HTTP port.

For two independent MI308X replicas behind the same C++ proxy, set
`HIP_VISIBLE_DEVICES=4,5 CUDA_VISIBLE_DEVICES=4,5` and pass
`--tp_size 1 --vit_server_count 2 --vit_cpp_streams 2` with the C++ proxy option above. The supervisor assigns visible device
ordinals 0 and 1 in order. Each worker loads its own weights on its assigned
GPU and shares its cache and weights between that worker's two forward threads.

To divide a multi-image request between two idle replicas, set
`--vit_proxy_load_balance_strategy split_idle`. On the inline URL-image path
the proxy reserves both workers, sends contiguous groups in parallel, and
returns one response in the original image order. Idle means that the proxy
has no outstanding calls to either worker. When either worker is busy, or the
request contains a single image, it sends the whole request to the healthy
worker with the fewest outstanding calls. It rotates between tied workers.

With public gRPC port B, worker i uses gRPC B+2i+1 and HTTP B+2i+2 (i starts at
zero). Reserve these ports as well as the public HTTP port. An HTTP management
process serves aggregate health and fans profiling requests out to all workers.
Inference RPCs go straight through C++. Routing defaults to round robin over
healthy workers; `--vit_proxy_load_balance_strategy least_connections` selects
the worker with the fewest active RPCs. The proxy probes each backend and
readmits recovered workers. `--vit_proxy_min_healthy_workers` sets the readiness
threshold (default one). Multi-worker cache status returns an empty directory
because cache keys belong to individual processes. For RDMA use the existing
Python proxy.
