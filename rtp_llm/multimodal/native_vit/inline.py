import torch

from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import TensorPB
from rtp_llm.utils.cuda_graph_gate import cuda_graph_gate

from .qwen_image_preprocess import load_extension

_FIELDS = {
    torch.float32: (TensorPB.DataType.FP32, "fp32_data"),
    torch.int32: (TensorPB.DataType.INT32, "int32_data"),
    torch.float16: (TensorPB.DataType.FP16, "fp16_data"),
    torch.bfloat16: (TensorPB.DataType.BF16, "bf16_data"),
}


def pack_tensor_into(out, tensor):
    if tensor is None:
        return 0
    dtype, field = _FIELDS[tensor.dtype]
    with cuda_graph_gate.operation():
        payload = load_extension().inline_tensor_payload(tensor)
    out.data_type = dtype
    out.shape.extend(tensor.shape)
    setattr(out, field, payload)
    return len(payload)


def pack_tensor(tensor):
    out = TensorPB()
    pack_tensor_into(out, tensor)
    return out
