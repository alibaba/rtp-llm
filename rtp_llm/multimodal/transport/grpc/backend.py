import torch

from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    MultimodalInputsPB,
    MultimodalOutputPB,
)
from rtp_llm.multimodal.transport.base import (
    MMOutputResult,
    MMTerminalBackend,
)
from rtp_llm.multimodal.mm_process_engine import MMEmbeddingRes
from rtp_llm.utils.grpc_util import trans_from_tensor

TRANSPORT_BYTES = "bytes"


def _tensor_pb_bytes(tensor_pb) -> int:
    return (
        len(tensor_pb.fp32_data)
        + len(tensor_pb.int32_data)
        + len(tensor_pb.fp16_data)
        + len(tensor_pb.bf16_data)
    )


class GrpcInlineOutputBackend(MMTerminalBackend):
    """Encode the payload directly in the gRPC receipt."""

    name = TRANSPORT_BYTES

    def __init__(self, pack_tensor=None, *, pack_into=None):
        self._pack_tensor = pack_tensor or trans_from_tensor
        self._pack_into = pack_into

    def _write(self, dest, tensors):
        tensor = tensors[0] if len(tensors) == 1 else torch.concat(tensors)
        if self._pack_into is not None:
            return self._pack_into(dest, tensor)
        packed = self._pack_tensor(tensor)
        dest.CopyFrom(packed)
        return _tensor_pb_bytes(packed)

    def transfer(
        self, request: MultimodalInputsPB, res: MMEmbeddingRes
    ) -> MMOutputResult:
        receipt = MultimodalOutputPB()
        embedding_bytes = pos_bytes = extra_bytes = 0
        if res.embeddings:
            receipt.split_size.extend(e.shape[0] for e in res.embeddings)
            embedding_bytes = self._write(receipt.multimodal_embedding, res.embeddings)
            if res.position_ids is not None and len(res.position_ids) > 0:
                pos_bytes = self._write(receipt.multimodal_pos_id, res.position_ids)
            if res.extra_input is not None:
                for extra in res.extra_input:
                    extra_bytes += self._write(receipt.multimodal_extra_input.add(), [extra])
        return MMOutputResult(
            receipt=receipt,
            transport=TRANSPORT_BYTES,
            payload_embedding_bytes=embedding_bytes,
            payload_pos_bytes=pos_bytes,
            payload_extra_bytes=extra_bytes,
        )
