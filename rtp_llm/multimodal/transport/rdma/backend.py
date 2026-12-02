import logging
import os
from typing import TYPE_CHECKING, Dict, List

import torch

from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    MMRdmaSlotPB,
    MultimodalInputsPB,
    MultimodalOutputPB,
)
from rtp_llm.multimodal.mm_process_engine import MMEmbeddingRes
from rtp_llm.multimodal.transport.base import MMOutputResult, MMTransportBackend

if TYPE_CHECKING:
    from rtp_llm.ops import MMRdmaExporter

TRANSPORT_RDMA = "rdma"


class RdmaOutputBackend(MMTransportBackend):
    """Export output to registered device memory and return descriptors."""

    name = TRANSPORT_RDMA

    def __init__(self, exporter: "MMRdmaExporter"):
        self._exporter = exporter
        self._export_many = (
            getattr(exporter, "export_embeddings", None)
            if os.environ.get("VIT_RDMA_EXPORT_NO_CONCAT", "1") != "0"
            else None
        )

    @classmethod
    def create(cls, rdma_config, local_device_id: int = 0) -> "RdmaOutputBackend":
        # Barex reads this independent process-wide limit when its pool is initialized.
        os.environ.setdefault(
            "ARPC_RDMA_MEMPOOL_GPU_MAX_TOTAL_BYTES", str(rdma_config.max_receipt_bytes)
        )
        from rtp_llm import ops

        ops.ensure_rdma_ops_loaded()
        exporter = ops.MMRdmaExporter(rdma_config, local_device_id)
        if not exporter.enabled():
            raise RuntimeError("RDMA output exporter is disabled")
        return cls(exporter)

    def transfer(
        self, request: MultimodalInputsPB, res: MMEmbeddingRes
    ) -> MMOutputResult:
        if not request.support_rdma:
            raise RuntimeError(
                "RDMA transport was selected but the client did not advertise RDMA support"
            )
        if not res.embeddings:
            raise RuntimeError("RDMA transport received no multimodal embeddings")
        if not res.embeddings[0].is_cuda:
            raise RuntimeError("RDMA transport requires CUDA multimodal embeddings")

        first = res.embeddings[0]
        pos = None
        if res.position_ids is not None and len(res.position_ids) > 0:
            pos = torch.concat(res.position_ids).to(device=first.device).contiguous()
        extras = []
        if res.extra_input is not None and len(res.extra_input) > 0:
            extras = [e.to(device=first.device).contiguous() for e in res.extra_input]
        if len(res.embeddings) == 1 and first.ndim > 0:
            desc_bytes_list = self._exporter.export_embedding(
                first.contiguous(), pos, extras
            )
        elif self._export_many is not None and all(
            e.dtype == first.dtype
            and e.device == first.device
            and e.ndim > 0
            and e.shape[1:] == first.shape[1:]
            and e.numel() > 0
            for e in res.embeddings
        ):
            desc_bytes_list = self._export_many(res.embeddings, pos, extras)
        else:
            merged = torch.cat(res.embeddings).contiguous()
            desc_bytes_list = self._exporter.export_embedding(merged, pos, extras)

        if not desc_bytes_list:
            emb_bytes = sum(e.numel() * e.element_size() for e in res.embeddings)
            raise RuntimeError(
                "RDMA output export returned no descriptors "
                f"(embedding_bytes={emb_bytes}, "
                f"pos={pos is not None}, extra_count={len(extras)})"
            )

        slots: List[MMRdmaSlotPB] = []
        parse_error = None
        for desc_bytes in desc_bytes_list:
            try:
                if not desc_bytes:
                    raise ValueError("empty RDMA descriptor")
                slot = MMRdmaSlotPB()
                slot.ParseFromString(desc_bytes)
                if not slot.rdma_descriptor.lease_id:
                    raise ValueError("RDMA descriptor has no release handle")
                slots.append(slot)
            except (
                Exception
            ) as error:  # noqa: BLE001 - parse remaining release handles first
                if parse_error is None:
                    parse_error = error

        if parse_error is not None:
            self._roll_back(slots)
            raise RuntimeError(
                f"invalid RDMA descriptor: {parse_error}"
            ) from parse_error

        try:
            return self._make_receipt(res, slots)
        except Exception:
            self._roll_back(slots)
            raise

    @staticmethod
    def _make_receipt(res, slots):
        receipt = MultimodalOutputPB(split_size=[e.shape[0] for e in res.embeddings])
        role_bytes: Dict[int, int] = {}
        for slot in slots:
            receipt.output_rdma_slots.add().CopyFrom(slot)
            for role, tensor in zip(slot.roles, slot.rdma_descriptor.tensors):
                role_bytes[role] = role_bytes.get(role, 0) + tensor.nbytes
        return MMOutputResult(
            receipt=receipt,
            transport=TRANSPORT_RDMA,
            payload_embedding_bytes=role_bytes.get(MMRdmaSlotPB.EMBEDDING, 0),
            payload_pos_bytes=role_bytes.get(MMRdmaSlotPB.POS_ID, 0),
            payload_extra_bytes=role_bytes.get(MMRdmaSlotPB.EXTRA_INPUT, 0),
        )

    def _roll_back(self, slots: List[MMRdmaSlotPB]) -> None:
        handles = [
            slot.rdma_descriptor.lease_id
            for slot in slots
            if slot.rdma_descriptor.lease_id
        ]
        if not handles:
            return
        try:
            self._exporter.release(handles)
        except Exception:
            logging.exception(
                "[VIT] failed to roll back RDMA slots after descriptor parse failure"
            )

    def offer(self, handles: List[str]) -> bool:
        return self._exporter.offer(handles)

    def claim(self, handles: List[str]) -> bool:
        return self._exporter.claim(handles)

    def release(self, handles: List[str]) -> None:
        self._exporter.release(handles)
