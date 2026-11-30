import logging
import os
import tempfile
import time
from typing import Dict, Optional

from typing_extensions import override

from rtp_llm.async_decoder_engine.base_engine import BaseEngine
from rtp_llm.config.engine_config import EngineConfig
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.propose_model.propose_model import ProposeModel
from rtp_llm.multimodal.mm_process_engine import MMProcessEngine
from rtp_llm.multimodal.multimodal_mixin_factory import MultimodalMixinFactory
from rtp_llm.multimodal.tp_vit_dp import (
    TpVitCoordinator,
    TpVitWorker,
    is_single_node_tp,
    tp_vit_dp_enabled,
)
from rtp_llm.ops import RoleType, VitSeparation
from rtp_llm.ops.rtp_llm.rtp_llm_op import RtpLLMOp
from rtp_llm.utils.time_util import timer_wrapper


class LanguageCppEngine(BaseEngine):
    def __init__(
        self,
        model: BaseModel,
        engine_config: EngineConfig,
        propose_model: Optional[ProposeModel] = None,
    ) -> None:
        """Initialize RPCEngine with model and engine configuration.

        Args:
            model: BaseModel instance
            engine_config: EngineConfig instance containing engine and parallelism configs
            propose_model: Optional propose model for speculative decoding
        """
        self.model = model
        self.propose_model = propose_model
        # BaseModel no longer has config attribute, use model_config instead
        self.config = model.model_config
        self.mm_process_engine = None
        self._tp_vit_coordinator: Optional[TpVitCoordinator] = None
        self._tp_vit_worker: Optional[TpVitWorker] = None
        # Gate on the leading stage too: only it admits requests and runs the multimodal processor.
        pc = engine_config.parallelism_config
        is_pp_stage_root = pc.pp_size <= 1 or pc.pp_rank == 0
        is_mm_local_ingress_group = (
            self.model.is_multimodal()
            and self.model.vit_config is not None
            and self.model.vit_config.vit_separation
            == VitSeparation.VIT_SEPARATION_LOCAL
            and is_pp_stage_root
            and engine_config.pd_sep_config.role_type
            in (RoleType.PREFILL, RoleType.DECODE, RoleType.PDFUSION)
        )
        tp_dp_active = (
            is_mm_local_ingress_group
            and tp_vit_dp_enabled(
                self.config.model_type, vit_config=self.model.vit_config
            )
            and pc.tp_size > 1
            and is_single_node_tp(pc)
        )
        base_sock_path: Optional[str] = None
        if tp_dp_active:
            from rtp_llm.models_py.distributed import collective_torch

            base_sock_path = collective_torch.get_cpu_tp_broadcaster_base_path()
            if not base_sock_path:
                base_dir = os.path.join(tempfile.gettempdir(), f"rtp_llm_{os.getuid()}")
                base_sock_path = os.path.join(
                    base_dir,
                    f"ppid{os.getppid()}_port{engine_config.nccl_comm_config.tp_nccl_port}",
                )

        try:
            if is_mm_local_ingress_group and pc.tp_rank == 0:
                logging.info(
                    "TP-ViT-DP status: active=%s (tp_size=%d, single_node=%s, enabled=%s, "
                    "enable_vit_tp_dp=%r, base_sock_path=%s)",
                    tp_dp_active,
                    pc.tp_size,
                    is_single_node_tp(pc),
                    tp_vit_dp_enabled(
                        self.config.model_type, vit_config=self.model.vit_config
                    ),
                    getattr(self.model.vit_config, "enable_vit_tp_dp", None),
                    base_sock_path,
                )
                create_kwargs = {}
                if tp_dp_active:
                    self._tp_vit_coordinator = TpVitCoordinator(
                        tp_size=pc.tp_size,
                        base_sock_path=base_sock_path,
                        dp_rank=pc.dp_rank,
                        pp_rank=pc.pp_rank,
                        local_device=f"cuda:{pc.local_rank}",
                    )
                    create_kwargs["tp_vit_coordinator"] = self._tp_vit_coordinator
                self.mm_process_engine = (
                    MultimodalMixinFactory.create_multimodal_process_engine(
                        model_config=self.model.model_config,
                        engine_config=engine_config,
                        vit_config=self.model.vit_config,
                        device=f"cuda:{pc.local_rank}",
                        **create_kwargs,
                    )
                )
            elif tp_dp_active and pc.tp_rank > 0:
                # Keep self.mm_process_engine = None on tp_rank > 0 so C++
                # RtpLLMOp / ownsMultimodalIngress remains untouched.
                self._tp_vit_worker = TpVitWorker(
                    model_config=self.model.model_config,
                    engine_config=engine_config,
                    vit_config=self.model.vit_config,
                    tp_rank=pc.tp_rank,
                    local_rank=pc.local_rank,
                    base_sock_path=base_sock_path,
                    dp_rank=pc.dp_rank,
                    pp_rank=pc.pp_rank,
                )
                self._tp_vit_worker.start()
                if self._tp_vit_worker.dp_config.warmup:
                    self._tp_vit_worker.warmup()

            self.rtp_llm_op_ = RtpLLMOp(
                engine_config,
                model,
                propose_model,
                self.mm_process_engine,
            )
        except Exception:
            if self.mm_process_engine is not None:
                self.mm_process_engine.stop()
                self.mm_process_engine = None
            if self._tp_vit_coordinator is not None:
                self._tp_vit_coordinator.close()
                self._tp_vit_coordinator = None
            if self._tp_vit_worker is not None:
                self._tp_vit_worker.stop()
                self._tp_vit_worker = None
            raise

    @timer_wrapper(description="start async engine")
    @override
    def _start(self) -> None:
        start_time = time.time()
        self.rtp_llm_op_.start()
        consume_s = time.time() - start_time
        logging.info(f"start rtp_llm_op_ took {consume_s:.2f}s")

    def set_serving(self, serving: bool) -> None:
        self.rtp_llm_op_.set_serving(serving)

    @override
    def _stop(self) -> None:
        # Stop the C++ request entry first so no more embedding calls are issued,
        # then close the local MMProcessEngine (stops its MMScheduler thread and
        # preprocessing executor).
        self.rtp_llm_op_.stop()
        if self.mm_process_engine is not None:
            self.mm_process_engine.stop()
            self.mm_process_engine = None
        if self._tp_vit_coordinator is not None:
            self._tp_vit_coordinator.close()
            self._tp_vit_coordinator = None
        if self._tp_vit_worker is not None:
            self._tp_vit_worker.stop()
            self._tp_vit_worker = None
