import logging
import os
import sys
import time
import traceback

from setproctitle import setproctitle

from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.config.server_config_setup import set_parallelism_config

CUR_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(str(CUR_PATH), ".."))

from rtp_llm.config.log_config import setup_logging
from rtp_llm.ops import RoleType
from rtp_llm.utils.concurrency_controller import (
    ConcurrencyController,
    set_global_controller,
)
from rtp_llm.utils.scr_template_utils import (
    ScrParticipantManifest,
    arrive_scr_template_barrier,
    is_scr_template_phase_active,
)

setup_logging()


def _install_hot_hook_runtime(role: str) -> None:
    try:
        from rtp_llm.utils.hot_hook_runtime import install_if_enabled

        if install_if_enabled():
            logging.info("RTP hot hook runtime installed for %s", role)
    except Exception as e:
        logging.error("failed to install RTP hot hook runtime for %s: %s", role, e)


def start_frontend_server(
    rank_id: int,
    server_id: int,
    global_controller: ConcurrencyController,
    py_env_configs: PyEnvConfigs,
    service_draining=None,
    scr_manifest: ScrParticipantManifest | None = None,
):
    from rtp_llm.metrics import kmonitor

    kmonitor.bind_service_draining(service_draining)
    _install_hot_hook_runtime(f"frontend_rank_{rank_id}_server_{server_id}")
    # Set rank_id and server_id on the passed config so port properties match this rank
    logging.info(
        f"[PROCESS_START]Start frontend server process rank_{rank_id}_server_{server_id}"
    )
    start_time = time.time()
    from rtp_llm.frontend.frontend_app import FrontendApp

    if rank_id == 0 and server_id == 0:
        logging.info(f"import FrontendApp took {time.time() - start_time:.2f}s")

    py_env_configs.server_config.frontend_server_id = server_id
    # Sync parallelism_config (and ffn_disaggregate_config) with world_rank, same as backend
    parallelism = py_env_configs.parallelism_config
    world_rank = rank_id
    if (
        scr_manifest is not None
        and parallelism.world_size > parallelism.local_world_size
    ):
        # The launcher supplies a local serving rank for the participant key.
        # The virtual address must be selected with the global rank.
        world_rank += parallelism.world_rank
    set_parallelism_config(
        parallelism,
        world_rank,
        py_env_configs.ffn_disaggregate_config,
        py_env_configs.prefill_cp_config,
    )
    py_env_configs.server_config.set_local_rank(
        py_env_configs.parallelism_config.local_rank
    )
    py_env_configs.distribute_config.set_local_rank(
        py_env_configs.parallelism_config.local_rank
    )
    setproctitle(f"rtp_llm_frontend_server_rank_{rank_id}_server_{server_id}")

    try:
        set_global_controller(global_controller)
        separated_frontend = py_env_configs.role_config.role_type == RoleType.FRONTEND
        app = FrontendApp(py_env_configs, separated_frontend)

        def on_prebind() -> None:
            if not is_scr_template_phase_active():
                return
            if scr_manifest is None:
                raise RuntimeError(
                    "SCR template phase is active but the serving participant manifest is missing"
                )
            worker_id = scr_manifest.worker_id("frontend", f"{rank_id}:{server_id}")
            result = arrive_scr_template_barrier(
                worker_id=worker_id,
                worker_num=scr_manifest.worker_num,
                generation=scr_manifest.generation or None,
                fail_closed=True,
            )
            logging.info(
                "sCR frontend reached prebind arrival worker_id=%d worker_num=%d result=%r",
                worker_id,
                scr_manifest.worker_num,
                result,
            )

        app.start(on_prebind=on_prebind)
    except BaseException as e:
        logging.error(
            f"start frontend server error: {e}, trace: {traceback.format_exc()}"
        )
        raise e
    return app
