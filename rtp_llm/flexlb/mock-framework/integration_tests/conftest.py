from functools import partial

import grpc
import pytest
from mock_framework.execution.test.helpers import FRAMEWORK
from tests.support.kvcm import native_kvcm
from tests.support.runtime import running_components

from .support.master_engine_rpc_clients import RpcProtocol

__all__ = ["native_kvcm"]


@pytest.fixture(scope="session")
def rpc_protocol():
    source = FRAMEWORK.parents[1] / "cpp/model_rpc/proto"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(source))
        schedule, master_service = grpc.protos_and_services(
            "flexlb_schedule_service.proto"
        )
        engine, engine_service = grpc.protos_and_services("model_rpc_service.proto")
    return RpcProtocol(schedule, master_service, engine, engine_service)


@pytest.fixture
def start_master_test_cluster(tmp_path):
    return partial(running_components, tmp_path, suite="master_integration")
