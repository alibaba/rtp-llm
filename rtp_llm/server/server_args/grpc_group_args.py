import argparse
import json
import logging
from functools import partial

DEFAULT_GRPC_MAX_SERVER_POLLERS = 4
DEFAULT_DASH_SC_GRPC_MAX_MESSAGE_BYTES = 1024 * 1024 * 1024
_DASH_SC_DEFAULT_SERVER_RECV_BYTES = DEFAULT_DASH_SC_GRPC_MAX_MESSAGE_BYTES
# Model RPC (C++ GenerateStreamCall path) allows 1GiB receive / metadata on both ends.
_MODEL_GRPC_DEFAULT_JSON = '{"client_config": {"grpc.max_receive_message_length": 1073741824, "grpc.max_send_message_length": 1073741824, "grpc.max_metadata_size": 1073741824}, "server_config": {"grpc.max_receive_message_length": 1073741824, "grpc.max_send_message_length": 1073741824, "grpc.max_metadata_size": 1073741824,"grpc.max_concurrent_streams": 100000, "grpc.max_connection_idle_ms": 600000, "grpc.http2.min_recv_ping_interval_without_data_ms": 1000, "grpc.http2.max_ping_strikes": 1000}}'


def default_model_grpc_config_json() -> str:
    """Model RPC gRPC JSON plus ``max_server_pollers``.

    max_server_pollers>0 sets C++ sync server
    SetSyncServerOption(MAX_POLLERS, value) per completion queue.
    """
    obj = json.loads(_MODEL_GRPC_DEFAULT_JSON)
    obj["max_server_pollers"] = DEFAULT_GRPC_MAX_SERVER_POLLERS
    return json.dumps(obj, separators=(",", ":"))


def default_dash_sc_grpc_config_json() -> str:
    obj = json.loads(default_model_grpc_config_json())
    obj["server_config"][
        "grpc.max_receive_message_length"
    ] = _DASH_SC_DEFAULT_SERVER_RECV_BYTES
    return json.dumps(obj, separators=(",", ":"))


def _grpc_config_from_json(grpc_config):
    """创建类型转换函数，将 JSON 字符串转换为 GrpcConfig

    这个函数直接修改传入的 grpc_config 对象，而不是创建新对象。
    返回 grpc_config 对象本身（虽然不会被使用，因为 bind_to=None）。
    """

    def converter(json_str):
        if json_str is None or json_str == "":
            return grpc_config
        try:
            grpc_config.from_json(json_str)
            logging.debug(f"Initialized gRPC config from JSON: {json_str}")
            return grpc_config
        except Exception as e:
            logging.warning(f"Failed to parse gRPC config JSON: {e}")
            raise argparse.ArgumentTypeError(f"Invalid gRPC config JSON: {e}") from e

    return converter


def _keepalive_ms(value, *, default):
    try:
        milliseconds = int(value)
        if 0 < milliseconds <= 2**31 - 1:
            return milliseconds
    except (ValueError, TypeError):
        pass
    logging.warning("Invalid gRPC keepalive value %r, using %d ms", value, default)
    return default


_keepalive_interval = partial(_keepalive_ms, default=10000)
_keepalive_timeout = partial(_keepalive_ms, default=5000)


def init_model_grpc_group_args(parser, grpc_config):
    ##############################################################################################################
    # gRPC Configuration
    ##############################################################################################################
    grpc_group = parser.add_argument_group("gRPC Configuration")

    default_json = default_model_grpc_config_json()

    grpc_group.add_argument(
        "--grpc_keepalive_time_ms",
        env_name="RTP_LLM_GRPC_KEEPALIVE_TIME_MS",
        bind_to=(grpc_config, "grpc_keepalive_time_ms"),
        type=_keepalive_interval,
        default=10000,
        help="RPC client keepalive interval in milliseconds.",
    )
    grpc_group.add_argument(
        "--grpc_keepalive_timeout_ms",
        env_name="RTP_LLM_GRPC_KEEPALIVE_TIMEOUT_MS",
        bind_to=(grpc_config, "grpc_keepalive_timeout_ms"),
        type=_keepalive_timeout,
        default=5000,
        help="RPC client keepalive timeout in milliseconds.",
    )
    # 初始化默认值
    grpc_config.from_json(default_json)

    grpc_group.add_argument(
        "--grpc_config_json",
        env_name="GRPC_CONFIG_JSON",
        bind_to=None,  # 不需要绑定，type 函数已经直接修改了 grpc_config
        type=_grpc_config_from_json(grpc_config),
        default=default_json,
        help='gRPC configuration as JSON string. Format: {"client_config": {...}, "server_config": {...}, "max_server_pollers": 4}',
    )


def init_grpc_group_args(parser, grpc_config):
    return init_model_grpc_group_args(parser, grpc_config)


def init_dash_sc_grpc_group_args(parser, dash_sc_grpc_config):
    dash_sc_group = parser.add_argument_group("DashSc gRPC Configuration")

    default_json = default_dash_sc_grpc_config_json()
    dash_sc_grpc_config.from_json(default_json)

    dash_sc_group.add_argument(
        "--dash_sc_grpc_config_json",
        env_name="DASH_SC_GRPC_CONFIG_JSON",
        bind_to=None,
        type=_grpc_config_from_json(dash_sc_grpc_config),
        default=default_json,
        help='DashSc gRPC configuration as JSON string. Format: {"client_config": {...}, "server_config": {...}}',
    )
