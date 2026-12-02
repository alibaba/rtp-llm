import os

from rtp_llm.server.server_args.util import str2bool


def init_server_group_args(parser, server_config):
    ##############################################################################################################
    # Server Configuration
    ##############################################################################################################
    server_group = parser.add_argument_group("Server Configuration")
    server_group.add_argument(
        "--enable_scr",
        env_name="RTPLLM_ENABLE_SCR",
        bind_to=(server_config, "enable_scr"),
        type=str2bool,
        default=False,
        help="Enable RTP-LLM participation in SCR checkpoint/restore.",
    )
    server_group.add_argument(
        "--frontend_metrics_enable",
        env_name="RTP_LLM_FRONTEND_METRICS_ENABLE",
        bind_to=(server_config, "frontend_metrics_enable"),
        type=str2bool,
        default=False,
        help="Enable per-request frontend latency and token metrics.",
    )
    server_group.add_argument(
        "--frontend_server_count",
        env_name="FRONTEND_SERVER_COUNT",
        bind_to=(server_config, "frontend_server_count"),
        type=int,
        default=4,
        help="前端服务器启动进程数量",
    )
    server_group.add_argument(
        "--start_port",
        env_name="START_PORT",
        bind_to=(server_config, "start_port"),
        type=int,
        default=8088,
        help="服务启动端口",
    )
    server_group.add_argument(
        "--timeout_keep_alive",
        env_name="TIMEOUT_KEEP_ALIVE",
        bind_to=(server_config, "timeout_keep_alive"),
        type=int,
        default=5,
        help="健康检查的超时时间",
    )
    server_group.add_argument(
        "--frontend_server_id",
        env_name="FRONTEND_SERVER_ID",
        bind_to=(server_config, "frontend_server_id"),
        type=int,
        default=0,
        help="前端服务器序号",
    )
    server_group.add_argument(
        "--worker_info_port_num",
        env_name="WORKER_INFO_PORT_NUM",
        bind_to=(server_config, "worker_info_port_num"),
        type=int,
        default=9,
        help="worker的总的端口的数量",
    )
    server_group.add_argument(
        "--shutdown_timeout",
        env_name="SHUTDOWN_TIMEOUT",
        bind_to=(server_config, "shutdown_timeout"),
        type=int,
        default=-1,
        help="Process manager shutdown timeout in seconds. Non-positive values are accepted for compatibility and bounded to the default timeout.",
    )
    server_group.add_argument(
        "--monitor_interval",
        env_name="MONITOR_INTERVAL",
        bind_to=(server_config, "monitor_interval"),
        type=int,
        default=1,
        help="Process manager monitor interval in seconds",
    )
