import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from rtp_llm.access_logger.json_util import dump_json
from rtp_llm.access_logger.log_utils import get_handler
from rtp_llm.access_logger.py_access_log import PyAccessLog, RequestLog, ResponseLog
from rtp_llm.ops import MultimodalInput
from rtp_llm.server.server_args.util import str2bool
from rtp_llm.structure.request_constants import request_id_field_name

ACCESS_LOGGER_NAME = "access_logger"
QUERY_ACCESS_LOGGER_NAME = "query_access_logger"
MM_ACCESS_LOGGER_NAME = "mm_access_logger"
MM_QUERY_ACCESS_LOGGER_NAME = "mm_query_access_logger"


def _current_trace_ids() -> Optional[Tuple[str, str]]:
    """Returns (trace_id, span_id) hex for the current request span, or None.

    Log-trace correlation (platform deployment convention): lets platform log
    queries join access logs with traces by trace_id. Fail-open — returns None
    when telemetry is inactive/unavailable so the log schema stays unchanged.
    """
    try:
        from rtp_llm.telemetry.tracing import CURRENT_TRACE_STATE

        state = CURRENT_TRACE_STATE.get()
        if state is None or state.server_span is None:
            return None
        ctx = state.server_span.get_span_context()
        if not getattr(ctx, "is_valid", False):
            return None
        return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")
    except Exception:
        return None


def _attach_trace_ids(access_log: PyAccessLog) -> PyAccessLog:
    """Adds trace_id/span_id fields when a request span is active (fail-open)."""
    trace_ids = _current_trace_ids()
    if trace_ids is not None:
        access_log.trace_id, access_log.span_id = trace_ids
    return access_log


def init_logger(
    logger_name: str,
    filename: str,
    log_path: str,
    backup_count: int,
    rank_id: Optional[int] = None,
    server_id: Optional[int] = None,
    async_mode: bool = True,
    disable_access_log: Optional[bool] = None,
) -> None:
    access_logger = logging.getLogger(logger_name)
    # Parsed configuration takes precedence over the legacy environment fallback.
    access_logger.disabled = (
        str2bool(os.environ.get("DISABLE_ACCESS_LOG", "0"))
        if disable_access_log is None
        else disable_access_log
    )
    for old_handler in access_logger.handlers[:]:
        access_logger.removeHandler(old_handler)
        old_handler.close()
    access_logger.parent = None
    if access_logger.disabled:
        return
    handler = get_handler(
        filename, log_path, backup_count, rank_id, server_id, async_mode
    )
    formatter = logging.Formatter("%(message)s")
    if handler is not None:
        handler.setFormatter(formatter)
        access_logger.addHandler(handler)


class AccessLogger:
    def __init__(
        self,
        log_path: str,
        backup_count: int,
        rank_id: Optional[int] = None,
        server_id: Optional[int] = None,
        async_mode: bool = True,
        disable_access_log: Optional[bool] = None,
    ) -> None:
        self.async_mode = async_mode
        self.rank_id = rank_id
        self.server_id = server_id
        self.logger: Optional[logging.Logger] = None
        self.query_logger: Optional[logging.Logger] = None
        if disable_access_log is None:
            disable_access_log = str2bool(os.environ.get("DISABLE_ACCESS_LOG", "0"))
        # Disable before creating handlers/threads, and before serializing any
        # request or response. A no-op file handler alone still pays that cost.
        if disable_access_log:
            return
        init_logger(
            ACCESS_LOGGER_NAME,
            "access.log",
            log_path,
            backup_count,
            rank_id,
            server_id,
            async_mode,
            disable_access_log=disable_access_log,
        )
        init_logger(
            QUERY_ACCESS_LOGGER_NAME,
            "query_access.log",
            log_path,
            backup_count,
            rank_id,
            server_id,
            async_mode,
            disable_access_log=disable_access_log,
        )
        self.logger = logging.getLogger(ACCESS_LOGGER_NAME)
        self.query_logger = logging.getLogger(QUERY_ACCESS_LOGGER_NAME)
        logging.info(
            f"AccessLogger created: async_mode={async_mode}, rank_id={rank_id}, server_id={server_id}"
        )

    @staticmethod
    def is_private_request(request: Dict[str, Any]):
        return request.get("private_request", False)

    def log_access(self, request: Dict[str, Any], response: ResponseLog) -> None:
        if self.logger is None:
            return
        request_log = RequestLog.from_request(request)
        access_log = PyAccessLog(
            request=request_log, response=response, id=request[request_id_field_name]
        )
        self.logger.info(dump_json(_attach_trace_ids(access_log)))

    def log_query_access(self, request: Dict[str, Any]) -> None:
        if self.query_logger is None:
            return
        if not self.is_private_request(request):
            request_log = RequestLog.from_request(request)
            response_log = ResponseLog()
            access_log = PyAccessLog(
                request=request_log,
                response=response_log,
                id=request[request_id_field_name],
            )
            self.query_logger.info(dump_json(_attach_trace_ids(access_log)))

    def log_success_access(self, request: Dict[str, Any], response: Any) -> None:
        if self.logger is None:
            return
        if not self.is_private_request(request):
            response_log = ResponseLog()
            response_log.add_response(response)
            self.log_access(request, response_log)

    def log_exception_access(
        self,
        request: Dict[str, Any],
        exception: BaseException,
        response: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.logger is None:
            return
        response_log = ResponseLog()
        if response is not None:
            response_log.add_response(response)
        response_log.add_exception(exception)
        if not self.is_private_request(request):
            self.log_access(request, response_log)
        else:
            self.log_access(
                {request_id_field_name: request[request_id_field_name]}, response_log
            )


class MMAccessLogger(AccessLogger):
    def __init__(
        self,
        log_path: str,
        backup_count: int,
        rank_id: Optional[int] = None,
        server_id: Optional[int] = None,
        async_mode: bool = True,
        disable_access_log: Optional[bool] = None,
    ) -> None:
        self.async_mode = async_mode
        self.rank_id = rank_id
        self.server_id = server_id
        self.logger: Optional[logging.Logger] = None
        self.query_logger: Optional[logging.Logger] = None
        if disable_access_log is None:
            disable_access_log = str2bool(os.environ.get("DISABLE_ACCESS_LOG", "0"))
        if disable_access_log:
            return
        init_logger(
            MM_ACCESS_LOGGER_NAME,
            "mm_access.log",
            log_path,
            backup_count,
            rank_id,
            server_id,
            async_mode,
            disable_access_log=disable_access_log,
        )
        init_logger(
            MM_QUERY_ACCESS_LOGGER_NAME,
            "mm_query_access.log",
            log_path,
            backup_count,
            rank_id,
            server_id,
            async_mode,
            disable_access_log=disable_access_log,
        )
        self.logger = logging.getLogger(MM_ACCESS_LOGGER_NAME)
        self.query_logger = logging.getLogger(MM_QUERY_ACCESS_LOGGER_NAME)

    def log(
        self,
        logger: Optional[logging.Logger],
        request: List[MultimodalInput],
        exception: Optional[BaseException] = None,
        response: Optional[Any] = None,
        request_id: int = 0,
        external_request_id: str = "",
        upload_log=None,
    ) -> None:
        if logger is None:
            return
        current_time = time.time()
        local_time = time.localtime(current_time)
        log_time = (
            time.strftime("%Y-%m-%d %H:%M:%S", local_time)
            + f".{int((current_time % 1) * 1000):03d}"
        )
        record = {
            "id": request_id,
            "external_request_id": external_request_id or str(request_id),
            "query": (
                MultimodalInput.get_log_strings(request)
                if type(request) is list and hasattr(MultimodalInput, "get_log_strings")
                else [mm_input.to_string() for mm_input in request]
            ),
            "log_time": log_time,
            "exception": str(exception) if exception is not None else None,
            "response": response,
        }
        if upload_log is None or upload_log[0] is None or upload_log[1] is None:
            logger.info(dump_json(record))
            return

        inspection, urls = upload_log

        def write_result(_):
            # Snapshot the ordinary result at embedding completion, and emit it
            # once the worker/parent has finished publishing its upload URLs.
            nonlocal record
            if urls:
                if len(record["query"]) == 1:
                    record["greennet_oss_url"] = urls[0]
                else:
                    record["greennet_oss_urls"] = [
                        urls.get(i) for i in range(len(record["query"]))
                    ]
            try:
                logger.info(dump_json(record))
            finally:
                record = None
                urls.clear()

        inspection.add_done_callback(write_result)

    def log_query_access(
        self,
        mm_inputs: List[MultimodalInput],
        request_id: int = 0,
        external_request_id: str = "",
    ) -> None:
        self.log(
            self.query_logger,
            mm_inputs,
            request_id=request_id,
            external_request_id=external_request_id,
        )

    def log_exception_access(
        self,
        mm_inputs: List[MultimodalInput],
        exception: BaseException,
        request_id: int = 0,
        external_request_id: str = "",
        upload_log=None,
    ) -> None:
        self.log(
            self.logger,
            mm_inputs,
            exception=exception,
            upload_log=upload_log,
            request_id=request_id,
            external_request_id=external_request_id,
        )

    def log_success_access(
        self,
        mm_inputs: List[MultimodalInput],
        response: Any,
        request_id: int = 0,
        external_request_id: str = "",
        upload_log=None,
    ) -> None:
        self.log(
            self.logger,
            mm_inputs,
            response=response,
            upload_log=upload_log,
            request_id=request_id,
            external_request_id=external_request_id,
        )
