"""Content-inspection coordination, isolated from GPU computation.

The CPU-source path never rewrites model URLs. Legacy adapters retain their
media rewrite contract until they opt into the CPU preprocessing sidecar.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple
from weakref import WeakValueDictionary

from rtp_llm.config.exceptions import FtRuntimeException
from rtp_llm.multimodal.greennet_hook import (
    GreenNetVerdict,
    inspection_fields,
    verdict_scope,
)
from rtp_llm.multimodal.media_network import image_result
from rtp_llm.multimodal.mm_embedding_cache import MMEmbeddingCacheEntry
from rtp_llm.multimodal.mm_inspection_tickets import InspectionTickets
from rtp_llm.multimodal.mm_work_item import _input_has_url
from rtp_llm.multimodal.source_download_executor import SourceDownloadExecutor
from rtp_llm.ops import MultimodalInput
from rtp_llm.telemetry import vit_media

# Per-request override of the process-wide GreenNet switch. ``None`` follows
# the provider configuration; ``False`` forces inspection off; ``True`` still
# requires the provider to be enabled.
input_inspection_override: ContextVar[Optional[bool]] = ContextVar(
    "input_inspection_override", default=None
)


class InspectionTimeoutError(concurrent.futures.TimeoutError):
    """A threaded timeout that survives Python 3.10's asyncio Future bridge.

    asyncio converts the exact concurrent.futures.TimeoutError type back into
    asyncio.TimeoutError when chaining futures; a subtype preserves the public
    engine's existing isinstance(..., concurrent.futures.TimeoutError) contract.
    """


class SourceInspection:
    """Hand off original media from native downloads or workers to the audit loop."""

    def __init__(self, request=None):
        self.request = request
        self.sources = concurrent.futures.Future()
        self.verdict = None
        self._lock = threading.Lock()
        self._worker_futures = []
        self._cancelled = False

    def bind_work_item(self, item, index):
        if self.request is not None:
            item.inspection_request = SimpleNamespace(
                **vars(self.request), input_index_offset=index
            )
            indices = getattr(self.request, "upload_indices", ())
            item.inspection_request.upload_indices = indices[
                index : index + len(item.mm_inputs)
            ]

    def track_work_item(self, item):
        if item.inspection_future is not None:
            with self._lock:
                if self._cancelled:
                    item.inspection_future.cancel()
                else:
                    self._worker_futures.append(item.inspection_future)

    def supply(self, mm_inputs, sources, cached_entries, worker_futures=()):
        # Only the owning request calls supply; cancellation may race with it.
        with self._lock:
            future = self.sources
            if future is None or future.cancelled():
                raise concurrent.futures.CancelledError("Inspection already ended")
            future.set_result((mm_inputs, sources, cached_entries, worker_futures))

    def supply_native_downloads(self, work_items):
        """Bind a complete group of original HTTP bodies before CPU preprocessing."""
        media, downloads = [], []
        for item in work_items:
            batch = item.source_download
            if (
                not item.capture_inspection_sources
                or batch is None
                or not batch.v41
                or any(job is None for job in batch.jobs)
            ):
                return False
            media.extend(item.mm_inputs)
            downloads.extend(batch.jobs)
        if not downloads:
            return False
        remaining = len(downloads)
        sources = [None] * remaining

        def deliver(done, index):
            nonlocal remaining
            try:
                body = image_result(done.result())
            except Exception:
                # Preprocessing propagates the typed download error and cancels
                # this handoff. An incomplete batch cannot be inspected.
                return
            with self._lock:
                future = self.sources
                if future is None or future.done() or self._cancelled:
                    return
                sources[index] = body
                remaining -= 1
                if remaining == 0:
                    future.set_result((media, sources, (), ()))

        # A completion callback only hands off a reference. All provider I/O
        # stays on the existing request-scoped inspection loop.
        for index, job in enumerate(downloads):
            job.add_done_callback(lambda done, i=index: deliver(done, i))
        return True

    def supply_work_items(self, work_items):
        """Bind the audit to the bytes that produced each embedding."""
        source_inputs, sources, cached_entries = [], [], []
        worker_futures = []
        producers = {
            item.cache_entry: item
            for item in work_items
            if (
                item.inspection_sources is not None
                or item.inspection_future is not None
            )
            and item.cache_entry is not None
        }
        for item in work_items:
            producer = producers.get(item.cache_entry, item)
            if producer.inspection_future is not None:
                worker_futures.append(producer.inspection_future)
            elif producer.inspection_sources is not None:
                source_inputs.extend(item.mm_inputs)
                sources.extend(producer.inspection_sources)
            elif item.cache_entry is not None:
                cached_entries.append(
                    (
                        item.cache_key,
                        item.cache_entry,
                        list(item.mm_inputs),
                        item.inspection_request or self.request,
                    )
                )
            else:
                raise RuntimeError("Missing CPU inspection sources")
        self.supply(source_inputs, sources, cached_entries, worker_futures)

    def cancel(self):
        with self._lock:
            self._cancelled = True
            if self.sources is not None:
                self.sources.cancel()
            futures, self._worker_futures = self._worker_futures, []
        for future in futures:
            future.cancel()
        if self.verdict is not None:
            self.verdict.cancel()


class MMInspectionCoordinator:
    def __init__(self, mm_part, vit_config, hash_key_cache, provider, report_error):
        self.mm_part = mm_part
        self.vit_config = vit_config
        self._hash_key_cache = hash_key_cache
        self._greennet_provider = provider
        self.report_vit_error = report_error
        self._greennet_loop = None
        self._greennet_loop_closed = False
        self._greennet_loop_thread = None
        self._greennet_loop_lock = threading.Lock()
        self._greennet_timeout_s = float(vit_config.mm_timeout_ms or 120000) / 1000.0
        self.tickets = InspectionTickets(ttl=max(300, self._greennet_timeout_s * 2))
        self._cached_inspection_lock = threading.Lock()
        self._native_cached_inspections = WeakValueDictionary()
        self._source_download_executor = SourceDownloadExecutor(
            vit_config.vit_source_download_concurrency
        )

    def _greennet_enabled(self) -> bool:
        # Effective enablement (internal source present AND runtime flag on).
        # A per-request ``disable`` overrides the process-wide switch; a
        # per-request ``enable`` still requires the provider to be enabled.
        # When off, every greennet path is skipped so behavior is identical to
        # the pre-greennet engine — no asyncio loop, no rewrite, no inspect.
        if input_inspection_override.get() is False:
            return False
        return self._greennet_provider.is_enabled()

    def _request_scoped_inspection(self) -> bool:
        return self._greennet_enabled() and (
            inspection_fields.get() is not None
            or getattr(self.mm_part, "inspection_verdict_is_request_scoped", False)
        )

    def routing_approved(self, key):
        if getattr(self.mm_part, "inspection_verdict_is_request_scoped", False):
            return False
        fields = inspection_fields.get()
        if fields is None:
            return self._hash_key_cache.greennet_passed(key)
        return self._greennet_provider.routing_approval(key, fields)

    def remember_routing_approval(self, media, fields):
        self._greennet_provider.remember_routing_approval(media, fields)

    def _approve_cached_entries(self, entries, verdict: GreenNetVerdict) -> None:
        if not verdict.passed or self._request_scoped_inspection():
            return
        for cache_key, entry in entries:
            entry.set_greennet_verdict(verdict, checked=True)
            self._hash_key_cache.mark_greennet_passed(cache_key, entry.generation)

    def cached_decision(self, key, entry, media, deadline, request):
        # Producer-backed entries already have a decision future. An unchecked
        # cache hit needs its own asynchronous submission, shared across waiters.
        with self._cached_inspection_lock:
            fields = getattr(request, "inspection_headers", {})
            policy = verdict_scope(fields)
            if getattr(
                entry, "inspection_scope", None if fields else b""
            ) == policy and (entry.expects_greennet or entry.greennet_passed):
                return entry.inspection_decision()
            scope = (request.user_id, request.service_name, policy)
            native_key = None
            if getattr(entry, "_native_cell", None) is not None:
                native_key = (entry.generation, scope)
                active = self._native_cached_inspections.get(native_key)
                if active is not None and not active.done():
                    return active
            previous = getattr(entry, "_cached_inspection", None)
            if previous is not None:
                previous_scope, previous_request, future = previous
                if previous_scope == scope and (
                    previous_request == request.id or not future.done()
                ):
                    return future
            _, future, handle = self._begin_sources(
                [media], request, None, deadline, self._ensure_greennet_loop()
            )
            handle.supply([], [], [(key, entry, [media], request)])
            entry._cached_inspection = (scope, request.id, future)
            if native_key is not None:
                self._native_cached_inspections[native_key] = future
            return future

    def _ensure_greennet_loop(self) -> asyncio.AbstractEventLoop:
        """Lazily start the dedicated asyncio loop that hosts greennet inspect
        tasks. The loop runs in a daemon thread so background uploads / POSTs
        survive across worker-thread calls."""
        with self._greennet_loop_lock:
            if self._greennet_loop_closed:
                raise RuntimeError("GreenNet loop is closed")
            if self._greennet_loop is None:
                loop = asyncio.new_event_loop()

                def run_loop():
                    asyncio.set_event_loop(loop)
                    try:
                        loop.run_forever()
                    finally:
                        try:
                            pending = asyncio.all_tasks(loop)
                            for task in pending:
                                task.cancel()
                            if pending:
                                loop.run_until_complete(
                                    asyncio.gather(*pending, return_exceptions=True)
                                )
                            loop.run_until_complete(loop.shutdown_asyncgens())
                            loop.run_until_complete(self._greennet_provider.close())
                        finally:
                            loop.close()
                            asyncio.set_event_loop(None)

                thread = threading.Thread(
                    target=run_loop, daemon=True, name="greennet-loop"
                )
                thread.start()
                self._greennet_loop = loop
                self._greennet_loop_thread = thread
        return self._greennet_loop

    @vit_media.inspection
    def _begin_greennet(
        self,
        mm_inputs: List[MultimodalInput],
        entry: Optional[MMEmbeddingCacheEntry] = None,
        request_id: int = 0,
        user_id: str = "",
        service_name: str = "",
        deadline: Optional[float] = None,
        worker_sources: bool = False,
        external_request_id: str = "",
        cached_embedding: bool = False,
        upload_urls=None,
    ) -> Tuple[
        List[MultimodalInput], Optional["concurrent.futures.Future"], Optional[Any]
    ]:
        """Return inference inputs, the verdict future and cancellation handle.

        Native downloads and supporting CPU workers supply original encoded bytes.
        This path does not rewrite or download inference URLs here. Legacy media
        adapters retain their existing download/frame-extraction rewrite contract.
        Inspection runs independently on the GreenNet loop in both cases.

        If ``entry`` is given, a done-callback stamps the verdict onto it the
        moment inspection finishes — so ``WaitGreenNetVerdict`` unblocks without
        waiting for ViT. Caller is responsible for cancelling ``handle``.

        On a no-op provider, returns the inputs unchanged with no future/handle
        (and stamps a passing verdict on ``entry`` if provided)."""
        if not self._greennet_enabled():
            if entry is not None:
                entry.set_greennet_verdict(GreenNetVerdict(passed=True), checked=False)
            return mm_inputs, None, None

        loop = self._ensure_greennet_loop()
        req = SimpleNamespace(
            # Never replace the numeric ID used by scheduling/cancellation.
            id=external_request_id or str(request_id),
            upload_indices=tuple(
                vit_media.input_index(item, getattr(entry, "upload_input_index", index))
                for index, item in enumerate(mm_inputs)
            ),
            model_name=(inspection_fields.get() or {}).get("model", ""),
            inspection_headers=inspection_fields.get() or {},
            user_id=user_id,
            service_name=service_name,
            greennet_passed=(
                len(mm_inputs) == 1
                and _input_has_url(mm_inputs[0])
                and self.routing_approved(mm_inputs[0].cache_key())
            ),
        )
        if upload_urls is not None:
            # RPC indices can be sparse when a hash lookup submits only misses.
            positions = {idx: pos for pos, idx in enumerate(req.upload_indices)}

            def on_image_upload(index, url):
                upload_urls[positions[index]] = url

            req.on_image_upload = on_image_upload
        if deadline is None:
            deadline = time.monotonic() + self._greennet_timeout_s
        if (
            worker_sources
            and self.mm_part.supports_inspection_sources
            and not getattr(self.mm_part, "inspection_verdict_is_request_scoped", False)
        ):
            if req.greennet_passed:
                if entry is not None:
                    entry.set_greennet_verdict(GreenNetVerdict(passed=True))
                return mm_inputs, None, None
            return self._begin_sources(mm_inputs, req, entry, deadline, loop)
        ownership_lock = threading.Lock()
        abandoned = threading.Event()
        unclaimed = {}

        reuse_cached = (
            cached_embedding
            and self.mm_part.supports_inspection_sources
            and not getattr(self.mm_part, "inspection_verdict_is_request_scoped", False)
        )

        async def prepare():
            source_inputs = None
            prepare_sources = getattr(self.mm_part, "prepare_inspection_inputs", None)
            if callable(prepare_sources):
                source_inputs = await self._source_download_executor.run(
                    prepare_sources,
                    mm_inputs,
                    self.vit_config,
                    deadline=deadline,
                    cancellation_event=abandoned,
                )
                if source_inputs is not None and len(source_inputs) != len(mm_inputs):
                    raise ValueError(
                        "inspection source preparation changed input count"
                    )
            if abandoned.is_set():
                raise asyncio.CancelledError()
            with vit_media.stage("greennet.prepare"):
                if reuse_cached and source_inputs is None:
                    handle = await self._greennet_provider.reinspect_cached(
                        req, mm_inputs
                    )
                else:
                    req.cache_image_verdicts = source_inputs is None and not getattr(
                        self.mm_part, "inspection_verdict_is_request_scoped", False
                    )
                    handle = await self._greennet_provider.preprocess_and_submit(
                        req, source_inputs if source_inputs is not None else mm_inputs
                    )
            # A provider may finish concurrently with timeout, or even suppress
            # cancellation. Keep ownership until the waiting thread takes it.
            with ownership_lock:
                if not abandoned.is_set():
                    unclaimed["handle"] = handle
                    return handle, source_inputs
            handle.cancel()
            raise asyncio.CancelledError()

        preprocess_future = asyncio.run_coroutine_threadsafe(prepare(), loop)
        try:
            handle, source_inputs = preprocess_future.result(
                timeout=max(0.0, deadline - time.monotonic())
            )
            with ownership_lock:
                unclaimed.pop("handle", None)
        except BaseException:
            with ownership_lock:
                abandoned.set()
                late_handle = unclaimed.pop("handle", None)
            preprocess_future.cancel()
            self._cancel_greennet(late_handle)
            raise

        try:
            # A model can pin lossless source bytes while the safety provider
            # builds its own preview. Its verdict still gates cache publication
            # and every result; only the inference input is preserved here.
            rewritten = list(
                source_inputs if source_inputs is not None else handle.rewritten_inputs
            )

            async def wait_verdict():
                try:
                    with vit_media.stage("greennet"):
                        verdict = await asyncio.wait_for(
                            handle.wait_result(),
                            timeout=max(0.0, deadline - time.monotonic()),
                        )
                        vit_media.record_verdict(verdict)
                        return verdict
                except asyncio.TimeoutError as error:
                    # Python 3.10 has distinct asyncio/concurrent timeout types.
                    # Keep the public threaded engine's existing exception contract.
                    raise InspectionTimeoutError(
                        "GreenNet deadline exceeded"
                    ) from error

            verdict_future = asyncio.run_coroutine_threadsafe(wait_verdict(), loop)
        except BaseException:
            self._cancel_greennet(handle)
            raise
        if entry is not None:

            def _stamp(fut: "concurrent.futures.Future") -> None:
                try:
                    verdict = fut.result()
                except FtRuntimeException as error:
                    entry.set_greennet_error(error)
                    return
                except Exception as error:  # noqa: BLE001 - convert to process error
                    inspect_error = RuntimeError(f"greennet inspect failed: {error}")
                    self.report_vit_error(inspect_error, entry)
                    verdict = GreenNetVerdict(
                        passed=False, code=11, message=str(inspect_error)
                    )
                    try:
                        setattr(verdict, "_vit_error_qps_reported", True)
                    except Exception:
                        pass
                try:
                    entry.set_greennet_verdict(verdict)
                except Exception as error:
                    self.report_vit_error(error, entry)

            verdict_future.add_done_callback(_stamp)
        return rewritten, verdict_future, handle

    def _begin_sources(self, mm_inputs, request, entry, deadline, loop):
        handoff = SourceInspection(request)

        async def inspect():
            handle = None
            try:

                async def run():
                    nonlocal handle
                    source_inputs, sources, cached_entries, worker_futures = (
                        await asyncio.wrap_future(handoff.sources)
                    )
                    with handoff._lock:
                        handoff.sources = None
                    for (
                        cache_key,
                        cached,
                        cached_inputs,
                        cached_request,
                    ) in cached_entries:
                        if (
                            cached.greennet_passed
                            and not self._request_scoped_inspection()
                        ):
                            continue
                        if not cached_inputs:
                            raise RuntimeError(
                                "Cached embedding has no inspection input"
                            )
                        # This cache key identifies an immutable URL, so a hit
                        # without an approval can be audited independently.
                        request_for_cache = cached_request or request
                        if getattr(request_for_cache, "greennet_passed", False):
                            request_attrs = vars(request_for_cache).copy()
                            request_attrs["greennet_passed"] = False
                            request_for_cache = SimpleNamespace(**request_attrs)
                        cached_handle = await self._greennet_provider.reinspect_cached(
                            request_for_cache, cached_inputs
                        )
                        try:
                            with vit_media.stage("greennet"):
                                verdict = await cached_handle.wait_result()
                                vit_media.record_verdict(verdict)
                        finally:
                            cached_handle.cancel()
                        if not verdict.passed:
                            return verdict
                        self._approve_cached_entries([(cache_key, cached)], verdict)
                    for worker_future in worker_futures:
                        verdict = await asyncio.wrap_future(worker_future)
                        if not isinstance(verdict, GreenNetVerdict):
                            raise RuntimeError("Worker returned no inspection verdict")
                        if not verdict.passed:
                            return verdict
                    if not source_inputs:
                        return GreenNetVerdict(passed=True)
                    with vit_media.stage("greennet"):
                        source_request = request
                        indices = getattr(request, "upload_indices", ())
                        if indices and len(source_inputs) != len(mm_inputs):
                            index_by_id = {
                                id(media): index
                                for media, index in zip(mm_inputs, indices)
                            }
                            source_request = SimpleNamespace(**vars(request))
                            source_request.upload_indices = tuple(
                                index_by_id[id(media)] for media in source_inputs
                            )
                        handle = await self._greennet_provider.submit_sources(
                            source_request, source_inputs, sources
                        )
                        # The provider owns the source bytes until its task finishes.
                        del sources
                        verdict = await handle.wait_result()
                        vit_media.record_verdict(verdict)
                        return verdict

                verdict = await asyncio.wait_for(
                    run(), timeout=max(0.0, deadline - time.monotonic())
                )
                fields = inspection_fields.get()
                if verdict.passed and fields is not None:
                    # The shared verdict cache can do I/O. Publish before resolving
                    # the ticket, outside the event loop and embedding entry lock.
                    def publish_approvals():
                        for media in mm_inputs:
                            if _input_has_url(media):
                                self.remember_routing_approval(media, fields)

                    await asyncio.to_thread(publish_approvals)
                return verdict
            except asyncio.TimeoutError as error:
                raise InspectionTimeoutError("GreenNet deadline exceeded") from error
            finally:
                if handle is not None:
                    handle.cancel()
                # Future results hold strong references even after consumption.
                with handoff._lock:
                    handoff.sources = None

        future = asyncio.run_coroutine_threadsafe(inspect(), loop)
        handoff.verdict = future
        if entry is not None:

            def stamp(completed):
                try:
                    verdict = completed.result()
                    if verdict is None:
                        raise RuntimeError("GreenNet returned no verdict")
                except FtRuntimeException as error:
                    entry.set_greennet_error(error)
                    return
                except BaseException as error:
                    verdict = GreenNetVerdict(False, code=11, message=str(error))
                entry.set_greennet_verdict(verdict)

            future.add_done_callback(stamp)
        return mm_inputs, future, handoff

    def _cancel_greennet(self, handle: Optional[Any]) -> None:
        if handle is None or self._greennet_loop is None:
            return
        try:
            self._greennet_loop.call_soon_threadsafe(handle.cancel)
        except Exception as e:  # noqa: BLE001
            logging.warning(f"greennet handle cancel failed: {e}")

    def _shutdown_greennet_loop(self) -> None:
        with self._greennet_loop_lock:
            self._greennet_loop_closed = True
            loop = self._greennet_loop
            thread = self._greennet_loop_thread
            if loop is None:
                return
            if not loop.is_closed():
                loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        if thread.is_alive():
            logging.warning("GreenNet loop is still draining cancelled tasks")
            return
        self._greennet_loop = None
        self._greennet_loop_thread = None

    def close(self):
        self._shutdown_greennet_loop()
        self._source_download_executor.shutdown()
