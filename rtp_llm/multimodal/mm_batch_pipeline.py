"""Ownership of one collected batch during optional asynchronous input staging.

The scheduler owns admission, cancellation and batching. The model owns tensor
transfer/lifetimes. This envelope only maps prepared inputs back to surviving
work items; it never mutates the preprocessing cache or completes a request.
"""

from rtp_llm.telemetry import vit_media


class PrefetchedMMBatch:
    def __init__(self, chunks):
        self.chunks = chunks
        self.prepared = None
        self.data_by_item = {}
        self.failure = None

    def prepare(self, model):
        items = [item for chunk in self.chunks for item in chunk.work_items]
        prepare = getattr(model, "prepare_embedding_batch", None)
        if prepare is None:
            return
        try:
            self.prepared = prepare(
                [item.preprocess_result for item in items],
                [item.mm_type for item in items],
            )
            if self.prepared is None:
                return
            if len(self.prepared.data_list) != len(items):
                raise ValueError("prepared batch input count differs from work items")
            self.data_by_item = dict(zip(map(id, items), self.prepared.data_list))
        except BaseException as error:
            vit_media.failure("embedding.prefetch", error, vit_media.item_media(items))
            raise

    def inputs_for(self, items):
        if self.prepared is None:
            return None
        try:
            self.prepared.wait()
            return [self.data_by_item[id(item)] for item in items]
        except BaseException as error:
            vit_media.failure("embedding.prefetch", error, vit_media.item_media(items))
            raise

    def close_prepared(self):
        try:
            if self.prepared is not None:
                self.prepared.close()
        finally:
            self.prepared = None

    def clear_items(self):
        self.data_by_item.clear()
        self.chunks = []

    def close(self):
        try:
            self.close_prepared()
        finally:
            self.clear_items()
