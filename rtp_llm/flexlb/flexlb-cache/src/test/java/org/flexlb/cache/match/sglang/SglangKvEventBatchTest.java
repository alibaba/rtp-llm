package org.flexlb.cache.match.sglang;

import org.junit.jupiter.api.Test;
import org.msgpack.core.MessageBufferPacker;
import org.msgpack.core.MessagePack;

import java.io.IOException;
import java.util.List;

import static org.flexlb.cache.match.sglang.SglangKvEventBatch.Action.REMOVE;
import static org.flexlb.cache.match.sglang.SglangKvEventBatch.Action.STORE;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SglangKvEventBatchTest {

    @Test
    void decodesTaggedMapsAndLegacyArraysAndIgnoresNonGpuOrSaltedStores() throws IOException {
        try (MessageBufferPacker wire = MessagePack.newDefaultBufferPacker()) {
            wire.packArrayHeader(3).packDouble(1.5).packArrayHeader(4);
            wire.packMapHeader(5)
                    .packString("type")
                    .packString("BlockStored")
                    .packString("block_hashes")
                    .packArrayHeader(1)
                    .packLong(Long.MIN_VALUE)
                    .packString("block_size")
                    .packInt(64)
                    .packString("token_ids")
                    .packArrayHeader(2)
                    .packInt(1)
                    .packInt(2)
                    .packString("session_id")
                    .packString("attribution");
            wire.packArrayHeader(3).packString("BlockRemoved").packArrayHeader(1).packLong(2).packString("GPU");
            wire.packMapHeader(3)
                    .packString("type")
                    .packString("BlockRemoved")
                    .packString("block_hashes")
                    .packArrayHeader(1)
                    .packLong(3)
                    .packString("medium")
                    .packString("CPU_PINNED");
            wire.packMapHeader(4)
                    .packString("type")
                    .packString("BlockStored")
                    .packString("block_hashes")
                    .packArrayHeader(1)
                    .packLong(4)
                    .packString("block_size")
                    .packInt(64)
                    .packString("cache_salt")
                    .packString("salt");
            wire.packInt(0);

            List<SglangKvEventBatch.BlockChange> changes = SglangKvEventBatch.decode(wire.toByteArray()).changes();
            assertEquals(2, changes.size());
            assertEquals(STORE, changes.getFirst().action());
            assertEquals(64, changes.getFirst().blockSize());
            assertArrayEquals(new long[]{Long.MIN_VALUE}, changes.getFirst().hashes());
            assertEquals(REMOVE, changes.getLast().action());
            assertArrayEquals(new long[]{2L}, changes.getLast().hashes());
        }
    }

    @Test
    void rejectsOtherDataParallelRanks() throws IOException {
        try (MessageBufferPacker wire = MessagePack.newDefaultBufferPacker()) {
            wire.packArrayHeader(3).packDouble(1.5).packArrayHeader(0).packInt(1);
            assertThrows(IOException.class, () -> SglangKvEventBatch.decode(wire.toByteArray()));
        }
    }
}
