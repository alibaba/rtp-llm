package org.flexlb.cache.match.sglang;

import org.msgpack.core.MessagePack;
import org.msgpack.core.MessageUnpacker;
import org.msgpack.value.ValueType;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

record SglangKvEventBatch(List<BlockChange> changes) {
    private static final int MAX_BATCH_EVENTS = 65_536;

    enum Action { STORE, REMOVE, CLEAR }

    record BlockChange(Action action, long[] hashes, int blockSize) {
    }

    static SglangKvEventBatch decode(byte[] payload) throws IOException {
        try (MessageUnpacker input = MessagePack.newDefaultUnpacker(payload)) {
            int fields = input.unpackArrayHeader();
            if (fields < 2 || fields > 3) {
                throw new IOException("Invalid SGLang KV event batch");
            }
            input.unpackDouble();
            int eventCount = input.unpackArrayHeader();
            if (eventCount > MAX_BATCH_EVENTS) {
                throw new IOException("Too many events in SGLang batch");
            }
            List<BlockChange> changes = new ArrayList<>(eventCount);
            for (int index = 0; index < eventCount; index++) {
                BlockChange change = readChange(input);
                if (change != null) {
                    changes.add(change);
                }
            }
            if (fields == 3 && !input.tryUnpackNil() && input.unpackInt() != 0) {
                throw new IOException("SGLang KV events require one attention DP rank");
            }
            if (input.hasNext()) {
                throw new IOException("Unexpected fields after SGLang KV event batch");
            }
            return new SglangKvEventBatch(changes);
        }
    }

    private static BlockChange readChange(MessageUnpacker input) throws IOException {
        EventFields fields = new EventFields();
        if (input.getNextFormat().getValueType() == ValueType.MAP) {
            int fieldCount = input.unpackMapHeader();
            for (int index = 0; index < fieldCount; index++) {
                switch (input.unpackString()) {
                    case "type" -> fields.type = input.unpackString();
                    case "block_hashes" -> fields.hashes = readHashes(input);
                    case "block_size" -> fields.blockSize = input.unpackInt();
                    case "medium" -> fields.medium = readOptionalString(input);
                    case "lora_id", "lora_name", "cache_salt" -> {
                        if (!input.tryUnpackNil()) {
                            fields.namespaced = true;
                            input.skipValue();
                        }
                    }
                    default -> input.skipValue();
                }
            }
        } else {
            readPositionalFields(input, fields);
        }
        return fields.toBlockChange();
    }

    private static void readPositionalFields(MessageUnpacker input, EventFields fields) throws IOException {
        int fieldCount = input.unpackArrayHeader();
        fields.type = input.unpackString();
        switch (fields.type) {
            case "BlockStored" -> {
                if (fieldCount < 6 || fieldCount > 7) {
                    throw new IOException("Invalid positional BlockStored event");
                }
                fields.hashes = readHashes(input);
                input.skipValue(2); // Parent hash and token IDs
                fields.blockSize = input.unpackInt();
                if (!input.tryUnpackNil()) {
                    fields.namespaced = true;
                    input.skipValue();
                }
                if (fieldCount == 7) {
                    fields.medium = readOptionalString(input);
                }
            }
            case "BlockRemoved" -> {
                if (fieldCount < 2 || fieldCount > 3) {
                    throw new IOException("Invalid positional BlockRemoved event");
                }
                fields.hashes = readHashes(input);
                if (fieldCount == 3) {
                    fields.medium = readOptionalString(input);
                }
            }
            case "AllBlocksCleared" -> {
                if (fieldCount != 1) {
                    throw new IOException("Invalid positional AllBlocksCleared event");
                }
            }
            default -> throw new IOException("Unsupported SGLang KV event type");
        }
    }

    private static String readOptionalString(MessageUnpacker input) throws IOException {
        return input.tryUnpackNil() ? null : input.unpackString();
    }

    private static long[] readHashes(MessageUnpacker input) throws IOException {
        int count = input.unpackArrayHeader();
        if (count > MAX_BATCH_EVENTS) {
            throw new IOException("Too many block hashes in SGLang event");
        }
        long[] hashes = new long[count];
        for (int index = 0; index < count; index++) {
            hashes[index] = input.unpackLong();
        }
        return hashes;
    }

    private static final class EventFields {
        private String type;
        private long[] hashes;
        private int blockSize;
        private String medium;
        private boolean namespaced;

        private BlockChange toBlockChange() throws IOException {
            if (type == null) {
                throw new IOException("SGLang KV event type is missing");
            }
            return switch (type) {
                case "AllBlocksCleared" -> new BlockChange(Action.CLEAR, new long[0], 0);
                case "BlockStored", "BlockRemoved" -> {
                    boolean stored = "BlockStored".equals(type);
                    if (hashes == null || (stored && blockSize <= 0)) {
                        throw new IOException("SGLang KV event block metadata is missing");
                    }
                    if (namespaced || (medium != null && !"GPU".equals(medium))) {
                        yield null;
                    }
                    yield new BlockChange(stored ? Action.STORE : Action.REMOVE, hashes, blockSize);
                }
                default -> throw new IOException("Unsupported SGLang KV event type");
            };
        }
    }
}
