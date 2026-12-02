package org.flexlb.constraint;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Clock;
import java.util.function.BooleanSupplier;

/** Fixed-depth sorted input -> existing CSR v2 wire format, without Java per-SID/per-state objects. */
final class DiskConstraintTreeBuilder {
    ConstraintTreeModels.SerializedArtifact build(long version, String model, ConstraintTreeSidMapping mapping,
                                                  ExternalSidStore.Source source, Path target,
                                                  BooleanSupplier mayContinue) throws IOException {
        if (!mapping.fingerprint().equals(source.mappingFingerprint())) {
            throw new IllegalArgumentException("Worker SID mapping changed since scan; rescan required");
        }
        PackedSidCodec codec = new PackedSidCodec(mapping);
        if (codec.levels != source.levels() || codec.bits != source.bits()
                || Files.size(source.file()) != Math.multiplyExact(source.count(), Long.BYTES) || source.count() < 1) {
            throw new IllegalArgumentException("invalid packed SID source");
        }
        long[] counts = new long[codec.levels + 1];
        counts[0] = 1;
        var digest = ExternalSidStore.contentDigest(source.mappingFingerprint(), source.levels(), source.bits());
        try (var input = new java.io.DataInputStream(new java.io.BufferedInputStream(
                new java.security.DigestInputStream(Files.newInputStream(source.file()), digest), 64 * 1024))) {
            long previous = -1;
            for (long i = 0; i < source.count(); i++) {
                if ((i & 65535) == 0) { ExternalSidStore.check(mayContinue); }
                long value = input.readLong();
                if (value < 0 || value <= previous) { throw new IOException("packed SIDs are not sorted and unique"); }
                for (int depth = 1; depth <= codec.levels; depth++) {
                    if (previous < 0 || codec.prefix(value, depth) != codec.prefix(previous, depth)) { counts[depth]++; }
                }
                previous = value;
            }
        }
        if (!java.util.HexFormat.of().formatHex(digest.digest()).equals(source.contentSha256())) {
            throw new IOException("packed input content checksum mismatch; rescan required");
        }
        long states = 0;
        long[] offsets = new long[counts.length];
        for (int depth = 0; depth < counts.length; depth++) { offsets[depth] = states; states += counts[depth]; }
        long edges = states - 1 + source.count();
        if (states > Integer.MAX_VALUE || edges > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("constraint tree exceeds int32 CSR state/edge capacity");
        }
        long size = Math.addExact(176L, Math.multiplyExact(4L, states + 1 + 2 * edges));
        boolean complete = false;
        try (FileChannel output = FileChannel.open(target, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            ByteBuffer header = ByteBuffer.allocate(176).order(ByteOrder.LITTLE_ENDIAN);
            header.put(ConstraintTreeCsrCodec.MAGIC).putInt(2).putInt(176).putLong(version)
                    .putInt(mapping.startTokenId()).putInt(mapping.endTokenId()).putInt((int) states).putInt((int) edges)
                    .putLong(source.count()).put(source.mappingFingerprint().getBytes(java.nio.charset.StandardCharsets.US_ASCII))
                    .put(source.contentSha256().getBytes(java.nio.charset.StandardCharsets.US_ASCII));
            header.flip();
            while (header.hasRemaining()) { output.write(header); }
            IntWriter rows = new IntWriter(output, 176);
            IntWriter tokens = new IntWriter(output, 176 + 4 * (states + 1));
            IntWriter next = new IntWriter(output, 176 + 4 * (states + 1 + edges));
            long writtenEdges = 0;
            // Breadth-first state ids make all three arrays sequentially writable.
            for (int depth = 0; depth < codec.levels; depth++) {
                try (var input = ExternalSidStore.input(source.file())) {
                    long previous = -1, child = offsets[depth + 1];
                    for (long i = 0; i < source.count(); i++) {
                        if ((i & 65535) == 0) { ExternalSidStore.check(mayContinue); }
                        long value = input.readLong();
                        if (previous < 0 || codec.prefix(value, depth) != codec.prefix(previous, depth)) {
                            rows.put((int) writtenEdges);
                        }
                        if (previous < 0 || codec.prefix(value, depth + 1) != codec.prefix(previous, depth + 1)) {
                            tokens.put(codec.token(value, depth));
                            next.put((int) child++);
                            writtenEdges++;
                        }
                        previous = value;
                    }
                }
            }
            for (long i = 0; i < source.count(); i++) {
                if ((i & 65535) == 0) { ExternalSidStore.check(mayContinue); }
                rows.put((int) writtenEdges++);
                tokens.put(mapping.endTokenId());
                next.put(ConstraintTreeBuilder.TERMINAL_STATE);
            }
            rows.put((int) writtenEdges);
            rows.flush(); tokens.flush(); next.flush();
            if (writtenEdges != edges || output.size() != size) { throw new IOException("disk CSR size/edge count mismatch"); }
            output.force(true);
            complete = true;
        } finally {
            if (!complete) { Files.deleteIfExists(target); }
        }
        return new ConstraintTreeModels.SerializedArtifact(new ConstraintTreeModels.ArtifactMetadata(
                version, model, mapping.startTokenId(), mapping.endTokenId(), source.count(), source.count(),
                states, edges, Clock.systemUTC().millis(), size), null, source.mappingFingerprint(), source.contentSha256(), target);
    }

    private static final class IntWriter {
        private final FileChannel channel;
        private final ByteBuffer buffer = ByteBuffer.allocate(64 * 1024).order(ByteOrder.LITTLE_ENDIAN);
        private long position;
        IntWriter(FileChannel channel, long position) { this.channel = channel; this.position = position; }
        void put(int value) throws IOException { if (buffer.remaining() < 4) { flush(); } buffer.putInt(value); }
        void flush() throws IOException {
            buffer.flip();
            while (buffer.hasRemaining()) { position += channel.write(buffer, position); }
            buffer.clear();
        }
    }
}
