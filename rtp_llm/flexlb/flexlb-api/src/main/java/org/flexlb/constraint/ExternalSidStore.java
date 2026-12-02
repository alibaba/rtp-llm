package org.flexlb.constraint;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.PriorityQueue;
import java.util.function.BooleanSupplier;

/** Bounded-memory sorted runs, exact external deduplication, and durable bucket checkpoints. */
final class ExternalSidStore implements BucketSidReader.Sink, AutoCloseable {
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final int FAN_IN = 32;
    private final Path directory;
    private final String identity;
    private final PackedSidCodec codec;
    private final FileChannel lockChannel;
    private final FileLock lock;
    private final long[] buffer;
    private final int checkpointBuckets;
    private final List<String> runs = new ArrayList<>();
    private final java.util.Map<String, String> checksums = new java.util.HashMap<>();
    private int used;
    private Checkpoint checkpoint;
    private long uniqueCount = -1;

    record Checkpoint(String identity, BucketSidReader.Progress progress, List<String> runs,
                      java.util.Map<String, String> sha256) { }
    record Source(Path file, long count, int levels, int bits, String mappingFingerprint, String contentSha256) { }

    ExternalSidStore(Path directory, String identity, PackedSidCodec codec, int bufferEntries,
                     int checkpointBuckets, int totalBuckets) throws IOException {
        if (bufferEntries < 1 || bufferEntries > 16_000_000 || checkpointBuckets < 1) {
            throw new IllegalArgumentException("invalid packed scan buffer/checkpoint size");
        }
        this.directory = directory;
        this.identity = identity;
        this.codec = codec;
        this.checkpointBuckets = checkpointBuckets;
        Files.createDirectories(directory);
        lockChannel = FileChannel.open(directory.resolve("scan.lock"), StandardOpenOption.CREATE, StandardOpenOption.WRITE);
        try { lock = lockChannel.tryLock(); }
        catch (IOException | RuntimeException error) { lockChannel.close(); throw error; }
        if (lock == null) {
            lockChannel.close();
            throw new IOException("another scan owns the packed checkpoint");
        }
        try {
            buffer = new long[bufferEntries];
            Path manifest = directory.resolve("checkpoint.json");
            if (Files.exists(manifest)) {
                checkpoint = JSON.readValue(manifest.toFile(), Checkpoint.class);
                if (!identity.equals(checkpoint.identity()) || checkpoint.sha256() == null
                        || checkpoint.progress().totalBuckets() != totalBuckets
                        || checkpoint.progress().buckets() < 0 || checkpoint.progress().buckets() > totalBuckets) {
                    throw new IOException("packed checkpoint identity/keyspace mismatch");
                }
                for (String run : checkpoint.runs()) {
                    if (!run.matches("[0-9]{8}\\.run") || !Files.isRegularFile(directory.resolve(run))
                            || Files.size(directory.resolve(run)) % Long.BYTES != 0) {
                        throw new IOException("invalid or missing packed checkpoint run");
                    }
                    if (!hash(directory.resolve(run)).equals(checkpoint.sha256().get(run))) {
                        throw new IOException("packed checkpoint run checksum mismatch");
                    }
                    runs.add(run);
                    checksums.put(run, checkpoint.sha256().get(run));
                }
            } else {
                checkpoint = new Checkpoint(identity, new BucketSidReader.Progress(0, totalBuckets, 0, -1,
                        0, 0, 0, 0, "", 0), List.of(), java.util.Map.of());
            }
            // Only uncommitted files in this exclusively locked, identity-specific scan directory.
            try (var paths = Files.list(directory)) {
                for (Path path : paths.toList()) {
                    String name = path.getFileName().toString();
                    if ((name.matches("[0-9]{8}\\.run") && !runs.contains(name))
                            || name.startsWith("merge-") || name.equals("checkpoint.tmp")) {
                        Files.delete(path);
                    }
                }
            }
        } catch (Throwable error) {
            lock.release();
            lockChannel.close();
            throw error;
        }
    }

    @Override public BucketSidReader.Progress resume() { return checkpoint.progress(); }
    @Override public long uniqueCount() { return uniqueCount; }

    @Override public void add(String sid) throws IOException {
        addPacked(codec.encode(sid));
    }

    void addPacked(long value) throws IOException {
        if (value < 0 || (codec.levels * codec.bits < 63 && (value >>> (codec.levels * codec.bits)) != 0)) {
            throw new IllegalArgumentException("packed SID exceeds encoding width");
        }
        if (used == buffer.length) { flush(); }
        buffer[used++] = value;
    }

    @Override public void checkpoint(BucketSidReader.Progress progress) throws IOException {
        if (progress.buckets() - checkpoint.progress().buckets() < checkpointBuckets
                && progress.buckets() != progress.totalBuckets()) { return; }
        flush();
        var next = new Checkpoint(identity, progress, List.copyOf(runs), java.util.Map.copyOf(checksums));
        Path temporary = directory.resolve("checkpoint.tmp");
        JSON.writeValue(temporary.toFile(), next);
        force(temporary);
        Files.move(temporary, directory.resolve("checkpoint.json"), StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING);
        forceDirectory();
        checkpoint = next;
    }

    private void flush() throws IOException {
        if (used == 0) { return; }
        Arrays.sort(buffer, 0, used);
        String name = String.format(java.util.Locale.ROOT, "%08d.run", runs.size());
        Path path = directory.resolve(name);
        try (var output = output(path)) {
            long previous = -1;
            for (int i = 0; i < used; i++) {
                if (buffer[i] != previous) { output.writeLong(buffer[i]); previous = buffer[i]; }
            }
        }
        force(path);
        checksums.put(name, hash(path));
        runs.add(name);
        used = 0;
    }

    Source finish(String mappingFingerprint, BooleanSupplier mayContinue) throws IOException {
        if (checkpoint.progress().buckets() != checkpoint.progress().totalBuckets()) {
            throw new IOException("cannot merge an incomplete bucket scan");
        }
        List<Path> inputs = runs.stream().map(directory::resolve).toList();
        if (inputs.isEmpty()) { throw new IOException("empty source; retaining existing tree"); }
        for (Path input : inputs) {
            check(mayContinue);
            if (!hash(input).equals(checksums.get(input.getFileName().toString()))) {
                throw new IOException("packed run checksum mismatch; refusing partial/corrupt source");
            }
        }
        int pass = 0;
        while (inputs.size() > 1) {
            List<Path> outputs = new ArrayList<>();
            for (int first = 0; first < inputs.size(); first += FAN_IN) {
                Path path = directory.resolve("merge-" + pass + "-" + first);
                merge(inputs.subList(first, Math.min(first + FAN_IN, inputs.size())), path, mayContinue);
                outputs.add(path);
            }
            for (Path input : inputs) {
                if (input.getFileName().toString().startsWith("merge-")) { Files.delete(input); }
            }
            inputs = outputs;
            pass++;
        }
        Path sorted = inputs.get(0);
        uniqueCount = Files.size(sorted) / Long.BYTES;
        if (uniqueCount == 0) { throw new IOException("empty source; retaining existing tree"); }
        MessageDigest digest = contentDigest(mappingFingerprint, codec.levels, codec.bits);
        try (var input = Files.newInputStream(sorted)) {
            byte[] block = new byte[64 * 1024];
            int n;
            while ((n = input.read(block)) != -1) { check(mayContinue); digest.update(block, 0, n); }
        }
        return new Source(sorted, uniqueCount, codec.levels, codec.bits, mappingFingerprint,
                HexFormat.of().formatHex(digest.digest()));
    }

    /** Detach the immutable source before resetting the scan for the next source refresh. */
    Source detach(Source source) throws IOException {
        Source staged = stageInput(source);
        try {
            reset();
            return staged;
        } catch (IOException error) {
            Files.deleteIfExists(staged.file());
            throw error;
        }
    }

    // Keep committed runs intact until the independent input is durable. A crash
    // before reset must leave a checkpoint that can still be reopened.
    Source stageInput(Source source) throws IOException {
        Path target = Files.createTempFile(directory.getParent(), "sid-input-", ".bin");
        try {
            if (runs.contains(source.file().getFileName().toString())) {
                Files.copy(source.file(), target, StandardCopyOption.REPLACE_EXISTING);
                force(target);
            } else {
                Files.move(source.file(), target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            }
            try (var parent = FileChannel.open(directory.getParent(), StandardOpenOption.READ)) { parent.force(true); }
            return new Source(target, source.count(), source.levels(), source.bits(), source.mappingFingerprint(), source.contentSha256());
        } catch (IOException error) {
            Files.deleteIfExists(target);
            throw error;
        }
    }

    static MessageDigest contentDigest(String mappingFingerprint, int levels, int bits) {
        MessageDigest digest = ConstraintTreeSidMapping.newDigest();
        digest.update(("rtp-packed-sid-v1\n" + mappingFingerprint + "\n" + levels + "\n" + bits + "\n")
                .getBytes(java.nio.charset.StandardCharsets.UTF_8));
        return digest;
    }

    void reset() throws IOException {
        // Remove the commit record first; a restart cannot consume a partially deleted run set.
        Files.deleteIfExists(directory.resolve("checkpoint.json"));
        forceDirectory();
        for (String run : runs) { Files.deleteIfExists(directory.resolve(run)); }
        try (var files = Files.list(directory)) {
            for (Path path : files.filter(p -> p.getFileName().toString().startsWith("merge-")).toList()) {
                Files.delete(path);
            }
        }
    }

    private static void merge(List<Path> paths, Path target, BooleanSupplier mayContinue) throws IOException {
        List<Cursor> opened = new ArrayList<>();
        PriorityQueue<Cursor> queue = new PriorityQueue<>((a, b) -> Long.compare(a.value, b.value));
        try (var output = output(target)) {
            for (Path path : paths) {
                Cursor cursor = new Cursor(path); opened.add(cursor);
                if (cursor.advance()) { queue.add(cursor); }
            }
            long previous = -1, count = 0;
            while (!queue.isEmpty()) {
                if ((count++ & 65535) == 0) { check(mayContinue); }
                Cursor cursor = queue.remove();
                if (cursor.value != previous) { output.writeLong(cursor.value); previous = cursor.value; }
                if (cursor.advance()) { queue.add(cursor); }
            }
        } finally {
            for (Cursor cursor : opened) { cursor.input.close(); }
        }
        force(target);
    }

    private static final class Cursor {
        final DataInputStream input;
        long value;
        Cursor(Path file) throws IOException { input = input(file); }
        boolean advance() throws IOException {
            try { value = input.readLong(); return true; } catch (EOFException end) { return false; }
        }
    }

    static DataInputStream input(Path path) throws IOException {
        return new DataInputStream(new BufferedInputStream(Files.newInputStream(path), 64 * 1024));
    }
    private static DataOutputStream output(Path path) throws IOException {
        return new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(path,
                StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE), 64 * 1024));
    }
    private static void force(Path path) throws IOException {
        try (var channel = FileChannel.open(path, StandardOpenOption.WRITE)) { channel.force(true); }
    }
    private static String hash(Path path) throws IOException {
        var digest = ConstraintTreeSidMapping.newDigest();
        try (var input = Files.newInputStream(path)) {
            byte[] block = new byte[64 * 1024];
            int n;
            while ((n = input.read(block)) != -1) { digest.update(block, 0, n); }
        }
        return HexFormat.of().formatHex(digest.digest());
    }
    private void forceDirectory() throws IOException {
        try (var channel = FileChannel.open(directory, StandardOpenOption.READ)) { channel.force(true); }
    }
    static void check(BooleanSupplier mayContinue) throws IOException {
        if (Thread.currentThread().isInterrupted() || !mayContinue.getAsBoolean()) {
            throw new IOException("packed scan/build cancelled or leadership lost");
        }
    }
    @Override public void close() throws IOException { try { lock.release(); } finally { lockChannel.close(); } }
}
