package org.flexlb.constraint;

import org.junit.jupiter.api.Test;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Opt-in, actual four-hundred-million-record external merge and >2GiB disk CSR build. No boxed SID input. */
class PackedSidCapacityTest {
    @Test void fourHundredMillionSidsWithBoundedJavaHeap() throws Exception {
        assumeTrue("1".equals(System.getenv("CONSTRAINT_TREE_RUN_PACKED_SCALE_TEST")));
        long count = Long.parseLong(System.getenv().getOrDefault("CONSTRAINT_TREE_PACKED_SCALE_COUNT", "400000000"));
        assertTrue(count > 0 && count <= 1_000_000_000L);
        Path directory = Files.createTempDirectory("packed-sid-capacity-");
        var symbols = new HashMap<String, Integer>();
        for (int level = 0; level < 3; level++) {
            for (int value = 0; value < 1000; value++) { symbols.put("<doc_" + level + "_" + value + ">", 10000 + level * 1000 + value); }
        }
        var mapping = ConstraintTreeSidMappingTest.mapping(symbols,
                new SidCodebook("symbol_template", "<doc_{level}_{value}>", 3, 0)).validated();
        var codec = new PackedSidCodec(mapping);
        ExternalSidStore.Source source;
        long start = System.nanoTime();
        int buckets = (int) ((count + 999999) / 1000000);
        try (var store = new ExternalSidStore(directory.resolve("scan"), "capacity", codec, 2_000_000, 1, buckets)) {
            long items = 0;
            for (int bucket = 0; bucket < buckets; bucket++) {
                for (long i = bucket * 1_000_000L; i < Math.min(count, (bucket + 1L) * 1_000_000L); i++) {
                    long value = ((10000L + i / 1_000_000) << (codec.bits * 2))
                            | ((11000L + (i / 1000) % 1000) << codec.bits) | (12000L + i % 1000);
                    store.addPacked(value); items++;
                    if (i % 1_000_000 == 0) { store.addPacked(value); items++; }
                }
                store.checkpoint(new BucketSidReader.Progress(bucket + 1, buckets, items, -1, 1000001, 0, 0, 0, "", 0));
                if (bucket % 25 == 0) { System.out.println("PACKED_CAPACITY_SCAN bucket=" + bucket + " heap=" + (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory())); }
            }
            source = store.detach(store.finish(mapping.fingerprint(), () -> true));
        }
        assertEquals(count, source.count());
        assertEquals(count * 8, Files.size(source.file()));
        long merged = System.nanoTime();
        var artifact = new DiskConstraintTreeBuilder().build(1, "capacity", mapping, source,
                directory.resolve("tree.bin"), () -> true);
        long built = System.nanoTime();
        assertEquals(count, artifact.metadata().sidCount());
        if (count == 400_000_000L) { assertTrue(Files.size(artifact.file()) > Integer.MAX_VALUE); }
        String binary = System.getenv("CONSTRAINT_TREE_CPP_WORKER_BINARY");
        if (binary != null) { publishToNative(binary, artifact, mapping, directory); }
        System.out.println("PACKED_CAPACITY_RESULT count=" + count + " merge_ms=" + (merged-start)/1_000_000
                + " build_ms=" + (built-merged)/1_000_000 + " build_publish_ms=" + (System.nanoTime()-merged)/1_000_000
                + " csr_bytes=" + Files.size(artifact.file())
                + " max_heap=" + Runtime.getRuntime().maxMemory() + " directory=" + directory);
        // Keep an explicit artifact only when requested for native large-file loading verification.
        String exported = System.getenv("CONSTRAINT_TREE_CAPACITY_RESULT");
        if (exported != null) {
            Files.writeString(Path.of(exported), artifact.file() + "\n" + mapping.fingerprint() + "\n" + source.contentSha256() + "\n");
        } else {
            Files.delete(artifact.file());
        }
        Files.delete(source.file());
    }

    private static void publishToNative(String binary, ConstraintTreeModels.SerializedArtifact artifact,
                                        ConstraintTreeSidMapping mapping, Path directory) throws Exception {
        Path manifest = directory.resolve("mapping.json");
        Files.writeString(manifest, new com.fasterxml.jackson.databind.ObjectMapper().writeValueAsString(mapping));
        int port;
        try (var socket = new java.net.ServerSocket(0)) { port = socket.getLocalPort(); }
        var process = new ProcessBuilder(binary, Integer.toString(port), manifest.toString())
                .redirectErrorStream(true).redirectOutput(directory.resolve("native.log").toFile()).start();
        var addresses = org.mockito.Mockito.mock(org.flexlb.service.address.WorkerAddressService.class);
        var host = new org.flexlb.dao.master.WorkerHost("127.0.0.1", port - 5, port - 4, port, "local", "default");
        org.mockito.Mockito.when(addresses.getAllEngineWorkerList("capacity", org.flexlb.dao.route.RoleType.DECODE))
                .thenReturn(java.util.List.of());
        org.mockito.Mockito.when(addresses.getAllEngineWorkerList("capacity", org.flexlb.dao.route.RoleType.PDFUSION))
                .thenReturn(java.util.List.of(host));
        var transport = new org.flexlb.transport.GeneralHttpNettyService(new org.flexlb.transport.HttpNettyConfig().createNettyClientHandler());
        var publisher = new WhaleConstraintTreePublisher(addresses, transport, 1, java.time.Duration.ofSeconds(120));
        try {
            long deadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(15);
            while (true) {
                try { publisher.sourceMapping("capacity"); break; }
                catch (RuntimeException e) {
                    if (!process.isAlive() || System.nanoTime() > deadline) { throw e; }
                    Thread.sleep(100);
                }
            }
            long start = System.nanoTime();
            var result = publisher.publish(artifact);
            deadline = System.nanoTime() + java.util.concurrent.TimeUnit.MINUTES.toNanos(5);
            while (!result.fullyPublished() && System.nanoTime() < deadline) {
                assertTrue(process.isAlive(), "native loader exited");
                Thread.sleep(1000);
                result = publisher.publish(artifact);
            }
            assertTrue(result.fullyPublished(), result.toString());
            System.out.println("PACKED_CAPACITY_NATIVE_ACTIVATED bytes=" + Files.size(artifact.file())
                    + " publish_load_ms=" + (System.nanoTime() - start)/1_000_000);
        } finally {
            publisher.destroy();
            if (process.isAlive()) {
                process.getOutputStream().write('\n'); process.getOutputStream().flush();
                if (!process.waitFor(10, java.util.concurrent.TimeUnit.SECONDS)) {
                    process.destroyForcibly(); process.waitFor(10, java.util.concurrent.TimeUnit.SECONDS);
                }
            }
        }
    }
}
