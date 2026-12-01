package org.flexlb.mock.frontend;

import com.fasterxml.jackson.databind.*;
import java.io.*;
import java.net.*;
import java.net.http.*;
import java.nio.file.*;
import java.time.*;
import java.util.*;
import java.util.concurrent.*;
import org.flexlb.mock.protocol.ControlHttpServer;
import org.flexlb.mock.protocol.JsonFiles;
import org.flexlb.mock.frontend.FrontendProtocol.*;

/**
 * Exposes playback endpoints and assembles the local worker. Frontend-0 coordinates the Case's single playback.
 */
public final class FrontendNode implements AutoCloseable {
    private static final ObjectMapper JSON = new ObjectMapper();

    private final String id;

    private final int imageToken;
    private final int physicalBlockSize;
    private final int prefillCpSize;
    private final long cacheKeySeed;

    private final Path topology, directory;
    private final FrontendMetrics metrics = new FrontendMetrics();
    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
    private final ControlHttpServer api;

    private volatile ReplayWorker worker;

    private ReplayCoordinator coordinator;

    private volatile boolean closed;

    public FrontendNode(String id, Path topology, Path directory) throws IOException {
        this(id, topology, directory, org.flexlb.mock.protocol.MultimodalProtocol.IMAGE_TOKEN, 0, 0L, 1);
    }

    FrontendNode(String id, Path topology, Path directory, int imageToken, int physicalBlockSize, long seed, int prefillCpSize) throws IOException {
        this.imageToken = imageToken; this.physicalBlockSize = physicalBlockSize; this.cacheKeySeed = seed;
        this.prefillCpSize = prefillCpSize;
        this.id = id; this.topology = topology; this.directory = directory;
        api = new ControlHttpServer(new InetSocketAddress("127.0.0.1", 0)).route("frontend/start", Start.class, Ack.class, this::startReplay)
            .route("frontend/stop", Empty.class, Summary.class, this::stopReplay)
            .route("frontend/set_rate", SetRate.class, Ack.class, this::setReplayRate)
            .route("worker/prepare", FrontendReplayPlan.class, Ack.class, this::prepareWorker)
            .route("worker/begin", Begin.class, Ack.class, this::begin)
            .route("worker/set_rate", WorkerRate.class, Double.class, args -> requireWorker().setRate(args))
            .route("worker/halt", Empty.class, Ack.class, this::halt)
            .route("worker/state", Empty.class, State.class, args -> state())
            .metrics(metrics::scrape).start();
    }

    public synchronized Ack prepareWorker(FrontendReplayPlan args) throws Exception {
        if (closed || worker != null)
            throw new IllegalStateException("Frontend can prepare playback only once per Case");
        var playback = directory.resolve("playback");
        Files.createDirectories(playback.getParent()); Files.createDirectory(playback);
        save(playback.resolve("plan.json"), args);
        worker = new ReplayWorker(args, metrics, topology, playback.resolve("requests.jsonl"), id, imageToken, physicalBlockSize, cacheKeySeed, prefillCpSize);
        return new Ack(true);
    }

    public Ack begin(Begin args) { requireWorker().begin(args.start_epoch_ms()); return new Ack(true); }

    public Ack halt(Empty args) { requireWorker().halt(); return new Ack(true); }

    public State state() {
        return requireWorker().state();
    }

    public Ack startReplay(Start args) throws Exception {
        ReplayCoordinator created;
        synchronized (this) {
            if (!id.equals("frontend-0") || closed) throw new IllegalStateException("Start must target live frontend-0");
            if (coordinator != null)
                throw new IllegalStateException("Frontend can start playback only once per Case");
            var nodes = JSON.readTree(topology.toFile());
            var peers = new ArrayList<String>();
            for (var node : nodes) if (node.path("role").asText().equals("frontend")) peers.add(node.path("control").asText());
            if (peers.isEmpty() || new HashSet<>(peers).size() != peers.size() || !peers.contains(url())
                    || args.total_concurrency() < peers.size())
                throw new IllegalArgumentException("Need unique Frontend endpoints and at least one request/concurrency slot per Frontend");
            created = new ReplayCoordinator(List.copyOf(peers), args);
            coordinator = created;
        }
        created.start();
        return new Ack(true);
    }

    public String url() { return api.url(); }

    public Summary stopReplay(Empty args) throws Exception {
        ReplayCoordinator current;
        synchronized (this) {
            if (!id.equals("frontend-0")) throw new IllegalStateException("Stop must target frontend-0");
            current = coordinator;
        }
        return current == null ? new Summary(Map.of(), List.of()) : current.stopAndCollect();
    }

    @Override public void close() {
        ReplayWorker owned;
        synchronized (this) { if (closed) return; closed = true; owned = worker; if (coordinator != null) coordinator.requestStop(); }
        if (owned != null) owned.close();
        api.close(); http.shutdownNow();
    }

    void publishReady(Path path) throws IOException { api.publishReady(path); }

    private Ack setReplayRate(SetRate args) throws Exception {
        ReplayCoordinator current;
        synchronized (this) {
            if (!id.equals("frontend-0") || closed || coordinator == null)
                throw new IllegalStateException("Rate change requires a live replay on frontend-0");
            current = coordinator;
        }
        return current.setRate(args);
    }

    private static void save(Path path, Object value) throws IOException {
        Files.createDirectories(path.getParent());
        JsonFiles.writeAtomically(path, value, JSON.writerWithDefaultPrettyPrinter(), true);
    }

    private ReplayWorker requireWorker() {
        var current = worker;
        if (current == null) throw new IllegalStateException("Frontend playback is not prepared");
        return current;
    }

    /**
     * Coordinates playback across Frontend processes and collects their final states.
     */
    private final class ReplayCoordinator {
        private final List<String> peers;
        private final Start config;
        private final CompletableFuture<Summary> finished = new CompletableFuture<>();
        private final List<String> errors = new ArrayList<>();

        private volatile boolean stop;
        private volatile long startEpochMillis;
        private long lastSwitchEpochMillis;

        ReplayCoordinator(List<String> peers, Start config) {
            this.peers = peers; this.config = config;
        }

        void start() throws Exception {
            var args = config;
            try {
                var planPath = directory.resolve("coordinator/plan.json");
                var plan = new LinkedHashMap<String, Object>();
                plan.put("frontends", peers);
                plan.put("config", args);
                save(planPath, plan);
                long total;
                String identity;
                try (var input = new IndexedTrafficReader(Path.of(args.requests_file()))) {
                    if (input.missingOutput > 0 && args.fallback_max_output_tokens() == null)
                        throw new IOException("Dataset requires fallback_max_output_tokens for " + input.missingOutput + " requests");
                    total = input.count;
                    identity = input.identity;
                    if (total < peers.size()) throw new IOException("Need at least one request per Frontend");
                    new ReplayClock(0, args.qps(), args.replay_speed(), args.initial_rate())
                        .checkPlaybackEnd(total - 1, input.lastArrival);
                }
                plan.put("count", total);
                plan.put("sha256", identity);
                save(planPath, plan);
                int frontends = peers.size();
                for (int i = 0; i < frontends; i++) {
                    if (stop || closed) throw new IOException("Frontend start stopped during preparation");
                    int slots = args.total_concurrency() / frontends + (i < args.total_concurrency() % frontends ? 1 : 0);
                    call(peers.get(i), "worker/prepare", new FrontendReplayPlan(args.masters(), args.requests_file(),
                        i, frontends, identity, args.qps(), args.replay_speed(), slots,
                        args.queue_capacity(), args.request_timeout_ms(), args.drain_timeout_ms(), args.reuse_cache(),
                        args.fallback_max_output_tokens(), args.initial_rate()), 10_000);
                }
                long startAt = System.currentTimeMillis() + Math.max(1000, peers.size() * 100L);
                plan.put("start_epoch_ms", startAt);
                save(planPath, plan);
                for (String peer : peers) {
                    if (stop || closed) throw new IOException("Frontend start stopped before begin");
                    call(peer, "worker/begin", new Begin(startAt));
                }
                startEpochMillis = startAt;
                Thread.ofVirtual().name("frontend-coordinator").start(this::supervise);
            } catch (Exception failure) {
                error("Start failed: " + failure);
                requestStop();
                Thread.ofVirtual().name("frontend-coordinator").start(this::supervise);
                throw failure;
            }
        }

        void requestStop() { stop = true; }

        Ack setRate(SetRate args) throws Exception {
            long switchAt = scheduleRate(args);
            try {
                // A successful reply means the common switch time has arrived.
                finished.get(Math.max(0, switchAt - System.currentTimeMillis()), TimeUnit.MILLISECONDS);
                if (System.currentTimeMillis() < switchAt)
                    throw new IllegalStateException("Playback finished before the rate change");
            } catch (TimeoutException elapsed) {
                // Playback is still running at the switch time.
            } catch (InterruptedException interrupted) {
                requestStop();
                throw interrupted;
            }
            if (stop) throw new IllegalStateException("Playback stopped during the rate change");
            return new Ack(true);
        }

        Summary stopAndCollect() throws Exception {
            requestStop();
            return finished.get(config.drain_timeout_ms() + 15000 + peers.size() * 6000L, TimeUnit.MILLISECONDS);
        }

        private synchronized long scheduleRate(SetRate args) throws Exception {
            long now = System.currentTimeMillis();
            if (stop || finished.isDone() || startEpochMillis == 0
                    || now < lastSwitchEpochMillis)
                throw new IllegalStateException("Rate change requires active playback with no pending switch");
            boolean fixedQps = config.qps() != null;
            if (fixedQps != (args.qps() != null))
                throw new IllegalArgumentException("Rate change must use the active playback mode");
            double positionsPerMs = fixedQps ? args.qps() / 1000 : args.speed();
            long switchAt = now + 3000;
            var update = new WorkerRate(switchAt - startEpochMillis, positionsPerMs);
            try (var pool = Executors.newVirtualThreadPerTaskExecutor()) {
                var calls = new ArrayList<Future<JsonNode>>();
                for (String peer : peers)
                    calls.add(pool.submit(() -> call(peer, "worker/set_rate", update, 1000)));
                Double sourcePosition = null;
                for (var pending : calls) {
                    var result = pending.get();
                    if (!result.isNumber() || !Double.isFinite(result.asDouble())
                            || sourcePosition != null && Double.compare(sourcePosition, result.asDouble()) != 0)
                        throw new IOException("Frontends disagree on the rate change source position");
                    sourcePosition = result.asDouble();
                }
                if (stop || System.currentTimeMillis() >= switchAt)
                    throw new IOException("Rate change was not acknowledged before the switch");
                lastSwitchEpochMillis = switchAt;
                return switchAt;
            } catch (Exception failure) {
                requestStop();
                throw failure;
            }
        }

        private JsonNode call(String url, String operation, Object args) throws Exception {
            return call(url, operation, args, 2_000);
        }

        private JsonNode call(String url, String operation, Object args, int timeoutMillis) throws Exception {
            var body = Map.of("interface", operation, "args", args, "timeout_ms", timeoutMillis);
            var request = HttpRequest.newBuilder(URI.create(url + "/invoke")).timeout(Duration.ofMillis(timeoutMillis + 1_000L))
                .header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofByteArray(JSON.writeValueAsBytes(body))).build();
            var response = http.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() == 504 && operation.equals("worker/state"))
                throw new HttpTimeoutException(operation + " at " + url + ": HTTP 504");
            if (response.statusCode() != 200) throw new IOException(operation + " at " + url + ": HTTP " + response.statusCode());
            var result = JSON.readTree(response.body());
            if (!result.isObject() || result.size() != 1 || !result.has("result")) throw new IOException("Invalid Frontend response");
            return result.get("result");
        }

        private void supervise() {
            var states = new LinkedHashMap<String, State>();
            var unavailable = new HashSet<String>();
            var stateTimeouts = new HashMap<String, Integer>();
            boolean halted = false;
            long stoppingDeadline = Long.MAX_VALUE;
            try (var pool = Executors.newVirtualThreadPerTaskExecutor()) {
                while (true) {
                    if ((stop || !errors.isEmpty()) && !halted) {
                        halted = true;
                        stoppingDeadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(config.drain_timeout_ms() + 10000);
                        // Stop all peers concurrently; one unreachable peer must not serialize the rest.
                        var calls = new ArrayList<Future<JsonNode>>();
                        for (String peer : peers) calls.add(pool.submit(() -> call(peer, "worker/halt", new Empty())));
                        for (var pending : calls) try { pending.get(); }
                        catch (ExecutionException failure) { error("Stop propagation failed: " + failure.getCause()); }
                    }
                    var queries = new LinkedHashMap<String, Future<State>>();
                    for (String peer : peers) {
                        if (unavailable.contains(peer) || states.containsKey(peer) && states.get(peer).done()) continue;
                        queries.put(peer, pool.submit(() ->
                            JSON.treeToValue(call(peer, "worker/state", new Empty(), 5_000), State.class)));
                    }
                    for (var query : queries.entrySet()) {
                        String peer = query.getKey();
                        try {
                            var state = query.getValue().get();
                            states.put(peer, state);
                            stateTimeouts.remove(peer);
                            if (!state.errors().isEmpty()) error(peer + ": " + state.errors().getFirst());
                        } catch (ExecutionException failure) {
                            var cause = failure.getCause();
                            if (cause instanceof HttpTimeoutException && stateTimeouts.merge(peer, 1, Integer::sum) < 3) continue;
                            error(peer + ": " + cause);
                            unavailable.add(peer);
                        }
                    }
                    if (states.size() == peers.size() && states.values().stream().allMatch(State::done) && unavailable.isEmpty()) break;
                    if (halted && (System.nanoTime() >= stoppingDeadline
                            || peers.stream().allMatch(p -> unavailable.contains(p) || states.containsKey(p) && states.get(p).done()))) break;
                    Thread.sleep(100);
                }
                if (!unavailable.isEmpty() || states.size() != peers.size() || states.values().stream().anyMatch(s -> !s.done()))
                    error("Frontend results incomplete");
            } catch (Exception failure) { error("Coordinator failed: " + failure); }
            var result = new Summary(Map.copyOf(states), List.copyOf(errors));
            try { save(directory.resolve("coordinator/result.json"), result); }
            catch (IOException failure) {
                error("Cannot save Frontend result: " + failure);
                result = new Summary(Map.copyOf(states), List.copyOf(errors));
            }
            finished.complete(result);
        }

        private void error(String error) { if (errors.isEmpty()) errors.add(error); }
    }
}
