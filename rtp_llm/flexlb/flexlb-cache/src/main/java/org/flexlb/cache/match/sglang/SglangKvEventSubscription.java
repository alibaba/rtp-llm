package org.flexlb.cache.match.sglang;

import lombok.extern.slf4j.Slf4j;
import org.flexlb.config.SglangKvEventsConfig;
import org.flexlb.dao.master.WorkerStatus;
import org.zeromq.SocketType;
import org.zeromq.ZContext;
import org.zeromq.ZMQ;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.concurrent.TimeUnit;

/**
 * Owns the SUB and replay sockets for one Prefill worker generation.
 */
@Slf4j
final class SglangKvEventSubscription implements Runnable {
    private static final int LIVE_QUEUE_LIMIT = 256;
    private static final int REPLAY_QUEUE_LIMIT = 512;
    private static final int MAX_REPLAY_BATCHES = 16_384;
    private static final int MAX_FRAME_BYTES = 1 << 20;
    private static final int POLL_MS = 100;

    private final ZContext context;
    private final SglangKvEventsConfig config;
    private final WorkerStatus worker;
    private final SglangWorkerCache cache;
    private final byte[] topic;
    private volatile boolean stopped;
    private volatile Thread readerThread;
    private long connectionAttempt;

    SglangKvEventSubscription(ZContext context,
                              SglangKvEventsConfig config,
                              WorkerStatus worker,
                              SglangWorkerCache cache) {
        this.context = context;
        this.config = config;
        this.worker = worker;
        this.cache = cache;
        this.topic = config.getTopic().getBytes(StandardCharsets.UTF_8);
    }

    @Override
    public void run() {
        readerThread = Thread.currentThread();
        long nextWarning = System.nanoTime();
        while (isRunning()) {
            try {
                receiveEvents();
            } catch (IOException | RuntimeException error) {
                long now = System.nanoTime();
                if (isRunning() && now - nextWarning >= 0) {
                    log.warn("SGLang KV events unavailable for worker {} generation {}: {}", worker.getLogicalIpPort(),
                            worker.getGenerationId(), error.getMessage());
                    nextWarning = now + TimeUnit.SECONDS.toNanos(30);
                }
            } finally {
                cache.reset();
            }
            if (!isRunning()) {
                return;
            }
            try {
                Thread.sleep(config.getReconcileIntervalMs());
            } catch (InterruptedException stopped) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private boolean isRunning() {
        return !stopped && worker.isActiveGeneration() && !Thread.currentThread().isInterrupted();
    }

    void stop() {
        stopped = true;
        Thread reader = readerThread;
        if (reader != null) {
            reader.interrupt();
        }
    }

    private void receiveEvents() throws IOException {
        String monitorAddress = "inproc://sglang-kv-" + worker.getGenerationId() + "-" + ++connectionAttempt;
        try (ZMQ.Socket live = openSocket(SocketType.SUB, LIVE_QUEUE_LIMIT);
                ZMQ.Socket monitor = context.createSocket(SocketType.PAIR);
                ZMQ.Socket replay = openSocket(SocketType.DEALER, REPLAY_QUEUE_LIMIT)) {
            if (!live.monitor(monitorAddress, ZMQ.EVENT_CONNECTED | ZMQ.EVENT_DISCONNECTED)
                    || !monitor.connect(monitorAddress) || !live.subscribe(topic)
                    || !live.connect(address(config.getPublishPort()))
                    || !replay.connect(address(config.getReplayPort()))) {
                throw new IOException("Failed to start SGLang KV event sockets");
            }
            waitForPublisher(monitor);
            replayFromNextSequence(replay, monitor, null);
            long interval = TimeUnit.MILLISECONDS.toNanos(config.getReconcileIntervalMs());
            long nextReplayAt = System.nanoTime() + interval;
            while (isRunning()) {
                checkPublisherConnection(monitor);
                if (System.nanoTime() - nextReplayAt >= 0) {
                    // Fetch events lost at the end of the stream, where no later live sequence can reveal a gap.
                    replayFromNextSequence(replay, monitor, null);
                    nextReplayAt = System.nanoTime() + interval;
                }
                byte[] firstFrame = live.recv();
                if (firstFrame != null) {
                    Frame frame = readFrame(live, firstFrame);
                    if (frame.sequence() > cache.nextSequence()) {
                        cache.suspendMatches();
                        replayFromNextSequence(replay, monitor, frame);
                    } else if (frame.sequence() == cache.nextSequence()) {
                        updateCache(frame);
                    }
                }
            }
        }
    }

    private ZMQ.Socket openSocket(SocketType type, int queueLimit) {
        ZMQ.Socket socket = context.createSocket(type);
        socket.setLinger(0);
        socket.setIPv6(worker.getIp().indexOf(':') >= 0);
        socket.setMaxMsgSize(MAX_FRAME_BYTES);
        socket.setRcvHWM(queueLimit);
        socket.setReceiveTimeOut(POLL_MS);
        socket.setSendTimeOut(POLL_MS);
        socket.setHeartbeatIvl(config.getReconcileIntervalMs());
        socket.setHeartbeatTimeout(config.getReplayTimeoutMs());
        return socket;
    }

    private String address(int port) {
        String ip = worker.getIp();
        String host = ip.indexOf(':') >= 0 ? "[" + ip + "]" : ip;
        return "tcp://" + host + ":" + port;
    }

    private void waitForPublisher(ZMQ.Socket monitor) throws IOException {
        monitor.setReceiveTimeOut(POLL_MS);
        long deadline = replayDeadline();
        while (isRunning() && System.nanoTime() - deadline < 0) {
            ZMQ.Event event = ZMQ.Event.recv(monitor);
            if (event != null && event.getEvent() == ZMQ.EVENT_CONNECTED) {
                return;
            }
        }
        throw new IOException("SGLang KV publisher connection timed out");
    }

    private void checkPublisherConnection(ZMQ.Socket monitor) throws IOException {
        ZMQ.Event event = ZMQ.Event.recv(monitor, ZMQ.DONTWAIT);
        while (event != null) {
            if (event.getEvent() == ZMQ.EVENT_DISCONNECTED) {
                throw new IOException("SGLang KV publisher disconnected");
            }
            event = ZMQ.Event.recv(monitor, ZMQ.DONTWAIT);
        }
    }

    private void replayFromNextSequence(ZMQ.Socket replay, ZMQ.Socket monitor, Frame pendingLive) throws IOException {
        long deadline = replayDeadline();
        byte[] start = ByteBuffer.allocate(Long.BYTES).putLong(cache.nextSequence()).array();
        if (!replay.sendMore(new byte[0]) || !replay.send(start)) {
            throw new IOException("SGLang KV replay request failed");
        }
        int batches = 0;
        while (isRunning() && System.nanoTime() - deadline < 0) {
            checkPublisherConnection(monitor);
            byte[] delimiter = replay.recv();
            if (delimiter == null) {
                continue;
            }
            if (delimiter.length != 0) {
                throw new IOException("Invalid SGLang KV replay delimiter");
            }
            Frame frame = readFrame(replay, nextFrame(replay));
            if (frame.sequence() == -1 && frame.topic().length == 0 && frame.payload().length == 0) {
                checkPublisherConnection(monitor);
                // Resolve the known live gap before readers can use the rebuilt index.
                if (pendingLive != null && pendingLive.sequence() >= cache.nextSequence()) {
                    updateCache(pendingLive);
                }
                cache.finishReplay();
                return;
            }
            if (++batches > MAX_REPLAY_BATCHES || frame.sequence() < cache.nextSequence()) {
                throw new IOException("Invalid SGLang KV replay sequence");
            }
            updateCache(frame);
        }
        throw new IOException("SGLang KV replay timed out");
    }

    private long replayDeadline() {
        return System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(config.getReplayTimeoutMs());
    }

    private Frame readFrame(ZMQ.Socket socket, byte[] firstFrame) throws IOException {
        byte[] sequence = nextFrame(socket);
        byte[] payload = nextFrame(socket);
        if (sequence.length != Long.BYTES || socket.hasReceiveMore()) {
            throw new IOException("Invalid SGLang KV event envelope");
        }
        return new Frame(firstFrame, ByteBuffer.wrap(sequence).getLong(), payload);
    }

    private byte[] nextFrame(ZMQ.Socket socket) throws IOException {
        byte[] frame = socket.hasReceiveMore() ? socket.recv() : null;
        if (frame == null || frame.length > MAX_FRAME_BYTES) {
            throw new IOException("Missing or oversized SGLang KV event frame");
        }
        return frame;
    }

    private void updateCache(Frame frame) throws IOException {
        if (!Arrays.equals(topic, frame.topic()) || frame.sequence() < 0 || frame.sequence() == Long.MAX_VALUE) {
            throw new IOException("Invalid SGLang KV event topic or sequence");
        }
        cache.update(frame.sequence(), SglangKvEventBatch.decode(frame.payload()));
    }

    private record Frame(byte[] topic, long sequence, byte[] payload) {
    }
}
