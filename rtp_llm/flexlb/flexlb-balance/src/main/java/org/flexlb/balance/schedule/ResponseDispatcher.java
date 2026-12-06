package org.flexlb.balance.schedule;

import org.flexlb.balance.request.Response;
import org.flexlb.util.Failures;

import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;

import static com.google.common.base.Preconditions.checkState;

/**
 * Runs asynchronous frontend response completions off the request monitor and drains them on close.
 * External callers mutate {@link RequestFuture} through the lifecycle arbitrator to keep one winner.
 */
public final class ResponseDispatcher implements AutoCloseable {
    private final ThreadLocal<Boolean> dispatching = new ThreadLocal<>();
    private final ThreadPoolExecutor workers;
    private final Object drainLock = new Object();

    private CompletableFuture<Throwable> closeResult;

    private int inFlight;

    ResponseDispatcher(int configuredWorkers) {
        workers =
                new ThreadPoolExecutor(
                        configuredWorkers,
                        configuredWorkers,
                        0L,
                        TimeUnit.MILLISECONDS,
                        new LinkedBlockingQueue<>(),
                        Thread.ofPlatform().daemon().name("response-completion-", 0).factory(),
                        new ThreadPoolExecutor.AbortPolicy());
        workers.prestartAllCoreThreads();
    }

    /**
     * Stops accepting new dispatches, waits for accepted callbacks to finish, and closes workers.
     */
    @Override
    public void close() {
        checkShutdownThread();
        boolean interrupted = false;
        try {
            synchronized (drainLock) {
                if (closeResult == null) {
                    closeResult = new CompletableFuture<>();
                }
                while (inFlight != 0) {
                    try {
                        drainLock.wait();
                    } catch (InterruptedException interruption) {
                        interrupted = true;
                    }
                }
                if (!closeResult.isDone()) {
                    finishClose();
                }
                Failures.rethrow(closeResult.join(), "response dispatcher close failed");
            }
        } finally {
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }

    void checkShutdownThread() {
        checkState(
                !Boolean.TRUE.equals(dispatching.get()),
                "scheduler shutdown cannot wait for its own request work or response callback");
    }

    void dispatchResponse(RequestFuture future, Response response) {
        Objects.requireNonNull(future, "future");
        if (!tryAcquireSlot()) {
            var rejected = new RejectedExecutionException("response dispatcher is closed");
            future.completeExceptionallyOwned(rejected);
            throw rejected;
        }
        try {
            workers.execute(
                    () -> {
                        try {
                            invoke(() -> future.completeOwned(response));
                        } finally {
                            releaseSlot();
                        }
                    });
        } catch (RuntimeException | Error rejected) {
            try {
                future.completeExceptionallyOwned(rejected);
            } finally {
                releaseSlot();
            }
            throw Failures.propagate(rejected, "response submission failed");
        }
    }

    private boolean tryAcquireSlot() {
        synchronized (drainLock) {
            if (closeResult != null) {
                return false;
            }
            inFlight++;
            return true;
        }
    }

    private boolean invoke(BooleanSupplier operation) {
        Boolean previous = dispatching.get();
        dispatching.set(Boolean.TRUE);
        try {
            return operation.getAsBoolean();
        } finally {
            if (previous == null) dispatching.remove();
            else dispatching.set(previous);
        }
    }

    private void releaseSlot() {
        synchronized (drainLock) {
            checkState(inFlight > 0, "response dispatch already released");
            if (--inFlight == 0) drainLock.notifyAll();
        }
    }

    private void finishClose() {
        boolean interrupted = false;
        Throwable failure = null;
        try {
            failure = Failures.run(null, workers::shutdown);
            while (failure == null && !workers.isTerminated()) {
                try {
                    workers.awaitTermination(1, TimeUnit.DAYS);
                } catch (InterruptedException interruption) {
                    interrupted = true;
                }
            }
        } catch (Throwable shutdownFailure) {
            failure = Failures.append(failure, shutdownFailure);
        } finally {
            closeResult.complete(failure);
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }
    }

    /**
     * Request response future whose external mutations route through lifecycle arbitration.
     */
    static final class RequestFuture extends CompletableFuture<Response> {
        private volatile ExternalCompletionHandler externalHandler;

        RequestFuture(ResponseDispatcher dispatcher, ExternalCompletionHandler externalHandler) {
            Objects.requireNonNull(dispatcher, "dispatcher");
            Objects.requireNonNull(externalHandler, "externalHandler");
            this.externalHandler =
                    (kind, value, failure) -> {
                        if (!dispatcher.tryAcquireSlot()) return false;
                        try {
                            return dispatcher.invoke(
                                    () -> externalHandler.complete(kind, value, failure));
                        } finally {
                            dispatcher.releaseSlot();
                        }
                    };
        }

        @Override
        public boolean complete(Response value) {
            var handler = externalHandler;
            return handler != null && handler.complete(Completion.RESPONSE, value, null);
        }

        @Override
        public boolean completeExceptionally(Throwable ex) {
            var handler = externalHandler;
            return handler != null
                    && handler.complete(Completion.FAILURE, null, Objects.requireNonNull(ex, "ex"));
        }

        @Override
        public boolean cancel(boolean mayInterruptIfRunning) {
            var handler = externalHandler;
            return handler != null && handler.complete(Completion.CANCELLATION, null, null);
        }

        boolean completeOwned(Response value) {
            boolean completed = super.complete(value);
            if (isDone()) externalHandler = null;
            return completed;
        }

        boolean completeExceptionallyOwned(Throwable failure) {
            boolean completed = super.completeExceptionally(failure);
            if (isDone()) externalHandler = null;
            return completed;
        }

        boolean cancelOwned() {
            boolean completed = super.cancel(false);
            if (isDone()) externalHandler = null;
            return completed;
        }

        enum Completion {
            RESPONSE,
            FAILURE,
            CANCELLATION
        }

        /**
         * Routes external response, failure, or cancellation attempts on {@link RequestFuture}
         * through the request lifecycle arbitrator.
         */
        @FunctionalInterface
        interface ExternalCompletionHandler {
            boolean complete(Completion kind, Response response, Throwable failure);
        }
    }
}
