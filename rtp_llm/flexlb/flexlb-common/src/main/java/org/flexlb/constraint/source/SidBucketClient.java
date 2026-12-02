package org.flexlb.constraint.source;

import java.time.Duration;
import java.util.List;
import java.util.concurrent.CompletableFuture;

/** Internal storage adapters must return errors, never a successful partial/failed query. */
public interface SidBucketClient {
    enum TableType { KKV, KV }

    CompletableFuture<List<Row>> readAsync(String pkey, int limit, Duration timeout);

    default CompletableFuture<List<Row>> readKeysAsync(List<String> keys, Duration timeout) {
        return CompletableFuture.failedFuture(new UnsupportedOperationException("KV reads are not supported by this client"));
    }

    record Row(String pkey, String itemId, String sid) { }
}
