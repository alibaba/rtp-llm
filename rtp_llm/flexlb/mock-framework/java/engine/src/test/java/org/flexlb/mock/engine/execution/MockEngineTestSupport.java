package org.flexlb.mock.engine.execution;

import org.flexlb.mock.engine.cache.KvCacheManager;

/**
 * Exposes package-private mock engine internals for test suites outside the execution package.
 */
public final class MockEngineTestSupport {
    private MockEngineTestSupport() {}

    public static KvCacheManager cacheManager(LLMMockEngine engine) {
        return engine.cacheManager;
    }
}
