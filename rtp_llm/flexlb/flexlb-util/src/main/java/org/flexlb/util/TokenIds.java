package org.flexlb.util;

import java.util.Objects;

/**
 * Read-only, indexed access to prompt token IDs without requiring an array copy.
 */
public interface TokenIds {

    int size();

    int getInt(int index);

    static TokenIds wrap(int[] values) {
        return new ArrayTokenIds(values);
    }

    /**
     * Exposes an array-backed token view without copying the caller's array.
     */
    final class ArrayTokenIds implements TokenIds {
        private final int[] values;

        private ArrayTokenIds(int[] values) {
            this.values = Objects.requireNonNull(values, "token IDs must not be null");
        }

        @Override
        public int size() {
            return values.length;
        }

        @Override
        public int getInt(int index) {
            return values[index];
        }
    }
}
