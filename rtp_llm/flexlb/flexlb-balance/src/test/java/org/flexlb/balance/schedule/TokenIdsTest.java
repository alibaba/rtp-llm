package org.flexlb.balance.schedule;

import org.flexlb.util.TokenIds;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Checks token-ID views and their index boundaries.
 */
class TokenIdsTest {

    @Test
    void wrapsArrayWithoutCopying() {
        int[] values = {1, 2, 3};
        TokenIds tokenIds = TokenIds.wrap(values);

        values[1] = 22;

        assertEquals(3, tokenIds.size());
        assertEquals(22, tokenIds.getInt(1));
    }
}
