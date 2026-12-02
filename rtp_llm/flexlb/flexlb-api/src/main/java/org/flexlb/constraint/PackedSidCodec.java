package org.flexlb.constraint;

/** Lossless, lexicographically ordered encoding. This is not a hash of the SID. */
final class PackedSidCodec {
    private final ConstraintTreeSidMapping mapping;
    final int levels;
    final int bits;
    final long mask;

    PackedSidCodec(ConstraintTreeSidMapping mapping) {
        this.mapping = mapping;
        levels = mapping.resolvedCodebook().levels();
        bits = 32 - Integer.numberOfLeadingZeros(mapping.vocabSize() - 1);
        if (levels < 1 || bits < 1 || (long) levels * bits > 63) {
            throw new IllegalArgumentException("packed disk scan requires fixed SID depth fitting in 63 bits");
        }
        mask = (1L << bits) - 1;
    }

    long encode(String sid) {
        // Only this bounded, per-row buffer is live; no per-SID objects are retained.
        long[] value = {0, 0};
        mapping.resolvedCodebook().visitSymbols(sid, symbol -> {
            Integer token = mapping.tokens().get(symbol);
            if (token == null) { throw new IllegalArgumentException("unknown SID symbol: " + symbol); }
            value[0] = (value[0] << bits) | token;
            value[1]++;
        });
        if (value[1] != levels) { throw new IllegalArgumentException("SID depth disagrees with codebook"); }
        return value[0];
    }

    int token(long value, int level) { return (int) ((value >>> ((levels - 1 - level) * bits)) & mask); }
    long prefix(long value, int depth) { return depth == 0 ? 0 : value >>> ((levels - depth) * bits); }
}
