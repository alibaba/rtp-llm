package org.flexlb.dao.loadbalance;

import java.util.Comparator;

/** Preserve the numeric tie break of legacy clients; opaque IDs follow in lexical order. */
public enum RequestIdOrder implements Comparator<String> {
    INSTANCE;

    @Override
    public int compare(String left, String right) {
        Long a = canonicalNumber(left);
        Long b = canonicalNumber(right);
        if (a == null && b == null) {
            return left.compareTo(right);
        }
        if (a == null) { return 1; }
        if (b == null) { return -1; }
        return Long.compare(a, b);
    }

    public static boolean validPreemptionId(String id) {
        if (id == null || id.isBlank()) { return false; }
        Long number = canonicalNumber(id);
        return number == null || number > 0;
    }

    /** Returns null for opaque IDs, including distinct spellings such as 01. */
    public static Long canonicalNumber(String id) {
        try {
            long value = Long.parseLong(id);
            return Long.toString(value).equals(id) ? value : null;
        } catch (NumberFormatException ignored) {
            return null;
        }
    }
}
