package org.flexlb.constraint;

import com.fasterxml.jackson.annotation.JsonProperty;
import org.flexlb.constraint.ConstraintTreeModels.BuildRequest;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Pattern;

/** A tokenizer-owned, immutable mapping. SID numbers are NOT token ids. */
public record ConstraintTreeSidMapping(
        @JsonProperty("mapping_fingerprint") String fingerprint,
        @JsonProperty("vocab_size") int vocabSize,
        @JsonProperty("start_token_id") int startTokenId,
        @JsonProperty("end_token_id") int endTokenId,
        Map<String, Integer> tokens,
        SidCodebook codebook) {

    public ConstraintTreeSidMapping(String fingerprint, int vocabSize, int startTokenId, int endTokenId,
                                    Map<String, Integer> tokens) {
        this(fingerprint, vocabSize, startTokenId, endTokenId, tokens, null);
    }

    public SidCodebook resolvedCodebook() { return codebook == null ? SidCodebook.legacy() : codebook; }

    public ConstraintTreeSidMapping validated() {
        if (tokens == null || tokens.isEmpty() || vocabSize <= 0 || startTokenId < 0 || startTokenId >= vocabSize
                || endTokenId < 0 || endTokenId >= vocabSize || startTokenId == endTokenId) {
            throw new IllegalArgumentException("Worker SID mapping is incomplete");
        }
        SidCodebook grammar = resolvedCodebook().validated();
        if (codebook != null && codebook.levels() < 1) {
            throw new IllegalArgumentException("Worker codebook must specify a positive level count");
        }
        Map<String, Integer> sorted = new TreeMap<>(tokens);
        HashSet<Integer> ids = new HashSet<>();
        MessageDigest digest = newDigest();
        update(digest, "rtp-sid-mapping-v" + (codebook == null ? "1" : "2") + "\n"
                + vocabSize + "\n" + startTokenId + "\n" + endTokenId + "\n");
        if (codebook != null) { update(digest, grammar.canonicalDescription()); }
        for (var entry : sorted.entrySet()) {
            Integer id = entry.getValue();
            if (!grammar.isSymbol(entry.getKey()) || id == null || id < 0 || id >= vocabSize
                    || id == startTokenId || id == endTokenId || !ids.add(id)) {
                throw new IllegalArgumentException("Worker SID mapping contains invalid or aliased tokens");
            }
            update(digest, entry.getKey() + "\t" + id + "\n");
        }
        if (!HexFormat.of().formatHex(digest.digest()).equals(fingerprint)) {
            throw new IllegalArgumentException("Worker SID mapping fingerprint verification failed");
        }
        return new ConstraintTreeSidMapping(fingerprint, vocabSize, startTokenId, endTokenId, Map.copyOf(sorted), codebook);
    }

    public void validateSid(String sid) {
        resolvedCodebook().visitSymbols(sid, symbol -> {
            if (!tokens.containsKey(symbol)) { throw new IllegalArgumentException("unknown SID symbol: " + symbol); }
        });
    }

    public BuildRequest convert(BuildRequest request) {
        if ((request.startTokenId() != null && request.startTokenId() != startTokenId)
                || (request.endTokenId() != null && request.endTokenId() != endTokenId)) {
            throw new IllegalArgumentException("request start/end token ids disagree with Worker SID mapping");
        }
        if (!request.hasSids() || request.sids().get(0).matches("[0-9]+(?:"
                + Pattern.quote(request.resolvedSeparator()) + "[0-9]+)*")) {
            // Existing numeric inputs retain variable-length trie support.
            return new BuildRequest(request.version(), request.model(), startTokenId, endTokenId,
                    request.separator(), request.rqTokenIds(), request.sids());
        }
        var sequences = new ArrayList<int[]>(request.sids().size());
        for (int index = 0; index < request.sids().size(); index++) {
            String sid = request.sids().get(index);
            var ids = new ArrayList<Integer>();
            try {
                resolvedCodebook().visitSymbols(sid, symbol -> {
                    Integer id = tokens.get(symbol);
                    if (id == null) { throw new IllegalArgumentException("unknown SID symbol: " + symbol); }
                    ids.add(id);
                });
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException("invalid SID at index " + index + ": " + e.getMessage(), e);
            }
            sequences.add(ids.stream().mapToInt(Integer::intValue).toArray());
        }
        return new BuildRequest(request.version(), request.model(), startTokenId, endTokenId, request.separator(),
                sequences, null);
    }

    static MessageDigest newDigest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    static void update(MessageDigest digest, String value) {
        digest.update(value.getBytes(StandardCharsets.UTF_8));
    }
}
