package org.flexlb.constraint;

import com.fasterxml.jackson.annotation.JsonProperty;

import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Consumer;
import java.util.regex.Pattern;

/** The symbol grammar advertised by the model's tokenizer. */
public record SidCodebook(String format, @JsonProperty("symbol_template") String symbolTemplate,
                          int levels, @JsonProperty("level_base") int levelBase) {
    private static final ConcurrentHashMap<String, Pattern> PATTERNS = new ConcurrentHashMap<>();

    public static SidCodebook legacy() { return new SidCodebook("symbol_template", "C{value}", 2, 0); }

    static SidCodebook legacyReader() { return new SidCodebook("symbol_template", "C{value}", 0, 0); }

    public SidCodebook validated() {
        String remainder = symbolTemplate == null ? "" : symbolTemplate.replace("{value}", "")
                .replace("{level}", "");
        if (!"symbol_template".equals(format) || symbolTemplate == null
                || symbolTemplate.length() > 128 || !symbolTemplate.matches("[!-~]+")
                || count(symbolTemplate, "{value}") != 1 || count(symbolTemplate, "{level}") > 1
                || remainder.contains("{") || remainder.contains("}")
                || symbolTemplate.contains("{level}{value}") || symbolTemplate.contains("{value}{level}")
                || levels < 0 || levels > 64 || levelBase < 0 || levelBase > 1_000_000
                || (hasLevel() && levels == 0)) {
            throw new IllegalArgumentException("invalid SID codebook descriptor");
        }
        pattern();
        return this;
    }

    public boolean hasLevel() { return symbolTemplate != null && symbolTemplate.contains("{level}"); }

    private Pattern pattern() {
        return PATTERNS.computeIfAbsent(symbolTemplate, template -> {
            StringBuilder expression = new StringBuilder();
            for (int i = 0; i < template.length();) {
                if (template.startsWith("{value}", i)) { expression.append("[0-9]+"); i += 7; }
                else if (template.startsWith("{level}", i)) { expression.append("(?<level>[0-9]+)"); i += 7; }
                else { expression.append(Pattern.quote(template.substring(i, i + 1))); i++; }
            }
            return Pattern.compile(expression.toString());
        });
    }

    public boolean isSymbol(String symbol) {
        var matcher = pattern().matcher(symbol);
        if (!matcher.matches()) { return false; }
        if (!hasLevel()) { return true; }
        String layer = matcher.group("level");
        for (int i = 0; i < levels; i++) {
            if (layer.equals(Integer.toString(levelBase + i))) { return true; }
        }
        return false;
    }

    public void visitSymbols(String sid, Consumer<String> visitor) {
        if (sid == null || sid.isEmpty()) { throw new IllegalArgumentException("empty SID"); }
        var matcher = pattern().matcher(sid);
        int position = 0, count = 0;
        while (matcher.find()) {
            if (matcher.start() != position
                    || (hasLevel() && !matcher.group("level").equals(Integer.toString(levelBase + count)))) {
                throw new IllegalArgumentException("SID does not match codebook template or level order");
            }
            visitor.accept(matcher.group());
            position = matcher.end();
            count++;
        }
        if (position != sid.length() || count == 0 || (levels > 0 && count != levels)) {
            throw new IllegalArgumentException("SID does not match codebook template or level count");
        }
    }

    public void validateSid(String sid) { visitSymbols(sid, symbol -> { }); }

    String canonicalDescription() {
        return format + "\n" + symbolTemplate + "\n" + levels + "\n" + levelBase + "\n";
    }

    private static int count(String value, String part) {
        return (value.length() - value.replace(part, "").length()) / part.length();
    }
}
