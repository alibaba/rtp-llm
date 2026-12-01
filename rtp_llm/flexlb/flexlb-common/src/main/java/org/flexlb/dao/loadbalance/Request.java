package org.flexlb.dao.loadbalance;

import com.fasterxml.jackson.annotation.JsonAlias;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Getter;
import lombok.Setter;
import lombok.ToString;

import java.util.List;
import java.util.concurrent.TimeUnit;
import com.fasterxml.jackson.annotation.JsonIgnore;
import org.flexlb.dao.route.RoleType;
import java.util.EnumSet;
import java.util.Set;

@Getter
@Setter
@ToString
@JsonIgnoreProperties(ignoreUnknown = true)
public class Request {
    public static final long DEFAULT_GENERATE_TIMEOUT_MS =
            TimeUnit.HOURS.toMillis(1L);

    @ToString.Exclude
    @JsonProperty("block_cache_keys")
    private List<Long> blockCacheKeys;

    @ToString.Exclude
    @JsonProperty("cache_affinity_keys")
    @JsonAlias("media_keys")
    private List<String> cacheAffinityKeys;

    @JsonProperty("selected_vit")
    private ServerStatus selectedVit;

    @JsonProperty("vit_route_only")
    private boolean vitRouteOnly;

    @JsonProperty("seq_len")
    private long seqLen;

    @JsonProperty("cache_key_block_size")
    private long cacheKeyBlockSize;

    @JsonIgnore
    private final Set<RoleType> requestedRoles =
            EnumSet.noneOf(RoleType.class);

    @JsonProperty("request_id")
    private String requestId = "0";

    /** Upstream generation timeout retained for transport compatibility. */
    @JsonProperty("generate_timeout")
    private long generateTimeout = DEFAULT_GENERATE_TIMEOUT_MS;

    @JsonProperty("request_time_ms")
    private long requestTimeMs;

    @JsonProperty("api_key")
    @JsonAlias({"apikey", "apiKey"})
    @ToString.Exclude
    private String apiKey;

    @JsonProperty("max_new_tokens")
    private int maxNewTokens = 1;

    @JsonProperty("num_beams")
    private int numBeams = 1;

    @JsonProperty("force_disable_sp_run")
    private boolean forceDisableSpRun = false;


    @JsonProperty("model")
    private String model = "";

    /**
     * priority scheduling QoS priority. Valid range: 1-100 (higher = more important).
     * Set by {@code PriorityNormalizer.normalize()} upstream — always 1-100
     * in production; the proto3 default 0 only appears before normalization.
     * See {@code PriorityNormalizer}.
     */
    @JsonProperty("priority")
    private int priority = 0;

}
