package org.flexlb.util.discovery;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Data;

/**
 * Describes a provider endpoint and the protocol used by its consumer. Legacy VipServer types are
 * accepted during deserialization; an explicit discovery configuration takes precedence.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
@Data
public class DiscoveryEndpoint {

    @JsonProperty("address")
    private String address;

    @JsonProperty("protocol")
    private String protocol;

    @JsonProperty("path")
    private String path;

    @JsonProperty("discovery")
    private DiscoverySettings discovery;

    @JsonProperty(value = "type", access = JsonProperty.Access.WRITE_ONLY)
    public void setLegacyType(String type) {
        if (discovery == null && "VipServer".equalsIgnoreCase(type)) {
            discovery = new DiscoverySettings();
            discovery.setType(ServiceDiscoveryType.VIPSERVER);
        }
    }
}
