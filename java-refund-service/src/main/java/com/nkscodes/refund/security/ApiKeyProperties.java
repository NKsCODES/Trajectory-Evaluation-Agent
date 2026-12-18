package com.nkscodes.refund.security;

import org.springframework.boot.context.properties.ConfigurationProperties;

import java.util.List;

/**
 * API clients allowed to call the service. Only the SHA-256 hash of each key is configured,
 * so plaintext keys never live in config files or the repository.
 */
@ConfigurationProperties(prefix = "refund.security")
public record ApiKeyProperties(List<Client> clients) {

    public ApiKeyProperties {
        clients = clients == null ? List.of() : List.copyOf(clients);
    }

    /** @param name client name, @param keySha256 hex SHA-256 of the API key, @param roles granted roles */
    public record Client(String name, String keySha256, List<String> roles) {
        public Client {
            roles = roles == null ? List.of() : List.copyOf(roles);
        }
    }
}
