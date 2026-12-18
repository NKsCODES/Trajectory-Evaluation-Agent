package com.nkscodes.refund.security;

import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;
import org.springframework.security.core.authority.SimpleGrantedAuthority;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.web.filter.OncePerRequestFilter;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;

/**
 * Authentication: who is calling? Reads the X-API-Key header, hashes it, and compares it in
 * constant time against configured client hashes. On a match, the client's roles become
 * Spring Security authorities, which {@link SecurityConfig} uses for authorization.
 */
public class ApiKeyAuthenticationFilter extends OncePerRequestFilter {

    public static final String HEADER = "X-API-Key";

    private final List<ApiKeyProperties.Client> clients;

    public ApiKeyAuthenticationFilter(ApiKeyProperties properties) {
        this.clients = properties.clients();
    }

    @Override
    protected void doFilterInternal(HttpServletRequest request, HttpServletResponse response, FilterChain chain)
            throws ServletException, IOException {
        String presented = request.getHeader(HEADER);
        if (presented != null && !presented.isBlank()) {
            byte[] presentedHash = sha256(presented);
            for (ApiKeyProperties.Client client : clients) {
                byte[] expected = HexFormat.of().parseHex(client.keySha256());
                if (MessageDigest.isEqual(presentedHash, expected)) {
                    List<SimpleGrantedAuthority> authorities = client.roles().stream()
                            .map(role -> new SimpleGrantedAuthority("ROLE_" + role))
                            .toList();
                    var auth = new UsernamePasswordAuthenticationToken(client.name(), null, authorities);
                    SecurityContextHolder.getContext().setAuthentication(auth);
                    break;
                }
            }
        }
        chain.doFilter(request, response);
    }

    static byte[] sha256(String value) {
        try {
            return MessageDigest.getInstance("SHA-256").digest(value.getBytes(StandardCharsets.UTF_8));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 not available", e);
        }
    }
}
