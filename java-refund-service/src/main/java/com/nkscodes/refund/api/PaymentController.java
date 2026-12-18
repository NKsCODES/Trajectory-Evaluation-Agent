package com.nkscodes.refund.api;

import com.nkscodes.refund.api.Dtos.CreatePaymentRequest;
import com.nkscodes.refund.api.Dtos.PaymentResponse;
import com.nkscodes.refund.api.Dtos.RefundRequest;
import com.nkscodes.refund.api.Dtos.RefundResponse;
import com.nkscodes.refund.service.RefundService;
import jakarta.validation.Valid;
import jakarta.validation.constraints.Pattern;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.validation.annotation.Validated;
import org.springframework.web.bind.annotation.*;

import java.net.URI;
import java.util.List;

@RestController
@RequestMapping("/api/v1/payments")
@Validated
public class PaymentController {

    public static final String IDEMPOTENCY_KEY = "Idempotency-Key";
    public static final String REPLAYED_HEADER = "Idempotent-Replayed";

    private final RefundService service;

    public PaymentController(RefundService service) {
        this.service = service;
    }

    @PostMapping
    public ResponseEntity<PaymentResponse> create(@Valid @RequestBody CreatePaymentRequest request) {
        var payment = service.createPayment(request.amountMinor(), request.currency());
        return ResponseEntity.created(URI.create("/api/v1/payments/" + payment.getId()))
                .body(PaymentResponse.from(payment));
    }

    @GetMapping("/{paymentId}")
    public PaymentResponse get(@PathVariable long paymentId) {
        return PaymentResponse.from(service.getPayment(paymentId));
    }

    /** Returns 201 for a new refund and 200 (with Idempotent-Replayed: true) for a safe retry. */
    @PostMapping("/{paymentId}/refunds")
    public ResponseEntity<RefundResponse> refund(
            @PathVariable long paymentId,
            @RequestHeader(IDEMPOTENCY_KEY)
            @Pattern(regexp = "[A-Za-z0-9_-]{8,64}", message = "must be 8-64 characters [A-Za-z0-9_-]") String key,
            @Valid @RequestBody RefundRequest request) {
        var result = service.refund(paymentId, key, request.amountMinor());
        var body = RefundResponse.from(result.refund());
        if (result.replayed()) {
            return ResponseEntity.ok().header(REPLAYED_HEADER, "true").body(body);
        }
        return ResponseEntity.status(HttpStatus.CREATED).header(REPLAYED_HEADER, "false").body(body);
    }

    @GetMapping("/{paymentId}/refunds")
    public List<RefundResponse> refunds(@PathVariable long paymentId) {
        return service.listRefunds(paymentId).stream().map(RefundResponse::from).toList();
    }
}
