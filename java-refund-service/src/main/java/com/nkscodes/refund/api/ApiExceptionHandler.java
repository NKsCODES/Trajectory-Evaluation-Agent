package com.nkscodes.refund.api;

import com.nkscodes.refund.service.Errors;
import jakarta.validation.ConstraintViolationException;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.MissingRequestHeaderException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.method.annotation.HandlerMethodValidationException;

/** Maps errors to RFC 7807 problem responses with stable, testable status codes. */
@RestControllerAdvice
public class ApiExceptionHandler {

    @ExceptionHandler(Errors.NotFound.class)
    ProblemDetail notFound(Errors.NotFound e) {
        return problem(HttpStatus.NOT_FOUND, "Not found", e.getMessage());
    }

    @ExceptionHandler(Errors.RefundExceedsPayment.class)
    ProblemDetail exceeds(Errors.RefundExceedsPayment e) {
        return problem(HttpStatus.UNPROCESSABLE_ENTITY, "Refund exceeds payment", e.getMessage());
    }

    @ExceptionHandler(Errors.IdempotencyKeyReused.class)
    ProblemDetail reused(Errors.IdempotencyKeyReused e) {
        return problem(HttpStatus.UNPROCESSABLE_ENTITY, "Idempotency key reused", e.getMessage());
    }

    /** Last line of defence: the unique constraint caught a duplicate key in a cross-payment race. */
    @ExceptionHandler(DataIntegrityViolationException.class)
    ProblemDetail conflict(DataIntegrityViolationException e) {
        return problem(HttpStatus.CONFLICT, "Conflict", "Request conflicts with an existing refund; retry with the same key");
    }

    @ExceptionHandler({MissingRequestHeaderException.class, MethodArgumentNotValidException.class,
            HandlerMethodValidationException.class, ConstraintViolationException.class})
    ProblemDetail badRequest(Exception e) {
        return problem(HttpStatus.BAD_REQUEST, "Invalid request", e.getMessage());
    }

    private static ProblemDetail problem(HttpStatus status, String title, String detail) {
        ProblemDetail pd = ProblemDetail.forStatusAndDetail(status, detail);
        pd.setTitle(title);
        return pd;
    }
}
