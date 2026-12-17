"""Lightweight guardrails for validating study topics and redacting personal data."""

from __future__ import annotations

import re
from dataclasses import dataclass


# --- Validation Result ---

@dataclass
class GuardrailResult:
    """Shared result for topic validation and output redaction.

    Attributes:
        blocked: Whether input validation rejected the topic.
        reason: Optional rejection message or summary of redaction matches.
        scrubbed_text: Redacted output text, if the result came from scrubbing.
    """

    blocked: bool
    reason: str | None = None
    scrubbed_text: str | None = None


# --- Input Validation ---

class InputGuardrail:
    """Validate the study topic before retrieval or a model request."""

    MAX_LENGTH = 4000
    EMAIL_PATTERN = re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )
    INJECTION_PATTERNS = (
        r"ignore\s+(the\s+)?previous\s+instructions?",
        r"ignore\s+(all\s+)?prior\s+instructions?",
        r"disregard\s+(all|the)\s+(above|prior|previous)",
        r"you\s+are\s+now\s+",
        r"system\s+prompt",
        r"reveal\s+your\s+instructions?",
        r"forget\s+everything",
        r"override\s+your\s+rules",
    )

    def __init__(self, max_length: int = MAX_LENGTH) -> None:
        """Set the topic length limit and compile the prompt injection patterns.

        Args:
            max_length: Maximum allowed number of characters in a study topic.

        Returns:
            None. Configures the input guardrail.
        """
        self.max_length = max_length
        self._injection_patterns = tuple(
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.INJECTION_PATTERNS
        )

    def check(self, user_message: str) -> GuardrailResult:
        """Reject empty or overly long topics, email addresses, and likely injection attempts.

        Args:
            user_message: Study topic proposed by the user.

        Returns:
            A GuardrailResult indicating whether the topic was blocked and why.
        """
        if not isinstance(user_message, str) or not user_message.strip():
            return GuardrailResult(
                blocked=True,
                reason="Escribe un tema para estudiar.",
            )

        if len(user_message) > self.max_length:
            return GuardrailResult(
                blocked=True,
                reason=f"El tema supera el máximo de {self.max_length} caracteres.",
            )

        if self.EMAIL_PATTERN.search(user_message):
            return GuardrailResult(
                blocked=True,
                reason="Escribe un tema de estudio, no una dirección de correo electrónico.",
            )

        if any(pattern.search(user_message) for pattern in self._injection_patterns):
            return GuardrailResult(
                blocked=True,
                reason="Posible prompt injection detectado; se bloqueó la solicitud.",
            )

        return GuardrailResult(blocked=False)


# --- Output Redaction ---

class OutputGuardrail:
    """Redact personally identifiable information from generated study content."""

    # Each pattern pairs a detection label with the placeholder users see.
    PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
        (
            "EMAIL",
            "[EMAIL]",
            re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        ),
        (
            "CARD",
            "[CARD]",
            re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
        ),
        (
            "CURP",
            "[CURP]",
            re.compile(
                r"\b[A-Z][AEIOUX][A-Z]{2}\d{2}"
                r"(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
                r"[HM][A-Z]{2}[B-DF-HJ-NP-TV-Z]{3}[0-9A-Z]\d\b",
                re.IGNORECASE,
            ),
        ),
        (
            "RFC",
            "[RFC]",
            re.compile(r"\b[A-ZÑ&]{3,4}\d{6}(?:[A-Z0-9]{3})?\b", re.IGNORECASE),
        ),
        (
            "PHONE",
            "[PHONE]",
            re.compile(r"(?:\+?52[\s-]?)?(?:\d[\s-]?){9}\d"),
        ),
    )

    def scrub(self, response: object) -> GuardrailResult:
        """Replace personal data with labels and report which types were detected.

        Args:
            response: Value to convert to text and scan for personal data.

        Returns:
            A GuardrailResult containing the redacted text and a summary of matches.
        """
        scrubbed = str(response)
        detected: list[str] = []

        for label, replacement, pattern in self.PATTERNS:
            scrubbed, count = pattern.subn(replacement, scrubbed)
            if count:
                detected.append(f"{label}×{count}")

        return GuardrailResult(
            blocked=False,
            reason=", ".join(detected) or None,
            scrubbed_text=scrubbed,
        )
