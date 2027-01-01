"""Data models for agentopt.proxy."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


def http_success(status_code: int) -> bool:
    """A successful provider exchange can still have an unmeasured charge."""
    return 200 <= status_code < 300


@dataclass
class CallRecord:
    """Record of a single intercepted LLM API call."""

    # Attribution (from ContextVars)
    data_id: Optional[str]
    combo_id: Optional[str]
    agent_id: Optional[str]

    # LLM call metrics
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float

    # Full fidelity
    request_url: str
    request_body: Dict[str, Any] = field(default_factory=dict)
    response_body: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""
    cached: bool = False

    # Upstream HTTP status, or 0 on connection failure.
    status_code: int = 200
    # Populated when the upstream call failed (non-2xx, connection error, etc.).
    error: Optional[str] = None
    # Known pre-send failures cannot incur an upstream charge.
    request_not_sent: bool = False

    # Visible assistant text assembled from streaming chunks, in delivery order.
    output_text: Optional[str] = None

    token_details: Dict[str, int] = field(default_factory=dict)
    usage_measured: bool = False
    # A 2xx envelope can report a failed operation with a valid bill.
    provider_failed: bool = False

    @property
    def transport_charge_unknown(self) -> bool:
        return not self.request_not_sent and (
            self.status_code in (0, 408, 504, 524) and not self.usage_measured
        )

    @property
    def usage_unavailable(self) -> bool:
        """A successful response whose token usage the recorder could not measure."""
        return http_success(self.status_code) and not self.usage_measured and self.error is not None
