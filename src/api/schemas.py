from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class AuditRequest(StrictBaseModel):
    query: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Regulatory compliance audit question or policy check.",
        examples=["Audit liquid capital reserves against FCA Handbook threshold conditions."],
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum LangGraph re-retrieval loops when confidence is low.",
    )

    @field_validator("query")
    @classmethod
    def strip_and_validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Audit query must not be blank.")
        return cleaned


class ComplianceFinding(StrictBaseModel):
    clause_cited: str = Field(..., min_length=1, description="Referenced regulatory rule or clause ID.")
    compliant: bool = Field(..., description="Whether the audited statement satisfies the rule.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Verifier confidence score.")
    finding: str = Field(..., min_length=1, description="Concise compliance assessment.")


class AuditResponse(StrictBaseModel):
    status: Literal["completed", "partial"] = Field(..., description="Execution status of the audit graph.")
    iterations: int = Field(..., ge=0, description="Total LangGraph state transitions executed.")
    average_confidence: float = Field(..., ge=0.0, le=1.0, description="Mean confidence across findings.")
    findings: list[ComplianceFinding] = Field(default_factory=list, description="Structured audit findings.")
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the audit report was produced.",
    )


class HealthResponse(StrictBaseModel):
    status: Literal["healthy"] = Field(default="healthy")
    service: str = Field(default="regtech-audit-api")
    version: str = Field(default="1.0.0")