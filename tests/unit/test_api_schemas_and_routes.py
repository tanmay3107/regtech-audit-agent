import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.schemas import AuditRequest, AuditResponse, ComplianceFinding, HealthResponse
from src.main import app

client = TestClient(app)


def test_audit_request_strips_and_accepts_valid_payload():
    req = AuditRequest(
        query="  Audit liquid capital reserves against FCA Handbook rules.  ",
        max_retries=2,
    )
    assert req.query == "Audit liquid capital reserves against FCA Handbook rules."
    assert req.max_retries == 2


def test_audit_request_rejects_extra_fields_and_type_coercion():
    with pytest.raises(ValidationError):
        AuditRequest(
            query="Audit liquid capital reserves against FCA Handbook rules.",
            unexpected_field="should-fail",
        )

    with pytest.raises(ValidationError):
        # Strict mode rejects string "2" for integer max_retries
        AuditRequest(
            query="Audit liquid capital reserves against FCA Handbook rules.",
            max_retries="2",
        )


def test_audit_response_bounds_validation():
    finding = ComplianceFinding(
        clause_cited="FCA-COND-1.2",
        compliant=True,
        confidence=0.95,
        finding="Reserves meet three-month operating expense threshold.",
    )
    resp = AuditResponse(
        status="completed",
        iterations=1,
        average_confidence=0.95,
        findings=[finding],
    )
    assert resp.findings[0].clause_cited == "FCA-COND-1.2"
    assert 0.0 <= resp.average_confidence <= 1.0

    with pytest.raises(ValidationError):
        AuditResponse(
            status="completed",
            iterations=-1,
            average_confidence=0.95,
            findings=[],
        )


def test_health_endpoint_and_schema():
    res = client.get("/health")
    assert res.status_code == 200
    parsed = HealthResponse(**res.json())
    assert parsed.status == "healthy"
    assert parsed.service == "regtech-audit-api"


def test_audit_endpoint_validation_and_openapi_tags():
    # Invalid short query should return 422 Unprocessable Entity
    bad_res = client.post("/api/v1/audit", json={"query": "short"})
    assert bad_res.status_code == 422

    # Valid query returns strict AuditResponse shape
    good_res = client.post(
        "/api/v1/audit",
        json={"query": "Check operational incident reporting thresholds under FCA rules."},
    )
    assert good_res.status_code == 200
    body = good_res.json()
    assert body["status"] in ("completed", "partial")
    assert "generated_at" in body

    # Verify OpenAPI schema exposes expected tags
    openapi_spec = client.get("/openapi.json").json()
    tag_names = {t["name"] for t in openapi_spec.get("tags", [])}
    assert {"Compliance Audit", "Operations"}.issubset(tag_names)