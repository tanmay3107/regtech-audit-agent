from fastapi import FastAPI, status
from src.api.schemas import AuditRequest, AuditResponse, HealthResponse
from src.middleware.logging_middleware import TelemetryLoggingMiddleware, setup_json_logging

setup_json_logging()

OPENAPI_TAGS = [
    {
        "name": "Compliance Audit",
        "description": "Multi-agent LangGraph verification against UK FCA regulatory clauses.",
    },
    {
        "name": "Operations",
        "description": "Service health probes and runtime telemetry endpoints.",
    },
]

app = FastAPI(
    title="RegTech Audit Agent API",
    version="1.0.0",
    description="REST API for automated FCA compliance verification with hybrid retrieval.",
    openapi_tags=OPENAPI_TAGS,
)

app.add_middleware(TelemetryLoggingMiddleware)


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    tags=["Operations"],
    summary="Service health check",
)
async def health_check() -> HealthResponse:
    return HealthResponse()


@app.post(
    "/api/v1/audit",
    response_model=AuditResponse,
    status_code=status.HTTP_200_OK,
    tags=["Compliance Audit"],
    summary="Run regulatory compliance audit",
)
async def run_audit(payload: AuditRequest) -> AuditResponse:
    # Wire `payload.query` and `payload.max_retries` into your compiled LangGraph workflow
    return AuditResponse(
        status="completed",
        iterations=1,
        average_confidence=0.92,
        findings=[],
    )