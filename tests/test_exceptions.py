
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.exceptions import (
    ResourceNotFoundError,
    ExternalServiceError,
)
from src.core.exception_handlers import register_exception_handlers

app = FastAPI()
register_exception_handlers(app)


@app.get("/test-404")
async def route_404():
    raise ResourceNotFoundError("Policy document not found")


@app.get("/test-503")
async def route_503():
    raise ExternalServiceError("Document storage unavailable")


def test_resource_not_found_handler():
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/test-404")

    assert response.status_code == 404
    assert response.json()["success"] is False
    assert response.json()["error"]["code"] == "RESOURCE_NOT_FOUND"


def test_external_service_handler():
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get("/test-503")

    assert response.status_code == 503
    assert response.json()["success"] is False
    assert response.json()["error"]["code"] == "EXTERNAL_SERVICE_ERROR"
