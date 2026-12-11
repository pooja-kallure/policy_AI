from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_root_endpoint():
    response = client.get("/api/v1/")

    assert response.status_code == 200


def test_chat_endpoint():
    response = client.post(
        "/api/v1/chat",
        json={"question": "What is the leave policy?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "Chat endpoint is working. RAG integration is pending."
    )


def test_chat_invalid_request():
    response = client.post(
        "/api/v1/chat",
        json={"question": "Hi"},
    )

    assert response.status_code == 422


def test_chat_missing_question():
    response = client.post(
        "/api/v1/chat",
        json={},
    )

    assert response.status_code == 422


def test_chat_empty_question():
    response = client.post(
        "/api/v1/chat",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_chat_extra_field():
    response = client.post(
        "/api/v1/chat",
        json={
            "question": "What is the leave policy?",
            "extra": "unexpected",
        },
    )

    assert response.status_code == 422
