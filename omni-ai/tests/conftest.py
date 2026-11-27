import os
import sys
import tempfile
from pathlib import Path

# Isolated test environment: temp data dir, temp DB, fake embeddings, no real API calls.
_tmp = tempfile.mkdtemp(prefix="omni_test_")
os.environ.update(
    DATA_DIR=_tmp,
    DATABASE_URL=f"sqlite:///{Path(_tmp, 'test.db').as_posix()}",
    EMBEDDING_PROVIDER="fake",
    GEMINI_API_KEY="test-key",
    JWT_SECRET="test-secret-test-secret-test-secret-0123",
    RATE_LIMIT_PER_MINUTE="100000",
)
os.environ.pop("REDIS_URL", None)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # `with` runs the startup (creates DB tables)
        yield c


def register_and_login(client: TestClient, username: str, password: str = "password123") -> dict:
    client.post("/api/v1/auth/register", json={"username": username, "password": password})
    r = client.post("/api/v1/auth/login", data={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(scope="session")
def alice(client):
    return register_and_login(client, "alice")


@pytest.fixture(scope="session")
def bob(client):
    return register_and_login(client, "bob")
