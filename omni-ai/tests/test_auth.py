from conftest import register_and_login


def test_register_login_me(client):
    h = register_and_login(client, "carol")
    me = client.get("/api/v1/auth/me", headers=h)
    assert me.status_code == 200
    assert me.json()["username"] == "carol"


def test_duplicate_username(client):
    register_and_login(client, "dave")
    r = client.post("/api/v1/auth/register", json={"username": "dave", "password": "password123"})
    assert r.status_code == 409


def test_wrong_password(client):
    register_and_login(client, "erin")
    r = client.post("/api/v1/auth/login", data={"username": "erin", "password": "wrong-password"})
    assert r.status_code == 401


def test_weak_password_rejected(client):
    r = client.post("/api/v1/auth/register", json={"username": "frank", "password": "short"})
    assert r.status_code == 422


def test_bad_token(client):
    r = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not-a-real-token"})
    assert r.status_code == 401


def test_password_is_hashed():
    from app.core.security import hash_password, verify_password

    h = hash_password("secret-pass")
    assert "secret-pass" not in h
    assert verify_password("secret-pass", h)
    assert not verify_password("other", h)
