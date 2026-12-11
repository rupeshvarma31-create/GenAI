# api/tests/test_auth.py
import pytest

@pytest.mark.asyncio
async def test_register_public_user(client):
    resp = await client.post("/auth/register", json={
        "email": "user@example.com",
        "password": "securepass123",
        "role": "public",
    })
    assert resp.status_code == 201
    assert resp.json()["role"] == "public"

@pytest.mark.asyncio
async def test_register_duplicate_email_fails(client):
    payload = {"email": "dup@example.com", "password": "pass123", "role": "public"}
    await client.post("/auth/register", json=payload)
    resp = await client.post("/auth/register", json=payload)
    assert resp.status_code == 409

@pytest.mark.asyncio
async def test_login_returns_access_token_cookie(client):
    await client.post("/auth/register", json={
        "email": "login@example.com", "password": "mypassword", "role": "public"
    })
    resp = await client.post("/auth/login", json={
        "email": "login@example.com", "password": "mypassword"
    })
    assert resp.status_code == 200
    assert "access_token" in resp.cookies

@pytest.mark.asyncio
async def test_login_wrong_password_returns_401(client):
    await client.post("/auth/register", json={
        "email": "wrong@example.com", "password": "correct", "role": "public"
    })
    resp = await client.post("/auth/login", json={
        "email": "wrong@example.com", "password": "incorrect"
    })
    assert resp.status_code == 401
