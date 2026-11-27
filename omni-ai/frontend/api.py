"""Thin client for the OmniAI backend. The JWT lives in st.session_state (never in the URL or on disk)."""
import os

import requests
import streamlit as st

API_URL = os.getenv("OMNI_API_URL", "http://127.0.0.1:8001").rstrip("/")
BASE = f"{API_URL}/api/v1"


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def _detail(resp: requests.Response) -> str:
    try:
        d = resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text[:300]
    if isinstance(d, list):  # FastAPI validation errors
        return "; ".join(f"{'.'.join(map(str, e.get('loc', [])[1:]))}: {e.get('msg')}" for e in d)
    return str(d)


def call(method: str, path: str, *, stream: bool = False, timeout: int = 90, **kw):
    headers = {}
    if st.session_state.get("token"):
        headers["Authorization"] = f"Bearer {st.session_state['token']}"
    try:
        resp = requests.request(method, f"{BASE}{path}", headers=headers, timeout=timeout, stream=stream, **kw)
    except requests.exceptions.RequestException as exc:
        raise ApiError(0, f"Cannot reach the backend at {API_URL}. Is uvicorn running? ({exc.__class__.__name__})")
    if resp.status_code == 401 and not path.startswith("/auth/login"):
        st.session_state.pop("token", None)
        st.session_state.pop("user", None)
        raise ApiError(401, "Session expired. Please log in again.")
    if not resp.ok:
        raise ApiError(resp.status_code, _detail(resp))
    if stream:
        return resp
    return resp.json() if resp.content else None


def get(path, **kw):
    return call("GET", path, **kw)


def post(path, **kw):
    return call("POST", path, **kw)


def delete(path, **kw):
    return call("DELETE", path, **kw)


def login(username: str, password: str) -> dict:
    return call("POST", "/auth/login", data={"username": username, "password": password})


def register(username: str, password: str) -> dict:
    return call("POST", "/auth/register", json={"username": username, "password": password})
