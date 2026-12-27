import os
import secrets
import threading
import time
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

DB_PATH = os.environ.get("HEALTH_DB_PATH", "telemetry_audit.db")
MODEL_PATH = os.environ.get("HEALTH_MODEL_PATH", "hybrid_model.joblib")
DEFAULT_DEVICE_ID = os.environ.get("HEALTH_DEFAULT_DEVICE", "DEV_ESP32_NODE_03")

# Two roles: edge devices may only write telemetry, caregivers may only read it.
DEVICE_TOKEN_ENV = "HEALTH_DEVICE_TOKEN"
CAREGIVER_TOKEN_ENV = "HEALTH_CAREGIVER_TOKEN"

_bearer = HTTPBearer(auto_error=False)
_PORTAL_SESSION_TTL_SECONDS = 8 * 60 * 60
_portal_sessions: dict[str, float] = {}
_portal_sessions_lock = threading.Lock()


def create_portal_session() -> tuple[str, int]:
    """Create an in-memory session for a successfully authenticated portal login."""
    now = time.time()
    token = secrets.token_urlsafe(32)
    with _portal_sessions_lock:
        expired = [key for key, expiry in _portal_sessions.items() if expiry <= now]
        for key in expired:
            del _portal_sessions[key]
        _portal_sessions[token] = now + _PORTAL_SESSION_TTL_SECONDS
    return token, _PORTAL_SESSION_TTL_SECONDS


def revoke_portal_session(token: Optional[str]) -> None:
    if token:
        with _portal_sessions_lock:
            _portal_sessions.pop(token, None)


def _is_valid_portal_session(token: Optional[str]) -> bool:
    if not token:
        return False
    now = time.time()
    with _portal_sessions_lock:
        expiry = _portal_sessions.get(token)
        if expiry is None:
            return False
        if expiry <= now:
            del _portal_sessions[token]
            return False
        return True


def _token_from_env(env_name: str) -> str:
    token = os.environ.get(env_name)
    if not token:
        raise RuntimeError(f"Environment variable {env_name} is not set")
    return token


def check_tokens_configured() -> None:
    """Fail fast at startup instead of accepting requests with no secret configured."""
    _token_from_env(DEVICE_TOKEN_ENV)
    _token_from_env(CAREGIVER_TOKEN_ENV)


def _verify(creds: Optional[HTTPAuthorizationCredentials], env_name: str) -> None:
    expected = _token_from_env(env_name)
    if (
        creds is None
        or creds.scheme.lower() != "bearer"
        or not secrets.compare_digest(creds.credentials.encode(), expected.encode())
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_device_token(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)) -> None:
    _verify(creds, DEVICE_TOKEN_ENV)


def require_caregiver_token(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> None:
    if creds is not None:
        _verify(creds, CAREGIVER_TOKEN_ENV)
    elif not _is_valid_portal_session(request.cookies.get("healthsync_session")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing caregiver session",
            headers={"WWW-Authenticate": "Bearer"},
        )
