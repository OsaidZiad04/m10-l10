import os
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer
from jose import JWTError, jwt


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)


def _jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET")
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="JWT_SECRET is not configured",
        )
    return secret


def _jwt_algorithm() -> str:
    return os.getenv("JWT_ALGORITHM", "HS256")


def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> str:
    """Verify the X-API-Key header for service-to-service callers."""
    valid_key = os.getenv("API_KEY_VALID")

    if not api_key or not valid_key or api_key != valid_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
        )

    return api_key


def verify_jwt(token: Optional[str] = Depends(oauth2_scheme)) -> dict:
    """Verify a JWT bearer token and return its decoded payload."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = jwt.decode(
            token,
            _jwt_secret(),
            algorithms=[_jwt_algorithm()],
        )
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return payload


def create_access_token(subject: str, expires_minutes: int = 60) -> str:
    """Create a signed JWT access token with an expiry claim."""
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=expires_minutes)

    payload = {
        "sub": subject,
        "exp": expires_at,
    }

    return jwt.encode(
        payload,
        _jwt_secret(),
        algorithm=_jwt_algorithm(),
    )


async def require_api_key_or_jwt(
    api_key: Optional[str] = Security(api_key_header),
    token: Optional[str] = Depends(oauth2_scheme),
) -> dict:
    """Allow either a valid API key or a valid JWT."""
    valid_key = os.getenv("API_KEY_VALID")

    if api_key and valid_key and api_key == valid_key:
        return {"auth_type": "api_key"}

    if token:
        payload = verify_jwt(token)
        return {"auth_type": "jwt", "payload": payload}

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid credentials",
    )


async def require_admin_jwt(
    api_key: Optional[str] = Security(api_key_header),
    token: Optional[str] = Depends(oauth2_scheme),
) -> dict:
    """Require JWT specifically for admin endpoints."""
    valid_key = os.getenv("API_KEY_VALID")

    if token:
        return verify_jwt(token)

    if api_key and valid_key and api_key == valid_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="JWT bearer token required for admin endpoint",
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )