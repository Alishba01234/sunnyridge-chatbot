"""
auth.py
Authentication utilities for Sunnyridge multi-user chatbot.

Handles:
  - Password hashing and verification (bcrypt via passlib)
  - JWT token creation and verification (python-jose)
  - FastAPI dependency for extracting the current user from a request
"""

import os
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from database import User, get_db

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────

# In production, set SECRET_KEY as an environment variable.
# A strong random string — never commit the real value to git.
SECRET_KEY        = os.environ.get("SECRET_KEY", "change-this-in-production-use-a-long-random-string")
ALGORITHM         = "HS256"
TOKEN_EXPIRE_DAYS = 7          # token stays valid for 7 days

# ─────────────────────────────────────────
# Password hashing
# ─────────────────────────────────────────

_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def _safe_encode(plain: str) -> str:
    """
    bcrypt has a hard 72-byte limit on passwords.
    Newer bcrypt versions raise ValueError if exceeded.
    We encode to UTF-8 bytes, truncate to 72, then decode back so
    passlib receives a plain string — safe with all bcrypt versions.
    """
    encoded = plain.encode("utf-8")
    if len(encoded) > 72:
        encoded = encoded[:72]
    return encoded.decode("utf-8", errors="ignore")


def hash_password(plain: str) -> str:
    """Hash a plain-text password with bcrypt."""
    return _pwd_context.hash(_safe_encode(plain))


def verify_password(plain: str, hashed: str) -> bool:
    """Return True if plain matches the bcrypt hash."""
    return _pwd_context.verify(_safe_encode(plain), hashed)


# ─────────────────────────────────────────
# JWT
# ─────────────────────────────────────────

def create_access_token(user_id: str, email: str) -> str:
    """
    Create a signed JWT containing the user's id and email.
    Expires after TOKEN_EXPIRE_DAYS days.
    """
    expire  = datetime.now(timezone.utc) + timedelta(days=TOKEN_EXPIRE_DAYS)
    payload = {
        "sub":   user_id,       # subject — uniquely identifies the user
        "email": email,
        "exp":   expire,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    """
    Decode and verify a JWT. Returns the payload dict.
    Raises HTTPException 401 if the token is invalid or expired.
    """
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("sub") is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token: missing subject.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return payload
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token is invalid or has expired. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

# ─────────────────────────────────────────
# FastAPI dependency — current user
# ─────────────────────────────────────────

# Tells FastAPI to look for a Bearer token in the Authorization header.
# The tokenUrl is just for OpenAPI docs — our login endpoint is /auth/login.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


def get_current_user(
    token: str     = Depends(oauth2_scheme),
    db:    Session = Depends(get_db),
) -> User:
    """
    FastAPI dependency.
    Extracts the JWT from the Authorization header, verifies it,
    loads the user from the DB, and returns the User ORM object.

    Usage in any protected route:
        @app.post("/chat")
        async def chat(current_user: User = Depends(get_current_user)):
            ...
    """
    payload = decode_token(token)
    user_id = payload.get("sub")

    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


# ─────────────────────────────────────────
# Helper — generate a new UUID
# ─────────────────────────────────────────

def new_id() -> str:
    """Generate a new UUID string for use as a primary key."""
    return str(uuid.uuid4())