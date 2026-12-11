# api/auth/utils.py
import os
from datetime import datetime, timedelta
from passlib.context import CryptContext
from jose import jwt

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

_JWT_SECRET = os.environ.get("JWT_SECRET_KEY", "CHANGE-ME-IN-PRODUCTION-USE-A-LONG-RANDOM-SECRET")
_JWT_ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def create_access_token(user_id: str, role: str) -> str:
    from api.config import get_settings
    settings = get_settings()
    expire = datetime.utcnow() + timedelta(minutes=settings.jwt_access_expire_minutes)
    return jwt.encode(
        {"sub": user_id, "role": role, "exp": expire, "type": "access"},
        key=_JWT_SECRET,
        algorithm=_JWT_ALGORITHM,
    )


def decode_token(token: str) -> dict:
    return jwt.decode(token, key=_JWT_SECRET, algorithms=[_JWT_ALGORITHM])
