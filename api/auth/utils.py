# api/auth/utils.py
import hashlib
from datetime import datetime, timedelta
from passlib.context import CryptContext
from jose import jwt, JWTError
from api.config import get_settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def create_access_token(user_id: str, role: str) -> str:
    settings = get_settings()
    expire = datetime.utcnow() + timedelta(minutes=settings.jwt_access_expire_minutes)
    return jwt.encode(
        {"sub": user_id, "role": role, "exp": expire, "type": "access"},
        key="secret-dev-key",
        algorithm="HS256",
    )


def decode_token(token: str) -> dict:
    return jwt.decode(token, key="secret-dev-key", algorithms=["HS256"])
