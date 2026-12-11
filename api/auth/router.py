# api/auth/router.py
import uuid
from fastapi import APIRouter, HTTPException, Response
from sqlalchemy import select
from api.auth.models import UserCreate, UserLogin, UserResponse
from api.auth.utils import hash_password, verify_password, create_access_token
from api.db.models import User, UserRole
from api.db.session import get_session

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserResponse, status_code=201)
async def register(payload: UserCreate):
    if payload.role == UserRole.ADMIN:
        raise HTTPException(status_code=403, detail="Admin accounts cannot be self-registered")
    async with get_session() as session:
        existing = await session.scalar(select(User).where(User.email == payload.email))
        if existing:
            raise HTTPException(status_code=409, detail="Email already registered")
        user = User(
            id=uuid.uuid4(),
            email=payload.email,
            hashed_password=hash_password(payload.password),
            role=payload.role,
            email_verified=False,
        )
        session.add(user)
    return UserResponse(id=str(user.id), email=user.email, role=user.role)


@router.post("/login")
async def login(payload: UserLogin, response: Response):
    async with get_session() as session:
        user = await session.scalar(select(User).where(User.email == payload.email))
        if not user or not verify_password(payload.password, user.hashed_password):
            raise HTTPException(status_code=401, detail="Invalid credentials")
        token = create_access_token(str(user.id), user.role.value)
        response.set_cookie("access_token", token, httponly=True, samesite="lax")
        return {"message": "Login successful", "role": user.role.value}
