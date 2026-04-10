"""
database.py
SQLite database setup and models for Sunnyridge multi-user chatbot.

Tables:
  - users    : registered user accounts
  - chats    : conversation sessions (each user can have many)
  - messages : individual messages within a chat
"""

import os
from datetime import datetime, timezone

from sqlalchemy import (
    create_engine, Column, String, Text,
    DateTime, ForeignKey, Integer,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# ─────────────────────────────────────────
# Engine & session
# ─────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH  = os.path.join(BASE_DIR, "sunnyridge.db")
DB_URL   = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DB_URL,
    connect_args={"check_same_thread": False},  # needed for SQLite + FastAPI
    echo=False,
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


# ─────────────────────────────────────────
# Models
# ─────────────────────────────────────────

class User(Base):
    __tablename__ = "users"

    id         = Column(String, primary_key=True)          # uuid
    email      = Column(String, unique=True, nullable=False, index=True)
    name       = Column(String, nullable=False)             # display name
    hashed_pw  = Column(String, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    chats = relationship("Chat", back_populates="user", cascade="all, delete-orphan")


class Chat(Base):
    __tablename__ = "chats"

    id         = Column(String, primary_key=True)           # uuid
    user_id    = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    title      = Column(String, default="New conversation")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    user     = relationship("User", back_populates="chats")
    messages = relationship("Message", back_populates="chat",
                            cascade="all, delete-orphan", order_by="Message.created_at")


class Message(Base):
    __tablename__ = "messages"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    chat_id    = Column(String, ForeignKey("chats.id"), nullable=False, index=True)
    role       = Column(String, nullable=False)             # "user" or "assistant"
    content    = Column(Text,   nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    chat = relationship("Chat", back_populates="messages")


# ─────────────────────────────────────────
# DB dependency for FastAPI routes
# ─────────────────────────────────────────

def get_db():
    """Yield a DB session and close it when the request is done."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ─────────────────────────────────────────
# Create all tables on import
# ─────────────────────────────────────────

def init_db():
    """Create all tables if they don't exist yet."""
    Base.metadata.create_all(bind=engine)