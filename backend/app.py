"""
app.py
FastAPI backend for the Sunny Ridge Solutions autonomous chatbot.

On startup:
  - Initialises SQLite database (users, chats, messages tables)
  - Loads the embedding model
  - Creates the Pinecone index (if it doesn't exist)
  - Indexes sunnyridge_content.txt into Pinecone (skips if content unchanged)

Endpoints:
  POST /auth/register        — create a new user account
  POST /auth/login           — log in, receive JWT token
  GET  /auth/me              — get current user info (protected)

  GET  /chats                — list all chats for current user (protected)
  POST /chats                — create a new chat (protected)
  GET  /chats/{chat_id}      — get a chat with all its messages (protected)
  PATCH /chats/{chat_id}     — rename a chat (protected)
  DELETE /chats/{chat_id}    — delete a chat (protected)

  POST /chat                 — main chat endpoint (protected)
  POST /reindex              — force re-index of the content file
  GET  /health               — health check
  GET  /maps                 — convenience place search
  GET  /pdf/{filename}       — serve generated PDF
"""

import os
import hashlib
import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Depends, status, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

from agent_pipeline import run_agent
from database import init_db, get_db, User, Chat, Message
from auth import (
    hash_password, verify_password,
    create_access_token, get_current_user,
    new_id,
)

# ─────────────────────────────────────────
# Logging
# ─────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────
# Config (from .env)
# ─────────────────────────────────────────

PINECONE_API_KEY    = os.environ["PINECONE_API_KEY"]
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "sunnyridge-index")
PINECONE_REGION     = os.environ.get("PINECONE_REGION", "us-east-1")
CONTENT_FILE        = os.environ.get("CONTENT_FILE", "my_docs/sunnyridge_content.txt")
SEED_HASH_FILE      = ".seed_hash"
EMBED_DIM           = 768
CHUNK_SIZE          = 800
CHUNK_OVERLAP       = 100
INDEX_VERSION       = "v2-chunk800"

# ─────────────────────────────────────────
# Embedding model + Pinecone
# ─────────────────────────────────────────

log.info("Loading embedding model (all-mpnet-base-v2)…")
embedder = SentenceTransformer("all-mpnet-base-v2")

pc    = Pinecone(api_key=PINECONE_API_KEY)
index = None


# ─────────────────────────────────────────
# Helpers (unchanged from original)
# ─────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start: start + size])
        start += size - overlap
    return chunks


def file_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def ensure_index() -> object:
    import time
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        log.info(f"Creating Pinecone index '{PINECONE_INDEX_NAME}'…")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=PINECONE_REGION),
        )
        log.info("Waiting for index to become ready…")
        for attempt in range(30):
            idx_status = pc.describe_index(PINECONE_INDEX_NAME).status
            if idx_status.get("ready", False):
                log.info(f"Index ready after {(attempt+1)*2}s.")
                break
            time.sleep(2)
        else:
            log.warning("Index may not be fully ready — proceeding anyway.")
    else:
        log.info(f"Pinecone index '{PINECONE_INDEX_NAME}' already exists.")
    return pc.Index(PINECONE_INDEX_NAME)


def seed_index(idx, content_path: str) -> None:
    if not Path(content_path).exists():
        log.warning(f"Content file '{content_path}' not found — skipping indexing.")
        return

    content_hash  = file_hash(content_path)
    combined_hash = f"{INDEX_VERSION}::{content_hash}"

    if Path(SEED_HASH_FILE).exists():
        saved_hash = Path(SEED_HASH_FILE).read_text().strip()
        if saved_hash == combined_hash:
            log.info("Content and index version unchanged — skipping re-indexing.")
            return
        else:
            log.info("Content or index version changed — clearing old vectors…")
            try:
                idx.delete(delete_all=True)
                log.info("Old vectors cleared from Pinecone.")
            except Exception as e:
                log.warning(f"Could not clear old vectors: {e}")

    log.info(f"Indexing '{content_path}' into Pinecone…")
    text   = Path(content_path).read_text(encoding="utf-8")
    chunks = chunk_text(text)
    log.info(f"Generated {len(chunks)} chunks.")

    vectors = []
    for i, chunk in enumerate(chunks):
        vec = embedder.encode(chunk).tolist()
        vectors.append({
            "id":       f"chunk-{i}",
            "values":   vec,
            "metadata": {"text": chunk, "source": content_path, "chunk_id": i},
        })

    batch_size = 100
    for b in range(0, len(vectors), batch_size):
        idx.upsert(vectors=vectors[b: b + batch_size])
        log.info(f"  Upserted batch {b // batch_size + 1} / {-(-len(vectors) // batch_size)}")

    Path(SEED_HASH_FILE).write_text(combined_hash)
    log.info(f"Indexing complete — {len(vectors)} chunks stored.")


def cleanup_old_pdfs() -> None:
    base_dir   = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "generated_reports")
    if not os.path.exists(output_dir):
        return
    deleted = 0
    for fname in os.listdir(output_dir):
        if not fname.endswith(".pdf"):
            continue
        try:
            os.remove(os.path.join(output_dir, fname))
            deleted += 1
        except Exception as e:
            log.warning(f"Could not delete leftover PDF {fname}: {e}")
    if deleted:
        log.info(f"Startup cleanup: deleted {deleted} leftover PDF(s).")


# ─────────────────────────────────────────
# Lifespan
# ─────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global index
    log.info("=== Chatbot API starting up ===")
    init_db()                                          # ← create SQLite tables
    cleanup_old_pdfs()
    index = ensure_index()
    await asyncio.to_thread(seed_index, index, CONTENT_FILE)
    log.info("=== Ready to serve requests ===")
    yield
    log.info("=== Chatbot API shutting down ===")


# ─────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────

app = FastAPI(
    title="Sunny Ridge Solutions — Autonomous Chatbot API",
    description="Multi-user agentic RAG chatbot powered by Gemini, Pinecone, and OpenAI Agents SDK.",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # ⚠ restrict to your frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────

class RegisterRequest(BaseModel):
    email:    EmailStr
    password: str
    name:     str

class LoginRequest(BaseModel):
    email:    EmailStr
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    user_id:      str
    name:         str
    email:        str

class UserResponse(BaseModel):
    user_id: str
    name:    str
    email:   str

class ChatCreate(BaseModel):
    title: str = "New conversation"

class ChatRename(BaseModel):
    title: str

class ChatSummary(BaseModel):
    id:         str
    title:      str
    created_at: str
    updated_at: str
    message_count: int

class MessageOut(BaseModel):
    id:         int
    role:       str
    content:    str
    created_at: str

class ChatDetail(BaseModel):
    id:         str
    title:      str
    created_at: str
    messages:   list[MessageOut]

class ChatRequest(BaseModel):
    message: str
    chat_id: str          # frontend must always pass the active chat_id

class ChatResponse(BaseModel):
    reply:      str
    agent_used: str = "orchestrator"
    chat_id:    str


# ─────────────────────────────────────────
# Auth endpoints
# ─────────────────────────────────────────

@app.post("/auth/register", response_model=TokenResponse, status_code=201)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    """
    Register a new user account.
    Returns a JWT token immediately so the user is logged in right away.
    """
    # Check email not already taken
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    if len(req.password) < 6:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Password must be at least 6 characters.",
        )

    user = User(
        id        = new_id(),
        email     = req.email.lower().strip(),
        name      = req.name.strip(),
        hashed_pw = hash_password(req.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email)
    log.info(f"New user registered: {user.email}")
    return TokenResponse(
        access_token=token,
        user_id=user.id,
        name=user.name,
        email=user.email,
    )


@app.post("/auth/login", response_model=TokenResponse)
def login(req: LoginRequest, db: Session = Depends(get_db)):
    """
    Log in with email + password.
    Returns a JWT token valid for 7 days.
    """
    user = db.query(User).filter(User.email == req.email.lower().strip()).first()

    # Same error for wrong email or wrong password — prevents user enumeration
    if not user or not verify_password(req.password, user.hashed_pw):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )

    token = create_access_token(user.id, user.email)
    log.info(f"User logged in: {user.email}")
    return TokenResponse(
        access_token=token,
        user_id=user.id,
        name=user.name,
        email=user.email,
    )


@app.get("/auth/me", response_model=UserResponse)
def me(current_user: User = Depends(get_current_user)):
    """Return the currently authenticated user's profile."""
    return UserResponse(
        user_id=current_user.id,
        name=current_user.name,
        email=current_user.email,
    )


# ─────────────────────────────────────────
# Chat history endpoints
# ─────────────────────────────────────────

@app.get("/chats", response_model=list[ChatSummary])
def list_chats(
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Return all chats for the current user, newest first."""
    chats = (
        db.query(Chat)
        .filter(Chat.user_id == current_user.id)
        .order_by(Chat.updated_at.desc())
        .all()
    )
    return [
        ChatSummary(
            id=c.id,
            title=c.title,
            created_at=c.created_at.isoformat(),
            updated_at=c.updated_at.isoformat(),
            message_count=len(c.messages),
        )
        for c in chats
    ]


@app.post("/chats", response_model=ChatSummary, status_code=201)
def create_chat(
    req:          ChatCreate = Body(default=ChatCreate()),
    current_user: User       = Depends(get_current_user),
    db:           Session    = Depends(get_db),
):
    """Create a new empty chat for the current user."""
    chat = Chat(
        id      = new_id(),
        user_id = current_user.id,
        title   = req.title,
    )
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return ChatSummary(
        id=chat.id,
        title=chat.title,
        created_at=chat.created_at.isoformat(),
        updated_at=chat.updated_at.isoformat(),
        message_count=0,
    )


@app.get("/chats/{chat_id}", response_model=ChatDetail)
def get_chat(
    chat_id:      str,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Return a chat and all its messages. Only the owner can access it."""
    chat = db.query(Chat).filter(Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    if chat.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied.")

    return ChatDetail(
        id=chat.id,
        title=chat.title,
        created_at=chat.created_at.isoformat(),
        messages=[
            MessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                created_at=m.created_at.isoformat(),
            )
            for m in chat.messages
        ],
    )


@app.patch("/chats/{chat_id}", response_model=ChatSummary)
def rename_chat(
    chat_id:      str,
    req:          ChatRename,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Rename a chat. Only the owner can rename it."""
    chat = db.query(Chat).filter(Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    if chat.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied.")

    chat.title      = req.title.strip() or "New conversation"
    chat.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(chat)
    return ChatSummary(
        id=chat.id,
        title=chat.title,
        created_at=chat.created_at.isoformat(),
        updated_at=chat.updated_at.isoformat(),
        message_count=len(chat.messages),
    )


@app.delete("/chats/{chat_id}", status_code=204)
def delete_chat(
    chat_id:      str,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """Delete a chat and all its messages. Only the owner can delete it."""
    chat = db.query(Chat).filter(Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found.")
    if chat.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied.")

    db.delete(chat)
    db.commit()


# ─────────────────────────────────────────
# Main chat endpoint (protected)
# ─────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(
    request:      ChatRequest,
    current_user: User    = Depends(get_current_user),
    db:           Session = Depends(get_db),
):
    """
    Main chat endpoint — now requires authentication.

    Flow:
      1. Verify the chat belongs to this user
      2. Load prior messages from DB to build history
      3. Save the user message to DB
      4. Run the agent pipeline
      5. Save the assistant reply to DB
      6. Update chat title on first message
      7. Return the reply
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # ── 1. Verify chat ownership ──────────────────────────────────────────────
    chat_obj = db.query(Chat).filter(Chat.id == request.chat_id).first()
    if not chat_obj:
        raise HTTPException(status_code=404, detail="Chat not found.")
    if chat_obj.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied.")

    # ── 2. Build history from DB ──────────────────────────────────────────────
    prior_messages = (
        db.query(Message)
        .filter(Message.chat_id == request.chat_id)
        .order_by(Message.created_at)
        .all()
    )
    history = [{"role": m.role, "content": m.content} for m in prior_messages]

    # ── 3. Save user message ──────────────────────────────────────────────────
    user_msg = Message(
        chat_id = request.chat_id,
        role    = "user",
        content = request.message.strip(),
    )
    db.add(user_msg)
    db.commit()

    # ── 4. Run agent ──────────────────────────────────────────────────────────
    try:
        result     = await run_agent(request.message, history=history)
        reply      = result["reply"]
        agent_used = result["agent_used"]

        # PDF passthrough fix — strip any prose Gemini wraps around the marker
        if "PDF_DOWNLOAD|||" in reply:
            import re as _re
            match = _re.search(r"PDF_DOWNLOAD\|\|\|[\w\-\.]+\.pdf", reply)
            if match:
                reply = match.group(0)

    except Exception as e:
        log.error(f"Agent pipeline error: {e}", exc_info=True)
        # Still save an error message to DB so history is consistent
        error_reply = f"⚠️ Something went wrong: {str(e)}"
        db.add(Message(chat_id=request.chat_id, role="assistant", content=error_reply))
        db.commit()
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")

    # ── 5. Save assistant reply ───────────────────────────────────────────────
    bot_msg = Message(
        chat_id = request.chat_id,
        role    = "assistant",
        content = reply,
    )
    db.add(bot_msg)

    # ── 6. Auto-title on first message ────────────────────────────────────────
    if len(prior_messages) == 0:
        new_title = request.message.strip()[:60]
        if len(request.message.strip()) > 60:
            new_title += "…"
        chat_obj.title = new_title

    chat_obj.updated_at = datetime.now(timezone.utc)
    db.commit()

    # ── 7. Return ─────────────────────────────────────────────────────────────
    return ChatResponse(reply=reply, agent_used=agent_used, chat_id=request.chat_id)


# ─────────────────────────────────────────
# Remaining endpoints (unchanged)
# ─────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "index": PINECONE_INDEX_NAME, "version": "3.0.0"}


@app.post("/reindex")
async def reindex():
    if not index:
        raise HTTPException(status_code=503, detail="Pinecone index not ready.")
    if Path(SEED_HASH_FILE).exists():
        Path(SEED_HASH_FILE).unlink()
        log.info("Seed hash cleared — full re-index triggered.")
    await asyncio.to_thread(seed_index, index, CONTENT_FILE)
    return {"status": "reindexed", "content_file": CONTENT_FILE}


@app.get("/maps")
async def maps_search(
    query:    str = Query(..., description="Search query"),
    location: str = Query("", description="Optional city/area"),
):
    import requests as _requests
    try:
        search_term = f"{query} {location}".strip()
        headers     = {"User-Agent": "AutonomousChatbot/1.0 (contact@sunnyridgesolutions.com)"}
        resp = _requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": search_term, "format": "json", "limit": 7, "addressdetails": 1},
            headers=headers, timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return {"query": query, "location": location, "results": f"No places found for '{search_term}'."}
        lines = [f"Search results for '{search_term}':\n"]
        for i, place in enumerate(data[:7], 1):
            name     = place.get("display_name", "Unknown")
            lat      = place.get("lat", "")
            lon      = place.get("lon", "")
            maps_url = f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}&zoom=16"
            lines.append(f"{i}. {name}\n   📍 Coords: {lat}, {lon}\n   🗺 Map: {maps_url}")
        return {"query": query, "location": location, "results": "\n\n".join(lines)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Maps search failed: {str(e)}")


@app.get("/pdf/{filename}")
async def serve_pdf(filename: str):
    from fastapi.responses import Response
    import re
    if not re.match(r"^[\w\-\.]+\.pdf$", filename):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(base_dir, "generated_reports", filename)
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail=f"PDF not found: {filename}")
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    try:
        os.remove(pdf_path)
        log.info(f"PDF served and deleted: {filename}")
    except Exception as e:
        log.warning(f"Could not delete PDF after serving: {e}")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/debug/env")
async def debug_env():
    gmail_user = os.environ.get("GMAIL_USER", "").strip()
    gmail_pass = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "")
    return {
        "GMAIL_USER":             gmail_user or "❌ NOT SET",
        "GMAIL_APP_PASSWORD_len": f"{len(gmail_pass)} chars {'✅' if len(gmail_pass) == 16 else '❌ must be 16'}",
        "TAVILY_API_KEY":         "✅ SET" if os.environ.get("TAVILY_API_KEY") else "❌ NOT SET",
        "GEMINI_API_KEY":         "✅ SET" if os.environ.get("GEMINI_API_KEY") else "❌ NOT SET",
        "PINECONE_API_KEY":       "✅ SET" if os.environ.get("PINECONE_API_KEY") else "❌ NOT SET",
        "SECRET_KEY":             "✅ SET" if os.environ.get("SECRET_KEY") else "⚠ using default (set in production)",
    }