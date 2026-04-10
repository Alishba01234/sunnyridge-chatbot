import { useState, useEffect, useRef, useCallback } from "react";
import "./App.css";

// ─────────────────────────────────────────
// Config
// ─────────────────────────────────────────

const BASE_URL    = "http://localhost:8000";
const TOKEN_KEY   = "sr_token";
const USER_KEY    = "sr_user";

// ─────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────

const genId     = () => Math.random().toString(36).slice(2, 10);
const nowTime   = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const dateLabel = (iso) => {
  const d   = new Date(iso);
  const tod = new Date();
  const yes = new Date(); yes.setDate(tod.getDate() - 1);
  if (d.toDateString() === tod.toDateString()) return "Today";
  if (d.toDateString() === yes.toDateString()) return "Yesterday";
  return d.toLocaleDateString([], { month: "short", day: "numeric" });
};

// Authenticated fetch — attaches Bearer token to every request
async function apiFetch(path, options = {}) {
  const token = localStorage.getItem(TOKEN_KEY);
  const res   = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(options.headers || {}),
    },
  });
  return res;
}

// ─────────────────────────────────────────
// Icons
// ─────────────────────────────────────────

function SunIcon({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="4"/><line x1="12" y1="2" x2="12" y2="5"/>
      <line x1="12" y1="19" x2="12" y2="22"/><line x1="4.22" y1="4.22" x2="6.34" y2="6.34"/>
      <line x1="17.66" y1="17.66" x2="19.78" y2="19.78"/><line x1="2" y1="12" x2="5" y2="12"/>
      <line x1="19" y1="12" x2="22" y2="12"/><line x1="4.22" y1="19.78" x2="6.34" y2="17.66"/>
      <line x1="17.66" y1="6.34" x2="19.78" y2="4.22"/>
    </svg>
  );
}
function PlusIcon()     { return <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>; }
function SendIcon()     { return <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>; }
function TrashIcon()    { return <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/><path d="M9 6V4h6v2"/></svg>; }
function MenuIcon()     { return <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>; }
function CloseIcon()    { return <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>; }
function DownloadIcon() { return <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>; }
function BotIcon()      { return <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="11" width="18" height="10" rx="2"/><path d="M12 11V7"/><circle cx="12" cy="5" r="2"/><line x1="8" y1="15" x2="8" y2="15" strokeWidth="3"/><line x1="12" y1="15" x2="12" y2="15" strokeWidth="3"/><line x1="16" y1="15" x2="16" y2="15" strokeWidth="3"/></svg>; }
function LogoutIcon()   { return <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>; }
function EyeIcon()      { return <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>; }
function EyeOffIcon()   { return <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94"/><path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19"/><line x1="1" y1="1" x2="23" y2="23"/></svg>; }

// ─────────────────────────────────────────
// Typing indicator
// ─────────────────────────────────────────

function TypingDots() {
  return (
    <div className="msg bot typing-msg">
      <div className="avatar bot-avatar"><SunIcon size={14}/></div>
      <div className="bubble bot-bubble typing-bubble">
        <span/><span/><span/>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────
// PDF download card
// ─────────────────────────────────────────

function PdfDownload({ raw }) {
  const filename    = raw.replace("PDF_DOWNLOAD|||", "").trim() || "report.pdf";
  const [busy, setBusy]     = useState(false);
  const [err,  setErr]      = useState("");

  const handleDownload = async () => {
    setBusy(true); setErr("");
    try {
      const res = await apiFetch(`/pdf/${filename}`);
      if (!res.ok) throw new Error(`Server returned ${res.status}`);
      const blob = await res.blob();
      const url  = URL.createObjectURL(blob);
      const a    = document.createElement("a");
      a.href = url; a.download = filename;
      document.body.appendChild(a); a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (e) {
      setErr("Download failed: " + e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="pdf-download-card">
      <div className="pdf-icon">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
          <polyline points="14 2 14 8 20 8"/>
          <line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>
          <polyline points="10 9 9 9 8 9"/>
        </svg>
      </div>
      <div className="pdf-info">
        <span className="pdf-name">{filename}</span>
        <span className="pdf-label">PDF Report · Ready to download</span>
      </div>
      <button className="pdf-download-btn" onClick={handleDownload} disabled={busy}>
        <DownloadIcon/> {busy ? "Downloading…" : "Download"}
      </button>
      {err && <p style={{ color:"#c0392b", fontSize:".78rem", marginTop:"6px", width:"100%" }}>{err}</p>}
    </div>
  );
}

// ─────────────────────────────────────────
// Message text renderer
// ─────────────────────────────────────────

function MsgText({ text }) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\n)/g);
  return (
    <p className="msg-text">
      {parts.map((p, i) => {
        if (p.startsWith("**") && p.endsWith("**")) return <strong key={i}>{p.slice(2,-2)}</strong>;
        if (p.startsWith("`")  && p.endsWith("`"))  return <code key={i} className="inline-code">{p.slice(1,-1)}</code>;
        if (p === "\n") return <br key={i}/>;
        return p;
      })}
    </p>
  );
}

// ─────────────────────────────────────────
// Auth screen — Login / Register
// ─────────────────────────────────────────

function AuthScreen({ onAuth }) {
  const [mode,     setMode]     = useState("login");   // "login" | "register"
  const [name,     setName]     = useState("");
  const [email,    setEmail]    = useState("");
  const [password, setPassword] = useState("");
  const [showPw,   setShowPw]   = useState(false);
  const [loading,  setLoading]  = useState(false);
  const [error,    setError]    = useState("");

  const submit = async (e) => {
    e.preventDefault();
    setError(""); setLoading(true);

    try {
      const path = mode === "login" ? "/auth/login" : "/auth/register";
      const body = mode === "login"
        ? { email, password }
        : { email, password, name };

      const res  = await fetch(`${BASE_URL}${path}`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(body),
      });
      const data = await res.json();

      if (!res.ok) {
        setError(data.detail || "Something went wrong.");
        return;
      }

      // Store token + user info in localStorage
      localStorage.setItem(TOKEN_KEY, data.access_token);
      localStorage.setItem(USER_KEY,  JSON.stringify({
        id:    data.user_id,
        name:  data.name,
        email: data.email,
      }));
      onAuth({ id: data.user_id, name: data.name, email: data.email });

    } catch (err) {
      setError("Network error — is the server running?");
    } finally {
      setLoading(false);
    }
  };

  const switchMode = () => {
    setMode(m => m === "login" ? "register" : "login");
    setError(""); setName(""); setEmail(""); setPassword("");
  };

  return (
    <div className="auth-shell">
      <div className="auth-card">

        {/* Brand */}
        <div className="auth-brand">
          <div className="auth-sun"><SunIcon size={28}/></div>
          <h1 className="auth-title">Sunnyridge</h1>
          <p className="auth-subtitle">Autonomous AI Assistant</p>
        </div>

        {/* Form */}
        <form className="auth-form" onSubmit={submit}>
          <h2 className="auth-heading">
            {mode === "login" ? "Welcome back" : "Create account"}
          </h2>

          {mode === "register" && (
            <div className="auth-field">
              <label className="auth-label">Full name</label>
              <input
                className="auth-input"
                type="text"
                placeholder="Jane Smith"
                value={name}
                onChange={e => setName(e.target.value)}
                required
                autoFocus
              />
            </div>
          )}

          <div className="auth-field">
            <label className="auth-label">Email</label>
            <input
              className="auth-input"
              type="email"
              placeholder="you@example.com"
              value={email}
              onChange={e => setEmail(e.target.value)}
              required
              autoFocus={mode === "login"}
            />
          </div>

          <div className="auth-field">
            <label className="auth-label">Password</label>
            <div className="auth-pw-wrap">
              <input
                className="auth-input"
                type={showPw ? "text" : "password"}
                placeholder={mode === "register" ? "At least 6 characters" : "Your password"}
                value={password}
                onChange={e => setPassword(e.target.value)}
                required
              />
              <button
                type="button"
                className="pw-toggle"
                onClick={() => setShowPw(v => !v)}
                tabIndex={-1}
              >
                {showPw ? <EyeOffIcon/> : <EyeIcon/>}
              </button>
            </div>
          </div>

          {error && <p className="auth-error">{error}</p>}

          <button className="auth-submit" type="submit" disabled={loading}>
            {loading
              ? (mode === "login" ? "Signing in…" : "Creating account…")
              : (mode === "login" ? "Sign in"     : "Create account")}
          </button>
        </form>

        {/* Switch mode */}
        <p className="auth-switch">
          {mode === "login" ? "Don't have an account? " : "Already have an account? "}
          <button className="auth-switch-btn" onClick={switchMode}>
            {mode === "login" ? "Sign up" : "Sign in"}
          </button>
        </p>

      </div>
    </div>
  );
}

// ─────────────────────────────────────────
// Main app (shown after login)
// ─────────────────────────────────────────

export default function App() {
  const [user,          setUser]         = useState(() => {
    try { return JSON.parse(localStorage.getItem(USER_KEY)); } catch { return null; }
  });
  const [chats,         setChats]        = useState([]);
  const [activeChatId,  setActiveChatId] = useState(null);
  const [messages,      setMessages]     = useState([]);   // messages for active chat
  const [input,         setInput]        = useState("");
  const [loading,       setLoading]      = useState(false);
  const [chatsLoading,  setChatsLoading] = useState(false);
  const [sidebarOpen,   setSidebar]      = useState(true);
  const [agentBadge,    setAgentBadge]   = useState("");

  const bottomRef      = useRef(null);
  const textareaRef    = useRef(null);
  const messagesAreaRef = useRef(null);
  const [showScrollBtn, setShowScrollBtn] = useState(false);

  // ─────────────────────────────────────────
  // Auth handlers (defined before useEffects that reference them)
  // ─────────────────────────────────────────

  const handleLogout = useCallback(() => {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
    setUser(null);
    setChats([]);
    setActiveChatId(null);
    setMessages([]);
    setAgentBadge("");
  }, []);

  const handleAuth = (userData) => {
    setUser(userData);
    setChats([]);
    setActiveChatId(null);
    setMessages([]);
  };

  // ─────────────────────────────────────────
  // API helpers (defined before useEffects that reference them)
  // ─────────────────────────────────────────

  const loadChats = useCallback(async () => {
    setChatsLoading(true);
    try {
      const res  = await apiFetch("/chats");
      if (!res.ok) return;
      const data = await res.json();
      setChats(data);
      setActiveChatId(prev => {
        if (!prev && data.length > 0) return data[0].id;
        return prev;
      });
    } catch (e) {
      console.error("Failed to load chats:", e);
    } finally {
      setChatsLoading(false);
    }
  }, []);

  const loadMessages = useCallback(async (chatId) => {
    try {
      const res  = await apiFetch(`/chats/${chatId}`);
      if (!res.ok) return;
      const data = await res.json();
      const uiMessages = data.messages.map(m => ({
        id:   m.id,
        role: m.role,
        text: m.content,
        time: new Date(m.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      }));
      setMessages(uiMessages);
    } catch (e) {
      console.error("Failed to load messages:", e);
    }
  }, []);

  // ── Verify token on mount, then load chats ──────────────────────────────
  useEffect(() => {
    if (!user) return;
    const token = localStorage.getItem(TOKEN_KEY);
    if (!token) { handleLogout(); return; }
    apiFetch("/auth/me")
      .then(res => {
        if (!res.ok) handleLogout();
        else         loadChats();
      })
      .catch(() => handleLogout());
  }, [user?.id, handleLogout, loadChats]);

  // ── Load messages when active chat changes ──────────────────────────────
  useEffect(() => {
    if (!activeChatId) { setMessages([]); return; }
    loadMessages(activeChatId);
  }, [activeChatId, loadMessages]);

  // ── Scroll to bottom on new message ────────────────────────────────────
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // ── Auto-resize textarea ────────────────────────────────────────────────
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  }, [input]);

  // ── Show scroll-to-bottom button when user scrolls up ──────────────────
  useEffect(() => {
    const el = messagesAreaRef.current;
    if (!el) return;
    const onScroll = () => {
      const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
      setShowScrollBtn(distFromBottom > 120);
    };
    el.addEventListener("scroll", onScroll);
    return () => el.removeEventListener("scroll", onScroll);
  }, [messages]);

  const scrollToBottom = () => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  // ─────────────────────────────────────────
  // Chat actions
  // ─────────────────────────────────────────

  const newChat = useCallback(async () => {
    try {
      const res  = await apiFetch("/chats", { method: "POST", body: JSON.stringify({ title: "New conversation" }) });
      if (!res.ok) return;
      const chat = await res.json();
      setChats(prev => [chat, ...prev]);
      setActiveChatId(chat.id);
      setMessages([]);
      setInput("");
      setAgentBadge("");
    } catch (e) {
      console.error("Failed to create chat:", e);
    }
  }, []);

  const deleteChat = useCallback(async (id, e) => {
    e.stopPropagation();
    try {
      await apiFetch(`/chats/${id}`, { method: "DELETE" });
      setChats(prev => {
        const next = prev.filter(c => c.id !== id);
        if (activeChatId === id) {
          setActiveChatId(next[0]?.id || null);
          setMessages([]);
        }
        return next;
      });
    } catch (e) {
      console.error("Failed to delete chat:", e);
    }
  }, [activeChatId]);

  const send = useCallback(async () => {
    const text = input.trim();
    if (!text || loading) return;

    // Create a new chat automatically if none is active
    let chatId = activeChatId;
    if (!chatId) {
      try {
        const res  = await apiFetch("/chats", { method: "POST", body: JSON.stringify({ title: text.slice(0, 60) }) });
        if (!res.ok) return;
        const chat = await res.json();
        setChats(prev => [chat, ...prev]);
        setActiveChatId(chat.id);
        chatId = chat.id;
      } catch (e) {
        console.error("Failed to create chat:", e);
        return;
      }
    }

    // Optimistically add user message to UI
    const userMsg = { id: genId(), role: "user", text, time: nowTime() };
    setMessages(prev => [...prev, userMsg]);
    setInput("");
    setLoading(true);
    setAgentBadge("");

    try {
      const res = await apiFetch("/chat", {
        method: "POST",
        body:   JSON.stringify({ message: text, chat_id: chatId }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error ${res.status}`);
      }

      const data   = await res.json();
      const botMsg = { id: genId(), role: "assistant", text: data.reply, time: nowTime() };
      setMessages(prev => [...prev, botMsg]);
      setAgentBadge(data.agent_used || "");

      // Update chat title in sidebar if it was just auto-set (first message)
      setChats(prev => prev.map(c =>
        c.id === chatId
          ? { ...c, title: text.slice(0, 60) + (text.length > 60 ? "…" : ""), updated_at: new Date().toISOString() }
          : c
      ));

    } catch (err) {
      setMessages(prev => [...prev, {
        id: genId(), role: "assistant",
        text: `⚠️ Request failed: ${err.message}`,
        time: nowTime(), isError: true,
      }]);
    } finally {
      setLoading(false);
    }
  }, [input, loading, activeChatId]);

  const handleKey = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  };

  // ─────────────────────────────────────────
  // Render helpers
  // ─────────────────────────────────────────

  // Group chats by date for sidebar
  const grouped = chats.reduce((acc, c) => {
    const label = dateLabel(c.updated_at || c.created_at);
    if (!acc[label]) acc[label] = [];
    acc[label].push(c);
    return acc;
  }, {});

  const AGENT_COLORS = {
    RAGAgent:     { bg: "#e8f4e8", color: "#2d7a2d", label: "Knowledge Base" },
    TaskAgent:    { bg: "#e8f0fb", color: "#2a5db0", label: "Task Executor"  },
    Orchestrator: { bg: "#fdf3e3", color: "#8a6000", label: "Orchestrator"   },
  };
  const badge = AGENT_COLORS[agentBadge];

  // ─────────────────────────────────────────
  // Show auth screen if not logged in
  // ─────────────────────────────────────────

  if (!user) return <AuthScreen onAuth={handleAuth}/>;

  // ─────────────────────────────────────────
  // Main chat UI
  // ─────────────────────────────────────────

  return (
    <div className={`app-shell ${sidebarOpen ? "sidebar-open" : "sidebar-closed"}`}>

      {/* ── Sidebar ── */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="sidebar-brand">
            <SunIcon size={20}/>
            <span>Sunnyridge</span>
          </div>
          <button className="icon-btn close-sidebar" onClick={() => setSidebar(false)}>
            <CloseIcon/>
          </button>
        </div>

        <button className="new-chat-btn" onClick={newChat}>
          <PlusIcon/> New conversation
        </button>

        <div className="chat-list">
          {chatsLoading && <p className="no-chats">Loading…</p>}
          {!chatsLoading && chats.length === 0 && (
            <p className="no-chats">No conversations yet.</p>
          )}
          {Object.entries(grouped).map(([label, group]) => (
            <div key={label} className="chat-group">
              <span className="group-label">{label}</span>
              {group.map(c => (
                <button
                  key={c.id}
                  className={`chat-item ${c.id === activeChatId ? "active" : ""}`}
                  onClick={() => { setActiveChatId(c.id); setAgentBadge(""); }}
                >
                  <span className="chat-item-title">{c.title}</span>
                  <span className="chat-item-count">
                    {c.message_count > 0 ? Math.ceil(c.message_count / 2) : ""}
                  </span>
                  <button className="delete-btn" onClick={(e) => deleteChat(c.id, e)} title="Delete">
                    <TrashIcon/>
                  </button>
                </button>
              ))}
            </div>
          ))}
        </div>

        {/* User info + logout */}
        <div className="sidebar-footer">
          <div className="sidebar-user">
            <div className="sidebar-user-avatar">
              {user.name?.charAt(0).toUpperCase() || "U"}
            </div>
            <div className="sidebar-user-info">
              <span className="sidebar-user-name">{user.name}</span>
              <span className="sidebar-user-email">{user.email}</span>
            </div>
            <button className="logout-btn" onClick={handleLogout} title="Sign out">
              <LogoutIcon/>
            </button>
          </div>
          <div className="sidebar-footer-badge">
            <BotIcon/> Autonomous AI Assistant
          </div>
        </div>
      </aside>

      {/* ── Main area ── */}
      <main className="chat-main">

        {/* Topbar */}
        <header className="topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button className="icon-btn" onClick={() => setSidebar(true)}>
                <MenuIcon/>
              </button>
            )}
            <div className="topbar-title">
              <SunIcon size={16}/>
              <span>Sunnyridge Assistant</span>
            </div>
          </div>
          <div className="topbar-right">
            {badge && (
              <span className="agent-badge" style={{ background: badge.bg, color: badge.color }}>
                {badge.label}
              </span>
            )}
            <div className="status-dot-wrap">
              <span className="status-dot"/>
              <span className="status-text">Online</span>
            </div>
          </div>
        </header>

        {/* Messages */}
        <div className="messages-area" ref={messagesAreaRef}>
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-sun"><SunIcon size={38}/></div>
              <h2 className="welcome-title">How can I help you today?</h2>
              <p className="welcome-sub">
                Ask about our services, pricing, or let me handle tasks like emails,
                web search, flight booking, and more — all autonomously.
              </p>
              <div className="suggestion-grid">
                {[
                  "What services does Sunnyridge offer?",
                  "What is your pricing model?",
                  "Check the weather in New York",
                  "Search for latest healthcare billing news",
                ].map(s => (
                  <button key={s} className="suggestion-chip"
                    onClick={() => { setInput(s); textareaRef.current?.focus(); }}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages-list">
              {messages.map((m) => (
                <div key={m.id} className={`msg ${m.role} ${m.isError ? "error-msg" : ""}`}>
                  <div className={`avatar ${m.role === "user" ? "user-avatar" : "bot-avatar"}`}>
                    {m.role === "user"
                      ? (user.name?.charAt(0).toUpperCase() || "U")
                      : <SunIcon size={14}/>}
                  </div>
                  <div className={`bubble ${m.role === "user" ? "user-bubble" : "bot-bubble"}`}>
                    {m.role === "assistant" && m.text.startsWith("PDF_DOWNLOAD|||") ? (
                      <>
                        <p className="msg-text" style={{ marginBottom: "10px" }}>
                          ✅ Your PDF report has been generated successfully!
                        </p>
                        <PdfDownload raw={m.text}/>
                      </>
                    ) : (
                      <MsgText text={m.text}/>
                    )}
                    <span className="msg-time">{m.time}</span>
                  </div>
                </div>
              ))}
              {loading && <TypingDots/>}
              <div ref={bottomRef}/>
            </div>
          )}
        </div>

        {/* Scroll to bottom button */}
        {showScrollBtn && (
          <button className="scroll-to-bottom" onClick={scrollToBottom} title="Scroll to bottom">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="6 9 12 15 18 9"/>
            </svg>
          </button>
        )}

        {/* Input */}
        <div className="input-area">
          <div className="input-box">
            <textarea
              ref={textareaRef}
              className="chat-input"
              placeholder="Ask anything or give a command…"
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={handleKey}
              rows={1}
              disabled={loading}
            />
            <button
              className={`send-btn ${input.trim() && !loading ? "active" : ""}`}
              onClick={send}
              disabled={!input.trim() || loading}
            >
              <SendIcon/>
            </button>
          </div>
          <p className="input-hint">Press Enter to send · Shift+Enter for new line</p>
        </div>

      </main>
    </div>
  );
}