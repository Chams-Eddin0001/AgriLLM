"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Edit3,
  ExternalLink,
  FileText,
  Globe,
  ImagePlus,
  Menu,
  Mic,
  MicOff,
  Moon,
  Paperclip,
  Pin,
  Plus,
  Printer,
  RefreshCw,
  Search,
  Send,
  Settings,
  Square,
  Sun,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  TrendingUp,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import Link from "next/link";
import { DiagnosisCard } from "./DiagnosisCard";
import { MarkdownRenderer } from "./MarkdownRenderer";
import { apiFetch, setCsrfToken } from "@/lib/api";
import { t } from "@/lib/i18n";
import type { ChatMessage, Conversation, MemoryProposal, ReasoningStep, UILang, UserProfile } from "@/lib/types";

const EXAMPLE_PROMPTS: Record<UILang, string[]> = {
  ar: [
    "ما هي أعراض مرض عين الطاووس في الزيتون وكيف أتعامل معه؟",
    "متى وكيف أسقي الطماطم في الصيف بولاية القيروان؟",
    "ما هي أسباب اصفرار أوراق القوارص؟",
  ],
  fr: [
    "Quels sont les symptômes de l'œil de paon sur l'olivier ?",
    "Comment gérer l'irrigation de la tomate en été à Kairouan ?",
    "Pourquoi les feuilles d'agrumes jaunissent-elles ?",
  ],
  en: [
    "What are the symptoms of olive peacock spot and how to manage it?",
    "How should I schedule summer irrigation for tomatoes in Tunisia?",
    "What causes yellowing leaves in citrus trees?",
  ],
};

export function ChatApp() {
  const [lang, setLang] = useState<UILang>("ar");
  const [dark, setDark] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [editingIdx, setEditingIdx] = useState<number | null>(null);
  const [editingText, setEditingText] = useState("");
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameText, setRenameText] = useState("");
  const [openReasoning, setOpenReasoning] = useState<Record<string, boolean>>({});
  const [user, setUser] = useState<UserProfile | null>(null);
  const [feedbackMap, setFeedbackMap] = useState<Record<string, number>>({});
  const [attachedDocs, setAttachedDocs] = useState<{ id: string; filename: string; kind: string }[]>([]);
  const [pendingFiles, setPendingFiles] = useState<{ id: string; file: File }[]>([]);
  const [pendingPhotos, setPendingPhotos] = useState<{ id: string; file: File; previewUrl: string }[]>([]);
  const [uploading, setUploading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [useBrowserSpeech, setUseBrowserSpeech] = useState(false);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [webResearch, setWebResearch] = useState(false);
  const [deepResearch, setDeepResearch] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const photoInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const isRtl = lang === "ar";

  useEffect(() => {
    const savedTheme = localStorage.getItem("agrillm_theme");
    if (savedTheme === "dark") {
      setDark(true);
      document.documentElement.classList.add("dark");
    }
    const savedLang = localStorage.getItem("agrillm_lang") as UILang | null;
    if (savedLang && ["ar", "fr", "en"].includes(savedLang)) {
      setLang(savedLang);
    }
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = isRtl ? "rtl" : "ltr";
    localStorage.setItem("agrillm_lang", lang);
  }, [lang, isRtl]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("agrillm_theme", dark ? "dark" : "light");
  }, [dark]);

  const loadConversations = async (q: string) => {
    const url = q.trim()
      ? `/api/conversations?q=${encodeURIComponent(q.trim())}`
      : "/api/conversations";
    const res = await apiFetch(url);
    if (res.ok) {
      const data = await res.json();
      setConversations(data.conversations || []);
    }
  };

  useEffect(() => {
    apiFetch("/api/auth/me")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.user) setUser(d.user);
        if (d?.csrf_token) setCsrfToken(d.csrf_token);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const timer = setTimeout(() => {
      loadConversations(searchQuery);
    }, 150);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streaming]);

  const selectConversation = async (id: string) => {
    setActiveConvId(id);
    setSidebarOpen(false);
    const res = await apiFetch(`/api/conversations/${id}`);
    if (res.ok) {
      const data = await res.json();
      setMessages(data.messages || []);
    }
    const docsRes = await apiFetch(`/api/documents?conversation_id=${encodeURIComponent(id)}`);
    if (docsRes.ok) {
      const d = await docsRes.json();
      setAttachedDocs(
        (d.documents || []).map((doc: { id: string; filename: string; mime_type: string }) => ({
          id: doc.id,
          filename: doc.filename,
          kind: doc.mime_type,
        }))
      );
    }
  };

  const stageFile = (file: File) => {
    setPendingFiles((p) => [...p, { id: `pf-${Date.now()}-${Math.random()}`, file }]);
  };

  const stagePhoto = (file: File) => {
    const previewUrl = URL.createObjectURL(file);
    setPendingPhotos((p) => [...p, { id: `pp-${Date.now()}-${Math.random()}`, file, previewUrl }]);
  };

  const removePendingFile = (id: string) => {
    setPendingFiles((p) => p.filter((f) => f.id !== id));
  };

  const removePendingPhoto = (id: string) => {
    setPendingPhotos((p) => {
      const target = p.find((x) => x.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return p.filter((x) => x.id !== id);
    });
  };

  const uploadOneFile = async (file: File): Promise<boolean> => {
    const fd = new FormData();
    fd.append("file", file);
    if (activeConvId) fd.append("conversation_id", activeConvId);
    const res = await apiFetch("/api/uploads/file", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "File upload failed");
      return false;
    }
    setAttachedDocs((p) => [...p, { id: data.document_id, filename: data.filename, kind: data.kind }]);
    return true;
  };

  const uploadOnePhoto = async (file: File, caption: string) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("lang", lang);
    if (activeConvId) fd.append("conversation_id", activeConvId);
    const res = await apiFetch("/api/uploads/photo", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "Photo diagnosis failed");
      return;
    }
    const userMsg: ChatMessage = {
      id: `u-photo-${Date.now()}-${Math.random()}`,
      role: "user",
      content: caption ? `📷 ${file.name}\n${caption}` : `📷 ${file.name || "Plant photo"}`,
    };
    const diagMsg: ChatMessage = {
      id: `a-diag-${Date.now()}-${Math.random()}`,
      role: "assistant",
      content: data.diagnosis?.likely_disease
        ? `**${data.diagnosis.likely_disease}** (${Math.round((data.diagnosis.confidence || 0) * 100)}%)`
        : data.diagnosis?.disclaimer || "Photo analyzed.",
      metadata: { diagnosis: data.diagnosis, attachment_id: data.attachment_id },
    };
    setMessages((prev) => [...prev, userMsg, diagMsg]);
  };

  const removeAttachedDoc = async (docId: string) => {
    await apiFetch(`/api/documents/${docId}`, { method: "DELETE" });
    setAttachedDocs((p) => p.filter((d) => d.id !== docId));
  };

  const toggleReadAloud = (msgId: string, text: string) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    if (speakingId === msgId) {
      window.speechSynthesis.cancel();
      setSpeakingId(null);
      return;
    }
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = lang === "ar" ? "ar-TN" : lang === "fr" ? "fr-FR" : "en-US";
    utter.onend = () => setSpeakingId(null);
    utter.onerror = () => setSpeakingId(null);
    setSpeakingId(msgId);
    window.speechSynthesis.speak(utter);
  };

  const toggleMic = async () => {
    if (recording) {
      mediaRecorderRef.current?.stop();
      setRecording(false);
      return;
    }
    if (useBrowserSpeech) {
      const win = window as unknown as {
        SpeechRecognition?: new () => {
          lang: string;
          interimResults: boolean;
          onresult: (ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
          onerror: () => void;
          onend: () => void;
          start: () => void;
        };
        webkitSpeechRecognition?: new () => {
          lang: string;
          interimResults: boolean;
          onresult: (ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
          onerror: () => void;
          onend: () => void;
          start: () => void;
        };
      };
      const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;
      if (!SpeechRec) {
        alert("Browser Web Speech API is not supported in this browser.");
        return;
      }
      const rec = new SpeechRec();
      rec.lang = lang === "ar" ? "ar-TN" : lang === "fr" ? "fr-FR" : "en-US";
      rec.interimResults = false;
      setRecording(true);
      rec.onresult = (ev) => {
        const transcript = ev.results?.[0]?.[0]?.transcript || "";
        if (transcript) setInput((prev) => (prev ? `${prev} ${transcript}` : transcript));
      };
      rec.onerror = () => setRecording(false);
      rec.onend = () => setRecording(false);
      rec.start();
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      audioChunksRef.current = [];
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunksRef.current.push(e.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        const blob = new Blob(audioChunksRef.current, { type: "audio/webm" });
        const fd = new FormData();
        fd.append("file", blob, "voice.webm");
        fd.append("lang", lang);
        setUploading(true);
        try {
          const res = await apiFetch("/api/audio/transcribe", { method: "POST", body: fd });
          const data = await res.json();
          if (res.ok && data.text) {
            setInput((prev) => (prev ? `${prev} ${data.text}` : data.text));
          } else {
            alert(data.detail || "Transcription unavailable.");
          }
        } finally {
          setUploading(false);
        }
      };
      mediaRecorderRef.current = mr;
      mr.start();
      setRecording(true);
    } catch {
      alert("Microphone permission denied or unavailable.");
    }
  };

  const startNewChat = () => {
    if (streaming) abortRef.current?.abort();
    setActiveConvId(null);
    setMessages([]);
    setSidebarOpen(false);
  };

  const togglePin = async (conv: Conversation) => {
    await apiFetch(`/api/conversations/${conv.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pinned: !conv.pinned }),
    });
    loadConversations(searchQuery);
  };

  const submitRename = async (id: string) => {
    if (!renameText.trim()) return;
    await apiFetch(`/api/conversations/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: renameText.trim() }),
    });
    setRenamingId(null);
    loadConversations(searchQuery);
  };

  const removeConversation = async (id: string) => {
    await apiFetch(`/api/conversations/${id}`, { method: "DELETE" });
    if (activeConvId === id) {
      setActiveConvId(null);
      setMessages([]);
    }
    loadConversations(searchQuery);
  };

  const saveMemoryProposal = async (msgId: string, proposal: MemoryProposal) => {
    const res = await apiFetch("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(proposal),
    });
    if (res.ok) {
      dismissMemoryProposal(msgId, proposal);
    }
  };

  const dismissMemoryProposal = (msgId: string, proposal: MemoryProposal) => {
    setMessages((prev) =>
      prev.map((m) =>
        m.id === msgId
          ? {
              ...m,
              metadata: {
                ...m.metadata,
                memory_proposals: (m.metadata?.memory_proposals || []).filter(
                  (p) => !(p.category === proposal.category && p.key === proposal.key && p.value === proposal.value)
                ),
              },
            }
          : m
      )
    );
  };

  const sendFeedback = async (msgId: string, rating: 1 | -1) => {
    if (!activeConvId) return;
    setFeedbackMap((p) => ({ ...p, [msgId]: rating }));
    await apiFetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: activeConvId, message_id: msgId, rating }),
    });
  };

  const sendMessages = async (historyToSend: ChatMessage[], convIdOverride?: string | null) => {
    if (streaming) return;
    const targetConvId = convIdOverride !== undefined ? convIdOverride : activeConvId;
    const tempAssistantId = `tmp-a-${Date.now()}`;

    const placeholderAssistant: ChatMessage = {
      id: tempAssistantId,
      role: "assistant",
      content: "",
      metadata: { reasoning: [], sources: { rag: [], web: [], docs: [] } },
    };

    setMessages([...historyToSend, placeholderAssistant]);
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          conversation_id: targetConvId,
          messages: historyToSend.map((m) => ({ role: m.role, content: m.content })),
          lang,
          web_research: webResearch,
          deep_research: deepResearch,
        }),
      });

      if (!res.ok || !res.body) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let realConvId = targetConvId;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let ev = "message";
          let dataStr = "";
          for (const line of lines) {
            if (line.startsWith("event:")) ev = line.slice(6).trim();
            else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          let payload: Record<string, unknown>;
          try {
            payload = JSON.parse(dataStr);
          } catch {
            continue;
          }

          if (ev === "meta") {
            realConvId = (payload.conversation_id as string) || realConvId;
            if (realConvId && realConvId !== activeConvId) {
              setActiveConvId(realConvId);
            }
          } else if (ev === "reasoning") {
            const step = payload as unknown as ReasoningStep;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      metadata: {
                        ...m.metadata,
                        reasoning: [...(m.metadata?.reasoning || []), step],
                      },
                    }
                  : m
              )
            );
          } else if (ev === "sources") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      metadata: {
                        ...m.metadata,
                        sources: payload as ChatMessage["metadata"] extends infer M
                          ? M extends { sources?: infer S }
                            ? S
                            : never
                          : never,
                      },
                    }
                  : m
              )
            );
          } else if (ev === "token") {
            const delta = (payload.text as string) || "";
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId ? { ...m, content: m.content + delta } : m
              )
            );
          } else if (ev === "error") {
            const detail = (payload.detail as string) || "Stream error";
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...m, content: m.content || detail }
                  : m
              )
            );
          } else if (ev === "verification") {
            const claims = (payload.unverified_claims as string[]) || [];
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...m, metadata: { ...m.metadata, unverified_claims: claims } }
                  : m
              )
            );
          } else if (ev === "memory_proposals") {
            const proposals = (payload.proposals as MemoryProposal[]) || [];
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...m, metadata: { ...m.metadata, memory_proposals: proposals } }
                  : m
              )
            );
          } else if (ev === "done") {
            const finalId = (payload.message_id as string) || tempAssistantId;
            const memUsed = Boolean(payload.memory_used);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...m, id: finalId, metadata: { ...m.metadata, memory_used: memUsed } }
                  : m
              )
            );
          }
        }
      }
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== "AbortError") {
        const msg = err instanceof Error ? err.message : "Request failed";
        setMessages((prev) =>
          prev.map((m) =>
            m.id === tempAssistantId ? { ...m, content: m.content || `Error: ${msg}` } : m
          )
        );
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
      loadConversations(searchQuery);
    }
  };

  const handleSend = async () => {
    const trimmed = input.trim();
    if ((!trimmed && pendingPhotos.length === 0 && pendingFiles.length === 0) || streaming || uploading) return;

    const filesToUpload = [...pendingFiles];
    const photosToUpload = [...pendingPhotos];
    setPendingFiles([]);
    setPendingPhotos([]);
    setInput("");

    if (filesToUpload.length > 0 || photosToUpload.length > 0) {
      setUploading(true);
      try {
        for (const pf of filesToUpload) {
          await uploadOneFile(pf.file);
        }
        for (let i = 0; i < photosToUpload.length; i++) {
          const pp = photosToUpload[i];
          await uploadOnePhoto(pp.file, i === 0 ? trimmed : "");
          URL.revokeObjectURL(pp.previewUrl);
        }
      } finally {
        setUploading(false);
      }
    }

    if (trimmed && photosToUpload.length === 0) {
      const userMsg: ChatMessage = {
        id: `u-${Date.now()}`,
        role: "user",
        content: trimmed,
      };
      sendMessages([...messages, userMsg]);
    } else if (!trimmed && filesToUpload.length > 0 && photosToUpload.length === 0) {
      const names = filesToUpload.map((f) => f.file.name).join(", ");
      const userMsg: ChatMessage = {
        id: `u-${Date.now()}`,
        role: "user",
        content: `📄 ${names}`,
      };
      sendMessages([...messages, userMsg]);
    }
  };

  const handleRegenerate = () => {
    if (streaming || messages.length === 0) return;
    const lastUserIdx = [...messages].reverse().findIndex((m) => m.role === "user");
    if (lastUserIdx === -1) return;
    const cutIdx = messages.length - 1 - lastUserIdx;
    sendMessages(messages.slice(0, cutIdx + 1));
  };

  const handleSaveEdit = (idx: number) => {
    if (!editingText.trim() || streaming) return;
    const updated = messages.slice(0, idx + 1).map((m, i) =>
      i === idx ? { ...m, content: editingText.trim() } : m
    );
    setEditingIdx(null);
    sendMessages(updated);
  };

  const pinnedConvs = useMemo(() => conversations.filter((c) => c.pinned), [conversations]);
  const recentConvs = useMemo(() => conversations.filter((c) => !c.pinned), [conversations]);

  const lastUserIndex = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === "user") return i;
    }
    return -1;
  }, [messages]);

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-[var(--bg)] text-[var(--text)]">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 md:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 z-40 flex w-72 flex-col border-e border-[var(--border)] bg-[var(--surface)] transition-transform md:static md:translate-x-0 ${
          sidebarOpen
            ? "translate-x-0"
            : isRtl
            ? "translate-x-full md:translate-x-0"
            : "-translate-x-full md:translate-x-0"
        } ${isRtl ? "right-0" : "left-0"}`}
      >
        <div className="flex items-center justify-between border-b border-[var(--border)] p-3">
          <div className="flex items-center gap-2">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[var(--accent)] text-sm font-bold text-white">
              🌿
            </span>
            <div>
              <div className="text-sm font-semibold">{t(lang, "appName")}</div>
              <div className="text-[11px] text-[var(--text-muted)]">{t(lang, "subtitle")}</div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            className="rounded p-1 hover:bg-[var(--surface-2)] md:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-3 space-y-2">
          <button
            type="button"
            onClick={startNewChat}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--accent)] px-3 py-2 text-sm font-medium text-white hover:bg-[var(--accent-hover)]"
          >
            <Plus className="h-4 w-4" />
            <span>{t(lang, "newChat")}</span>
          </button>

          <div className="relative">
            <Search className="pointer-events-none absolute top-2.5 start-2.5 h-4 w-4 text-[var(--text-muted)]" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder={t(lang, "searchChats")}
              className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] py-1.5 ps-8 pe-3 text-xs outline-none focus:border-[var(--accent)]"
            />
          </div>
        </div>

        <div className="flex-1 overflow-y-auto px-2 pb-3 space-y-4">
          {pinnedConvs.length > 0 && (
            <div>
              <div className="px-2 pb-1 text-[11px] font-semibold uppercase text-[var(--text-muted)]">
                {t(lang, "pinned")}
              </div>
              {pinnedConvs.map((c) => (
                <ConvRow
                  key={c.id}
                  conv={c}
                  active={c.id === activeConvId}
                  renaming={renamingId === c.id}
                  renameText={renameText}
                  onSelect={() => selectConversation(c.id)}
                  onPin={() => togglePin(c)}
                  onStartRename={() => {
                    setRenamingId(c.id);
                    setRenameText(c.title);
                  }}
                  onRenameChange={setRenameText}
                  onRenameSubmit={() => submitRename(c.id)}
                  onDelete={() => removeConversation(c.id)}
                />
              ))}
            </div>
          )}

          <div>
            {pinnedConvs.length > 0 && (
              <div className="px-2 pb-1 text-[11px] font-semibold uppercase text-[var(--text-muted)]">
                {t(lang, "recent")}
              </div>
            )}
            {recentConvs.map((c) => (
              <ConvRow
                key={c.id}
                conv={c}
                active={c.id === activeConvId}
                renaming={renamingId === c.id}
                renameText={renameText}
                onSelect={() => selectConversation(c.id)}
                onPin={() => togglePin(c)}
                onStartRename={() => {
                  setRenamingId(c.id);
                  setRenameText(c.title);
                }}
                onRenameChange={setRenameText}
                onRenameSubmit={() => submitRename(c.id)}
                onDelete={() => removeConversation(c.id)}
              />
            ))}
          </div>
        </div>

        <div className="border-t border-[var(--border)] p-2 space-y-1 text-xs">
          <Link
            href="/market"
            className="flex items-center gap-2 rounded-lg px-2.5 py-2 hover:bg-[var(--surface-2)]"
          >
            <TrendingUp className="h-4 w-4 text-[var(--accent)]" />
            <span>{t(lang, "marketRadar")}</span>
          </Link>
          <Link
            href="/account"
            className="flex items-center justify-between rounded-lg px-2.5 py-2 hover:bg-[var(--surface-2)]"
          >
            <span className="flex items-center gap-2">
              <Settings className="h-4 w-4 text-[var(--text-muted)]" />
              <span>Account</span>
            </span>
            {user && (
              <span className="text-[10px] text-[var(--text-muted)] truncate max-w-[90px]">
                {user.is_guest ? "Guest" : user.display_name}
              </span>
            )}
          </Link>
          <Link
            href="/settings"
            className="flex items-center gap-2 rounded-lg px-2.5 py-2 hover:bg-[var(--surface-2)]"
          >
            <Settings className="h-4 w-4 text-[var(--text-muted)]" />
            <span>{t(lang, "settings")}</span>
          </Link>
        </div>
      </aside>

      {/* Main chat area */}
      <main className="flex flex-1 flex-col min-w-0">
        {/* Top bar */}
        <header className="no-print flex items-center justify-between border-b border-[var(--border)] bg-[var(--surface)] px-3 py-2.5">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-lg p-1.5 hover:bg-[var(--surface-2)] md:hidden"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm font-semibold truncate">
              {conversations.find((c) => c.id === activeConvId)?.title || t(lang, "newChat")}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            {activeConvId && (
              <>
                <a
                  href={`/api/conversations/${activeConvId}/export?format=md`}
                  title={t(lang, "exportMd")}
                  className="rounded-lg border border-[var(--border)] p-1.5 hover:bg-[var(--surface-2)]"
                >
                  <Download className="h-4 w-4" />
                </a>
                <button
                  type="button"
                  onClick={() => window.print()}
                  title={t(lang, "exportPdf")}
                  className="rounded-lg border border-[var(--border)] p-1.5 hover:bg-[var(--surface-2)]"
                >
                  <Printer className="h-4 w-4" />
                </button>
              </>
            )}
            <div className="flex rounded-lg border border-[var(--border)] bg-[var(--bg)] p-0.5 text-xs">
              {(["ar", "fr", "en"] as UILang[]).map((l) => (
                <button
                  key={l}
                  type="button"
                  onClick={() => setLang(l)}
                  className={`rounded-md px-2 py-1 uppercase font-medium ${
                    lang === l ? "bg-[var(--accent)] text-white" : "text-[var(--text-muted)]"
                  }`}
                >
                  {l}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              className="rounded-lg border border-[var(--border)] p-1.5 hover:bg-[var(--surface-2)]"
              aria-label="Toggle theme"
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-3 py-5 md:px-6">
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-12 text-center">
                <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl bg-[var(--surface-2)] text-3xl">
                  🌱
                </div>
                <h1 className="text-xl font-bold">{t(lang, "welcomeTitle")}</h1>
                <p className="mt-1 max-w-md text-sm text-[var(--text-muted)]">
                  {t(lang, "welcomeDesc")}
                </p>
                <div className="mt-6 grid w-full gap-2 sm:grid-cols-3">
                  {EXAMPLE_PROMPTS[lang].map((prompt, i) => (
                    <button
                      key={i}
                      type="button"
                      onClick={() => setInput(prompt)}
                      dir="auto"
                      className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3 text-start text-xs leading-relaxed hover:border-[var(--accent)]"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg, idx) => {
                const isUser = msg.role === "user";
                const reasoning = msg.metadata?.reasoning || [];
                const ragSources = msg.metadata?.sources?.rag || [];
                const webSources = msg.metadata?.sources?.web || [];
                const unverifiedClaims = msg.metadata?.unverified_claims || [];
                const isLastAssistant = !isUser && idx === messages.length - 1;

                return (
                  <div
                    key={msg.id}
                    className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
                  >
                    <div
                      className={`max-w-[92%] md:max-w-[85%] rounded-2xl px-4 py-3 ${
                        isUser
                          ? "bg-[var(--accent)] text-white"
                          : "border border-[var(--border)] bg-[var(--surface)]"
                      }`}
                    >
                      {!isUser && msg.metadata?.memory_used && (
                        <div className="mb-1.5 inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300">
                          <span>Memory influenced this answer</span>
                        </div>
                      )}

                      {!isUser && reasoning.length > 0 && (
                        <div className="mb-2 border-b border-[var(--border)] pb-2">
                          <button
                            type="button"
                            onClick={() =>
                              setOpenReasoning((p) => ({ ...p, [msg.id]: !p[msg.id] }))
                            }
                            className="inline-flex items-center gap-1 text-xs font-medium text-[var(--text-muted)] hover:text-[var(--text)]"
                          >
                            {openReasoning[msg.id] ? (
                              <ChevronDown className="h-3.5 w-3.5" />
                            ) : (
                              <ChevronRight className="h-3.5 w-3.5" />
                            )}
                            <span>
                              {t(lang, "reasoning")} ({reasoning.length})
                            </span>
                          </button>
                          {openReasoning[msg.id] && (
                            <ul className="mt-1.5 space-y-1 text-xs text-[var(--text-muted)]">
                              {reasoning.map((r, ri) => (
                                <li key={ri} className="flex items-start gap-1.5">
                                  <span className="font-mono text-[10px] uppercase text-[var(--accent)]">
                                    [{r.step}]
                                  </span>
                                  <span>{r.detail}</span>
                                </li>
                              ))}
                            </ul>
                          )}
                        </div>
                      )}

                      {editingIdx === idx ? (
                        <div className="space-y-2">
                          <textarea
                            value={editingText}
                            onChange={(e) => setEditingText(e.target.value)}
                            dir="auto"
                            rows={3}
                            className="w-full rounded-lg bg-white/15 p-2 text-sm text-white outline-none"
                          />
                          <div className="flex justify-end gap-2 text-xs">
                            <button
                              type="button"
                              onClick={() => setEditingIdx(null)}
                              className="rounded px-2 py-1 bg-black/20"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              onClick={() => handleSaveEdit(idx)}
                              className="rounded px-2 py-1 bg-white text-[var(--accent)] font-medium"
                            >
                              {t(lang, "send")}
                            </button>
                          </div>
                        </div>
                      ) : isUser ? (
                        <div className="whitespace-pre-wrap text-sm md:text-[15px]" dir="auto">
                          {msg.content}
                        </div>
                      ) : (
                        <>
                          <MarkdownRenderer
                            content={msg.content || (streaming && isLastAssistant ? "..." : "")}
                          />
                          {msg.metadata?.diagnosis && (
                            <DiagnosisCard
                              diagnosis={msg.metadata.diagnosis}
                              attachmentId={msg.metadata.attachment_id}
                            />
                          )}
                        </>
                      )}

                      {!isUser && (msg.metadata?.memory_proposals?.length || 0) > 0 && (
                        <div className="mt-2.5 border-t border-[var(--border)] pt-2 space-y-1.5">
                          <div className="text-[11px] font-medium text-[var(--text-muted)]">
                            Remember this?
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {msg.metadata?.memory_proposals?.map((mp, mpi) => (
                              <div
                                key={mpi}
                                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1 text-[11px]"
                              >
                                <span className="font-medium">{mp.category}:</span>
                                <span>{mp.value}</span>
                                <button
                                  type="button"
                                  onClick={() => saveMemoryProposal(msg.id, mp)}
                                  className="rounded bg-[var(--accent)] px-1.5 py-0.5 text-[10px] text-white"
                                >
                                  Save
                                </button>
                                <button
                                  type="button"
                                  onClick={() => dismissMemoryProposal(msg.id, mp)}
                                  className="text-[var(--text-muted)] hover:text-red-500"
                                >
                                  ×
                                </button>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {!isUser && unverifiedClaims.length > 0 && (
                        <div className="mt-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-800 dark:text-amber-300">
                          Unverified numbers (not found in cited snippets):{" "}
                          <span className="font-mono">{unverifiedClaims.join(", ")}</span>
                        </div>
                      )}

                      {!isUser && webSources.length > 0 && (
                        <div className="mt-2.5 border-t border-[var(--border)] pt-2 space-y-1.5">
                          <div className="text-[11px] font-semibold text-[var(--text-muted)]">
                            {t(lang, "sources")}
                          </div>
                          <div className="grid gap-1.5 sm:grid-cols-2">
                            {webSources.map((ws, wsi) => (
                              <a
                                key={wsi}
                                href={ws.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="flex flex-col justify-between rounded-lg border border-[var(--border)] bg-[var(--bg)] p-2 text-[11px] hover:border-[var(--accent)]"
                              >
                                <div className="flex items-start justify-between gap-1 font-medium">
                                  <span className="line-clamp-1">
                                    [{wsi + 1}] {ws.title}
                                  </span>
                                  <ExternalLink className="h-3 w-3 shrink-0 text-[var(--text-muted)]" />
                                </div>
                                <div className="mt-1 flex items-center justify-between text-[10px] text-[var(--text-muted)]">
                                  <span>{ws.domain}</span>
                                  <span>{ws.published_at || ws.fetched_at.slice(0, 10)}</span>
                                </div>
                              </a>
                            ))}
                          </div>
                        </div>
                      )}

                      {!isUser && ragSources.length > 0 && (
                        <div className="mt-2.5 flex flex-wrap gap-1.5 border-t border-[var(--border)] pt-2">
                          {ragSources.map((s, si) => (
                            <span
                              key={si}
                              className="rounded-md bg-[var(--surface-2)] px-2 py-0.5 text-[11px] text-[var(--text-muted)]"
                            >
                              [{si + 1}] {s.title || s.source}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>

                    {/* Message action bar */}
                    <div className="no-print mt-1 flex items-center gap-2 px-1 text-xs text-[var(--text-muted)]">
                      <button
                        type="button"
                        onClick={() => {
                          navigator.clipboard.writeText(msg.content);
                          setCopiedId(msg.id);
                          setTimeout(() => setCopiedId(null), 1500);
                        }}
                        className="inline-flex items-center gap-1 hover:text-[var(--text)]"
                      >
                        {copiedId === msg.id ? (
                          <Check className="h-3.5 w-3.5 text-[var(--accent)]" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                        <span>{copiedId === msg.id ? t(lang, "copied") : t(lang, "copy")}</span>
                      </button>

                      {isUser && idx === lastUserIndex && !streaming && (
                        <button
                          type="button"
                          onClick={() => {
                            setEditingIdx(idx);
                            setEditingText(msg.content);
                          }}
                          className="inline-flex items-center gap-1 hover:text-[var(--text)]"
                        >
                          <Edit3 className="h-3.5 w-3.5" />
                          <span>{t(lang, "edit")}</span>
                        </button>
                      )}

                      {!isUser && !streaming && (
                        <>
                          <button
                            type="button"
                            onClick={() => toggleReadAloud(msg.id, msg.content)}
                            title={t(lang, "readAloud")}
                            className={`p-0.5 hover:text-[var(--accent)] ${
                              speakingId === msg.id ? "text-[var(--accent)]" : ""
                            }`}
                          >
                            {speakingId === msg.id ? (
                              <VolumeX className="h-3.5 w-3.5" />
                            ) : (
                              <Volume2 className="h-3.5 w-3.5" />
                            )}
                          </button>
                          <button
                            type="button"
                            onClick={() => sendFeedback(msg.id, 1)}
                            className={`p-0.5 hover:text-[var(--accent)] ${
                              feedbackMap[msg.id] === 1 ? "text-[var(--accent)]" : ""
                            }`}
                            aria-label="Thumbs up"
                          >
                            <ThumbsUp className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => sendFeedback(msg.id, -1)}
                            className={`p-0.5 hover:text-red-500 ${
                              feedbackMap[msg.id] === -1 ? "text-red-500" : ""
                            }`}
                            aria-label="Thumbs down"
                          >
                            <ThumbsDown className="h-3.5 w-3.5" />
                          </button>
                        </>
                      )}

                      {isLastAssistant && !streaming && (
                        <button
                          type="button"
                          onClick={handleRegenerate}
                          className="inline-flex items-center gap-1 hover:text-[var(--text)]"
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                          <span>{t(lang, "regenerate")}</span>
                        </button>
                      )}
                    </div>
                  </div>
                );
              })
            )}
            <div ref={bottomRef} />
          </div>
        </div>

        {/* Composer */}
        <footer className="no-print border-t border-[var(--border)] bg-[var(--surface)] px-3 py-3 md:px-6">
          <div className="mx-auto max-w-3xl">
            {streaming && (
              <div className="mb-2 flex items-center gap-2 text-xs text-[var(--accent)]">
                <span className="h-2 w-2 rounded-full bg-[var(--accent)] animate-ping" />
                <span>
                  {messages[messages.length - 1]?.metadata?.reasoning?.slice(-1)[0]?.detail ||
                    "Working..."}
                </span>
              </div>
            )}
            <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
              <button
                type="button"
                onClick={() => {
                  setWebResearch((w) => !w);
                  if (webResearch) setDeepResearch(false);
                }}
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 ${
                  webResearch
                    ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                    : "border-[var(--border)] text-[var(--text-muted)]"
                }`}
              >
                <Globe className="h-3.5 w-3.5" />
                <span>{t(lang, "webResearch")}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  const next = !deepResearch;
                  setDeepResearch(next);
                  if (next) setWebResearch(true);
                }}
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 ${
                  deepResearch
                    ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                    : "border-[var(--border)] text-[var(--text-muted)]"
                }`}
              >
                <Search className="h-3.5 w-3.5" />
                <span>{t(lang, "deepResearch")}</span>
              </button>
            </div>
            {(attachedDocs.length > 0 || pendingFiles.length > 0 || pendingPhotos.length > 0) && (
              <div className="mb-2 flex flex-wrap gap-2">
                {pendingPhotos.map((pp) => (
                  <div
                    key={pp.id}
                    className="relative inline-flex items-center gap-1.5 rounded-xl border border-[var(--accent)] bg-[var(--surface-2)] p-1.5 text-xs"
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={pp.previewUrl}
                      alt={pp.file.name}
                      className="h-10 w-10 rounded-lg object-cover"
                    />
                    <span className="max-w-[120px] truncate">{pp.file.name}</span>
                    <button
                      type="button"
                      onClick={() => removePendingPhoto(pp.id)}
                      className="rounded-full p-0.5 hover:text-red-500"
                      aria-label="Remove photo"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
                {pendingFiles.map((pf) => (
                  <span
                    key={pf.id}
                    className="inline-flex items-center gap-1.5 rounded-full border border-[var(--accent)] bg-[var(--surface-2)] px-2.5 py-1 text-xs"
                  >
                    <FileText className="h-3.5 w-3.5 text-[var(--accent)]" />
                    <span className="max-w-[160px] truncate">{pf.file.name}</span>
                    <button
                      type="button"
                      onClick={() => removePendingFile(pf.id)}
                      className="hover:text-red-500"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                ))}
                {attachedDocs.map((d) => (
                  <span
                    key={d.id}
                    className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--surface-2)] px-2.5 py-1 text-xs"
                  >
                    <FileText className="h-3.5 w-3.5 text-[var(--accent)]" />
                    <span className="max-w-[160px] truncate">{d.filename}</span>
                    <button
                      type="button"
                      onClick={() => removeAttachedDoc(d.id)}
                      className="hover:text-red-500"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                ))}
              </div>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) stageFile(f);
                e.target.value = "";
              }}
            />
            <input
              ref={photoInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) stagePhoto(f);
                e.target.value = "";
              }}
            />
            <input
              ref={cameraInputRef}
              type="file"
              accept="image/*"
              capture="environment"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) stagePhoto(f);
                e.target.value = "";
              }}
            />

            <div className="flex items-end gap-1.5 rounded-2xl border border-[var(--border)] bg-[var(--bg)] p-2 focus-within:border-[var(--accent)]">
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                title="Attach PDF or DOCX (max 10 MB)"
                className="rounded-lg p-2 text-[var(--text-muted)] hover:bg-[var(--surface-2)] disabled:opacity-40"
              >
                <Paperclip className="h-4 w-4" />
              </button>
              <button
                type="button"
                disabled={uploading}
                onClick={() => photoInputRef.current?.click()}
                title="Upload plant photo for diagnosis"
                className="rounded-lg p-2 text-[var(--text-muted)] hover:bg-[var(--surface-2)] disabled:opacity-40"
              >
                <ImagePlus className="h-4 w-4" />
              </button>
              <button
                type="button"
                disabled={uploading}
                onClick={() => cameraInputRef.current?.click()}
                title="Take photo with camera"
                className="rounded-lg p-2 text-[var(--text-muted)] hover:bg-[var(--surface-2)] disabled:opacity-40"
              >
                <Camera className="h-4 w-4" />
              </button>
              <button
                type="button"
                disabled={uploading}
                onClick={toggleMic}
                title={
                  useBrowserSpeech
                    ? "Browser Web Speech API (may send audio to browser vendor)"
                    : "Local speech-to-text (Tunisian Derja accuracy is limited)"
                }
                className={`rounded-lg p-2 hover:bg-[var(--surface-2)] disabled:opacity-40 ${
                  recording ? "text-red-500 animate-pulse" : "text-[var(--text-muted)]"
                }`}
              >
                {recording ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
              </button>
              <textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onPaste={(e) => {
                  const items = e.clipboardData?.items;
                  if (!items) return;
                  for (const item of Array.from(items)) {
                    if (item.type.startsWith("image/")) {
                      const f = item.getAsFile();
                      if (f) {
                        e.preventDefault();
                        stagePhoto(f);
                        break;
                      }
                    }
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                  }
                }}
                dir="auto"
                rows={1}
                placeholder={uploading ? "Uploading..." : t(lang, "placeholder")}
                className="max-h-40 flex-1 resize-none bg-transparent py-1.5 text-sm outline-none"
              />
              {streaming ? (
                <button
                  type="button"
                  onClick={() => abortRef.current?.abort()}
                  className="inline-flex items-center gap-1 rounded-xl bg-red-600 px-3 py-2 text-xs font-medium text-white hover:bg-red-700"
                >
                  <Square className="h-3.5 w-3.5" />
                  <span>{t(lang, "stop")}</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleSend}
                  disabled={!input.trim() && pendingPhotos.length === 0 && pendingFiles.length === 0}
                  className="inline-flex items-center gap-1 rounded-xl bg-[var(--accent)] px-3 py-2 text-xs font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-40"
                >
                  <Send className="h-3.5 w-3.5" />
                  <span>{t(lang, "send")}</span>
                </button>
              )}
            </div>
            <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
              <span>{t(lang, "disclaimer")}</span>
              <label className="inline-flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={useBrowserSpeech}
                  onChange={(e) => setUseBrowserSpeech(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                <span>Browser speech (sends audio to browser vendor)</span>
              </label>
            </div>
          </div>
        </footer>
      </main>
    </div>
  );
}

function ConvRow({
  conv,
  active,
  renaming,
  renameText,
  onSelect,
  onPin,
  onStartRename,
  onRenameChange,
  onRenameSubmit,
  onDelete,
}: {
  conv: Conversation;
  active: boolean;
  renaming: boolean;
  renameText: string;
  onSelect: () => void;
  onPin: () => void;
  onStartRename: () => void;
  onRenameChange: (v: string) => void;
  onRenameSubmit: () => void;
  onDelete: () => void;
}) {
  return (
    <div
      className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-xs cursor-pointer ${
        active ? "bg-[var(--surface-2)] font-medium" : "hover:bg-[var(--surface-2)]/60"
      }`}
      onClick={onSelect}
    >
      {renaming ? (
        <input
          value={renameText}
          onChange={(e) => onRenameChange(e.target.value)}
          onClick={(e) => e.stopPropagation()}
          onKeyDown={(e) => {
            if (e.key === "Enter") onRenameSubmit();
          }}
          onBlur={onRenameSubmit}
          autoFocus
          className="w-full rounded border border-[var(--accent)] bg-[var(--bg)] px-1.5 py-0.5 text-xs outline-none"
        />
      ) : (
        <>
          <span className="truncate flex-1" dir="auto">
            {conv.title}
          </span>
          <div
            className="hidden group-hover:flex items-center gap-1 ms-1"
            onClick={(e) => e.stopPropagation()}
          >
            <button type="button" onClick={onPin} className="p-0.5 hover:text-[var(--accent)]">
              <Pin className="h-3.5 w-3.5" />
            </button>
            <button type="button" onClick={onStartRename} className="p-0.5 hover:text-[var(--accent)]">
              <Edit3 className="h-3.5 w-3.5" />
            </button>
            <button type="button" onClick={onDelete} className="p-0.5 hover:text-red-500">
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </>
      )}
    </div>
  );
}
