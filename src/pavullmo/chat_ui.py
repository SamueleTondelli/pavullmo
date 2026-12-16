"""Lightweight zero-dependency streaming Chat Web UI and OpenAI-compatible API."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
import uuid

from loguru import logger
import torch

from pavullmo.chat import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    _select_device,
)
from pavullmo.inference import ChatEngine, StreamChunk


_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>__TITLE__</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #121826;
      --panel-2: #182133;
      --border: #26324a;
      --text: #e6edf7;
      --muted: #93a4c3;
      --accent: #4f8cff;
      --accent-hover: #6ba0ff;
      --user-bg: #1e3a6e;
      --assistant-bg: #151e30;
      --danger: #e05260;
      --ok: #38c172;
      --code-bg: #0c121e;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 15px;
      line-height: 1.5;
    }
    .app {
      display: flex;
      flex-direction: column;
      height: 100vh;
      max-width: 1040px;
      margin: 0 auto;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 12px 18px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .brand h1 {
      margin: 0;
      font-size: 17px;
      font-weight: 650;
      letter-spacing: 0.2px;
    }
    .badges {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .badge {
      font-size: 12px;
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--muted);
      white-space: nowrap;
    }
    .badge.ok {
      color: #8ce9b0;
      border-color: rgba(56, 193, 114, 0.35);
    }
    .header-actions {
      display: flex;
      gap: 8px;
    }
    button {
      font: inherit;
      color: var(--text);
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }
    button:hover:not(:disabled) {
      background: #202c44;
      border-color: #3a4c70;
    }
    button:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 600;
    }
    button.primary:hover:not(:disabled) {
      background: var(--accent-hover);
    }
    button.danger {
      background: var(--danger);
      border-color: var(--danger);
      color: #fff;
      font-weight: 600;
    }
    .settings-drawer {
      display: none;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      padding: 14px 18px;
      gap: 12px;
    }
    .settings-drawer.open {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    }
    .field {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .field.wide {
      grid-column: 1 / -1;
    }
    .field label {
      font-size: 12px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
    }
    .field input, .field textarea {
      width: 100%;
      background: var(--code-bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 7px 9px;
      font: inherit;
      font-size: 13px;
    }
    .field textarea {
      resize: vertical;
      min-height: 58px;
    }
    main.chat-scroll {
      flex: 1;
      overflow-y: auto;
      padding: 20px 18px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .empty-state {
      margin: auto;
      max-width: 620px;
      text-align: center;
      color: var(--muted);
    }
    .empty-state h2 {
      color: var(--text);
      margin-bottom: 6px;
      font-size: 20px;
    }
    .examples {
      margin-top: 16px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 8px;
    }
    .example-btn {
      text-align: left;
      padding: 10px 12px;
      font-size: 13px;
      background: var(--panel);
    }
    .msg-row {
      display: flex;
      flex-direction: column;
      max-width: 84%;
      gap: 4px;
    }
    .msg-row.user {
      align-self: flex-end;
      align-items: flex-end;
    }
    .msg-row.assistant {
      align-self: flex-start;
      align-items: flex-start;
    }
    .msg-bubble {
      padding: 10px 14px;
      border-radius: 14px;
      border: 1px solid var(--border);
      word-wrap: break-word;
      overflow-wrap: anywhere;
    }
    .msg-row.user .msg-bubble {
      background: var(--user-bg);
      border-color: #2f579f;
      border-bottom-right-radius: 4px;
      white-space: pre-wrap;
    }
    .msg-row.assistant .msg-bubble {
      background: var(--assistant-bg);
      border-bottom-left-radius: 4px;
    }
    .msg-meta {
      font-size: 11px;
      color: var(--muted);
      padding: 0 4px;
    }
    .msg-bubble p { margin: 0 0 8px 0; }
    .msg-bubble p:last-child { margin-bottom: 0; }
    .msg-bubble ul, .msg-bubble ol { margin: 6px 0; padding-left: 20px; }
    .msg-bubble pre {
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      overflow-x: auto;
      margin: 8px 0;
      font-size: 13px;
    }
    .msg-bubble code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      background: var(--code-bg);
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 13px;
    }
    .msg-bubble pre code {
      background: transparent;
      padding: 0;
    }
    .cursor {
      display: inline-block;
      width: 7px;
      height: 1em;
      background: var(--accent);
      vertical-align: text-bottom;
      margin-left: 2px;
      animation: blink 0.9s infinite;
    }
    @keyframes blink { 0%, 50% { opacity: 1; } 51%, 100% { opacity: 0; } }
    footer.composer {
      padding: 12px 18px 16px;
      background: var(--panel);
      border-top: 1px solid var(--border);
    }
    .composer-box {
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }
    .composer-box textarea {
      flex: 1;
      resize: none;
      min-height: 44px;
      max-height: 180px;
      background: var(--code-bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      font: inherit;
    }
    .composer-box textarea:focus {
      outline: none;
      border-color: var(--accent);
    }
    .status-line {
      margin-top: 6px;
      font-size: 12px;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      gap: 10px;
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="brand">
        <h1 id="page-title">__TITLE__</h1>
        <div class="badges" id="info-badges">
          <span class="badge">Loading model info…</span>
        </div>
      </div>
      <div class="header-actions">
        <button id="settings-btn" type="button">Settings</button>
        <button id="reset-btn" type="button">New Chat</button>
      </div>
    </header>

    <section class="settings-drawer" id="settings-drawer">
      <div class="field wide">
        <label for="system-prompt">System Prompt</label>
        <textarea id="system-prompt" placeholder="Optional system instructions..."></textarea>
      </div>
      <div class="field">
        <label for="temperature">Temperature <span id="val-temp">0.7</span></label>
        <input id="temperature" type="number" min="0" max="2" step="0.05" value="0.7" />
      </div>
      <div class="field">
        <label for="top-p">Top-p <span id="val-topp">0.9</span></label>
        <input id="top-p" type="number" min="0.05" max="1" step="0.05" value="0.9" />
      </div>
      <div class="field">
        <label for="top-k">Top-k <span id="val-topk">50</span></label>
        <input id="top-k" type="number" min="0" max="1000" step="1" value="50" />
      </div>
      <div class="field">
        <label for="rep-penalty">Repetition Penalty <span id="val-rep">1.0</span></label>
        <input id="rep-penalty" type="number" min="1" max="2" step="0.05" value="1.0" />
      </div>
      <div class="field">
        <label for="max-tokens">Max New Tokens <span id="val-maxtok">512</span></label>
        <input id="max-tokens" type="number" min="1" max="4096" step="32" value="512" />
      </div>
    </section>

    <main class="chat-scroll" id="chat-scroll">
      <div class="empty-state" id="empty-state">
        <h2>PavuLLMo Interactive Demo</h2>
        <p>Scrivi un messaggio qui sotto per iniziare una conversazione in italiano.</p>
        <div class="examples">
          <button type="button" class="example-btn" data-prompt="Ciao! Presentati in italiano e dimmi in cosa puoi aiutarmi.">Ciao! Presentati e dimmi come puoi aiutarmi.</button>
          <button type="button" class="example-btn" data-prompt="Spiega in modo semplice e chiaro come funziona il ciclo dell'acqua.">Spiega come funziona il ciclo dell'acqua.</button>
          <button type="button" class="example-btn" data-prompt="Scrivi una breve poesia sul mare d'inverno.">Scrivi una breve poesia sul mare d'inverno.</button>
          <button type="button" class="example-btn" data-prompt="Dammi 3 idee pratiche per una cena veloce, sana ed economica.">3 idee per una cena veloce e sana.</button>
        </div>
      </div>
    </main>

    <footer class="composer">
      <div class="composer-box">
        <textarea id="prompt-input" rows="1" placeholder="Scrivi un messaggio… (Invio per inviare, Shift+Invio per andare a capo)"></textarea>
        <button id="send-btn" class="primary" type="button">Send</button>
        <button id="stop-btn" class="danger" type="button" style="display:none;">Stop</button>
      </div>
      <div class="status-line">
        <span id="status-text">Ready</span>
        <span id="perf-text"></span>
      </div>
    </footer>
  </div>

  <script>
    const chatScroll = document.getElementById("chat-scroll");
    const emptyState = document.getElementById("empty-state");
    const promptInput = document.getElementById("prompt-input");
    const sendBtn = document.getElementById("send-btn");
    const stopBtn = document.getElementById("stop-btn");
    const resetBtn = document.getElementById("reset-btn");
    const settingsBtn = document.getElementById("settings-btn");
    const settingsDrawer = document.getElementById("settings-drawer");
    const infoBadges = document.getElementById("info-badges");
    const statusText = document.getElementById("status-text");
    const perfText = document.getElementById("perf-text");

    const systemInput = document.getElementById("system-prompt");
    const tempInput = document.getElementById("temperature");
    const topPInput = document.getElementById("top-p");
    const topKInput = document.getElementById("top-k");
    const repInput = document.getElementById("rep-penalty");
    const maxTokInput = document.getElementById("max-tokens");

    let history = [];
    let activeController = null;

    function escapeHtml(text) {
      return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function renderInline(line) {
      let s = escapeHtml(line);
      s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
      s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      return s;
    }

    function renderMarkdown(raw) {
      const segments = raw.split("```");
      let html = "";
      for (let i = 0; i < segments.length; i++) {
        if (i % 2 === 1) {
          const lines = segments[i].split("\n");
          const code = lines.length > 1 && /^[a-zA-Z0-9_+-]+$/.test(lines[0].trim())
            ? lines.slice(1).join("\n")
            : segments[i];
          html += "<pre><code>" + escapeHtml(code.replace(/^\n+|\n+$/g, "")) + "</code></pre>";
          continue;
        }
        const blocks = segments[i].split(/\n{2,}/);
        for (const block of blocks) {
          const trimmed = block.trim();
          if (!trimmed) continue;
          const lines = trimmed.split("\n");
          if (lines.every(l => /^\s*[-*]\s+/.test(l))) {
            html += "<ul>" + lines.map(l => "<li>" + renderInline(l.replace(/^\s*[-*]\s+/, "")) + "</li>").join("") + "</ul>";
          } else if (lines.every(l => /^\s*\d+\.\s+/.test(l))) {
            html += "<ol>" + lines.map(l => "<li>" + renderInline(l.replace(/^\s*\d+\.\s+/, "")) + "</li>").join("") + "</ol>";
          } else {
            html += "<p>" + lines.map(renderInline).join("<br>") + "</p>";
          }
        }
      }
      return html || "<p></p>";
    }

    function appendMessage(role, content) {
      emptyState.style.display = "none";
      const row = document.createElement("div");
      row.className = "msg-row " + role;
      const bubble = document.createElement("div");
      bubble.className = "msg-bubble";
      if (role === "user") {
        bubble.textContent = content;
      } else {
        bubble.innerHTML = renderMarkdown(content);
      }
      const meta = document.createElement("div");
      meta.className = "msg-meta";
      row.appendChild(bubble);
      row.appendChild(meta);
      chatScroll.appendChild(row);
      chatScroll.scrollTop = chatScroll.scrollHeight;
      return { row, bubble, meta };
    }

    function setBusy(busy) {
      sendBtn.style.display = busy ? "none" : "inline-block";
      stopBtn.style.display = busy ? "inline-block" : "none";
      resetBtn.disabled = busy;
      promptInput.disabled = busy;
      statusText.textContent = busy ? "Generating…" : "Ready";
    }

    async function loadInfo() {
      try {
        const res = await fetch("/api/info");
        if (!res.ok) return;
        const info = await res.json();
        if (info.title) {
          document.getElementById("page-title").textContent = info.title;
          document.title = info.title;
        }
        if (info.default_system_prompt && !systemInput.value) {
          systemInput.value = info.default_system_prompt;
        }
        maxTokInput.max = String(info.seq_len || 4096);
        const paramsM = (info.params / 1e6).toFixed(0) + "M";
        const badges = [
          `<span class="badge">${escapeHtml(info.model_name)} (${paramsM})</span>`,
          `<span class="badge">ctx ${info.seq_len}</span>`,
          `<span class="badge">${escapeHtml(info.device_name)} · ${escapeHtml(info.dtype)}</span>`,
          info.compiled
            ? `<span class="badge ok">CUDA graph (${escapeHtml(info.compile_mode)})</span>`
            : `<span class="badge">KV cache eager</span>`,
        ];
        infoBadges.innerHTML = badges.join("");
      } catch (err) {
        console.error("Failed to fetch /api/info:", err);
      }
    }

    async function sendPrompt(text) {
      const trimmed = text.trim();
      if (!trimmed || activeController) return;

      promptInput.value = "";
      promptInput.style.height = "auto";
      appendMessage("user", trimmed);
      const candidateHistory = [...history, { role: "user", content: trimmed }];
      const assistantUI = appendMessage("assistant", "");
      assistantUI.bubble.innerHTML = '<span class="cursor"></span>';

      activeController = new AbortController();
      setBusy(true);
      let fullReply = "";
      let lastChunk = null;

      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: activeController.signal,
          body: JSON.stringify({
            messages: candidateHistory,
            system_prompt: systemInput.value.trim() || null,
            temperature: parseFloat(tempInput.value),
            top_p: parseFloat(topPInput.value),
            top_k: parseInt(topKInput.value, 10),
            repetition_penalty: parseFloat(repInput.value),
            max_new_tokens: parseInt(maxTokInput.value, 10),
          }),
        });

        if (!response.ok) {
          const errPayload = await response.json().catch(() => ({}));
          throw new Error(errPayload.error || `HTTP ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split("\n\n");
          buffer = frames.pop() || "";

          for (const frame of frames) {
            const dataLines = frame
              .split("\n")
              .filter(line => line.startsWith("data:"))
              .map(line => line.slice(5).trimStart());
            if (!dataLines.length) continue;
            const rawData = dataLines.join("\n");
            if (rawData === "[DONE]") continue;
            const chunk = JSON.parse(rawData);
            if (chunk.error) throw new Error(chunk.error);
            if (chunk.delta) {
              fullReply += chunk.delta;
              assistantUI.bubble.innerHTML = renderMarkdown(fullReply) + '<span class="cursor"></span>';
              chatScroll.scrollTop = chatScroll.scrollHeight;
            }
            lastChunk = chunk;
            if (chunk.generated_tokens > 0) {
              const statsStr = `${chunk.generated_tokens} tok · TTFT ${Math.round(chunk.ttft_ms)} ms · ${chunk.tokens_per_sec.toFixed(1)} tok/s`;
              assistantUI.meta.textContent = statsStr;
              perfText.textContent = statsStr;
            }
          }
        }

        const cleanReply = fullReply.trim();
        assistantUI.bubble.innerHTML = renderMarkdown(cleanReply || "(empty response)");
        if (lastChunk && lastChunk.dropped_turns > 0) {
          assistantUI.meta.textContent += ` · trimmed ${lastChunk.dropped_turns} older turn(s)`;
        }
        history = [...candidateHistory, { role: "assistant", content: cleanReply }];
      } catch (err) {
        if (err.name === "AbortError") {
          const partial = fullReply.trim();
          assistantUI.bubble.innerHTML = renderMarkdown(partial || "(stopped)");
          if (partial) {
            history = [...candidateHistory, { role: "assistant", content: partial }];
          }
          statusText.textContent = "Stopped";
        } else {
          assistantUI.bubble.textContent = "Error: " + err.message;
          statusText.textContent = "Error";
        }
      } finally {
        activeController = null;
        setBusy(false);
        promptInput.focus();
      }
    }

    settingsBtn.addEventListener("click", () => {
      settingsDrawer.classList.toggle("open");
    });
    resetBtn.addEventListener("click", () => {
      if (activeController) return;
      history = [];
      chatScroll.querySelectorAll(".msg-row").forEach(el => el.remove());
      emptyState.style.display = "block";
      perfText.textContent = "";
      statusText.textContent = "Ready";
      promptInput.focus();
    });
    sendBtn.addEventListener("click", () => sendPrompt(promptInput.value));
    stopBtn.addEventListener("click", () => {
      if (activeController) activeController.abort();
    });
    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendPrompt(promptInput.value);
      }
    });
    promptInput.addEventListener("input", () => {
      promptInput.style.height = "auto";
      promptInput.style.height = Math.min(promptInput.scrollHeight, 180) + "px";
    });
    document.querySelectorAll(".example-btn").forEach(btn => {
      btn.addEventListener("click", () => sendPrompt(btn.dataset.prompt || ""));
    });
    for (const [inp, lbl] of [
      [tempInput, "val-temp"],
      [topPInput, "val-topp"],
      [topKInput, "val-topk"],
      [repInput, "val-rep"],
      [maxTokInput, "val-maxtok"],
    ]) {
      inp.addEventListener("input", () => {
        document.getElementById(lbl).textContent = inp.value;
      });
    }

    loadInfo();
    promptInput.focus();
  </script>
</body>
</html>
"""


def _escape_html_text(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _extract_messages_and_system(
    raw_messages: Any,
    explicit_system: Any,
    default_system: str | None,
) -> tuple[list[dict[str, str]], str | None]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages must be a non-empty list")

    system_parts: list[str] = []
    history: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            raise ValueError("each message must be an object with 'role' and 'content'")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError("message 'role' and 'content' must be strings")
        if role == "system":
            if content.strip():
                system_parts.append(content.strip())
        elif role in {"user", "assistant"}:
            history.append({"role": role, "content": content})
        else:
            raise ValueError(f"unsupported message role: {role!r}")

    if explicit_system is not None:
        if not isinstance(explicit_system, str):
            raise ValueError("system_prompt must be a string or null")
        system_prompt = explicit_system.strip() or None
    elif system_parts:
        system_prompt = "\n\n".join(system_parts)
    else:
        system_prompt = default_system

    return history, system_prompt


def _parse_sampling_params(payload: dict[str, Any], max_seq_len: int) -> dict[str, Any]:
    raw_max_tokens = payload.get("max_new_tokens", payload.get("max_tokens", DEFAULT_MAX_NEW_TOKENS))
    max_new_tokens = int(raw_max_tokens)
    temperature = float(payload.get("temperature", DEFAULT_TEMPERATURE))
    top_k = int(payload.get("top_k", DEFAULT_TOP_K))
    top_p = float(payload.get("top_p", DEFAULT_TOP_P))
    repetition_penalty = float(payload.get("repetition_penalty", DEFAULT_REPETITION_PENALTY))
    seed = payload.get("seed")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if max_new_tokens > max_seq_len:
        max_new_tokens = max_seq_len
    if temperature < 0.0:
        raise ValueError("temperature must be >= 0.0")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0.0, 1.0]")
    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be >= 1.0")
    if seed is not None:
        seed = int(seed)
    return {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "seed": seed,
    }


def _chunk_to_json(chunk: StreamChunk) -> dict[str, Any]:
    return {
        "delta": chunk.delta,
        "done": chunk.done,
        "finish_reason": chunk.finish_reason,
        "prompt_tokens": chunk.prompt_tokens,
        "generated_tokens": chunk.generated_tokens,
        "ttft_ms": round(chunk.ttft_s * 1000.0, 2),
        "elapsed_s": round(chunk.elapsed_s, 4),
        "tokens_per_sec": round(chunk.tokens_per_sec, 2),
        "dropped_turns": chunk.dropped_turns,
    }


class _ChatHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(
        self,
        *args: Any,
        engine: ChatEngine,
        title: str,
        default_system_prompt: str | None,
        **kwargs: Any,
    ) -> None:
        self.engine = engine
        self.title = title
        self.default_system_prompt = default_system_prompt
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP {}: {}", self.address_string(), format % args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("missing Content-Length header")
        length = int(raw_len)
        if length <= 0 or length > 2 * 1024 * 1024:
            raise ValueError("request body must be between 1 byte and 2 MiB")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _begin_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse(self, data: str) -> None:
        frame = f"data: {data}\n\n".encode("utf-8")
        self.wfile.write(frame)
        self.wfile.flush()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            html = _HTML_PAGE.replace("__TITLE__", _escape_html_text(self.title))
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html.encode("utf-8"))
            return
        if path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        if path == "/api/info":
            payload = self.engine.info()
            payload["title"] = self.title
            payload["default_system_prompt"] = self.default_system_prompt or ""
            self._send_json(HTTPStatus.OK, payload)
            return
        if path == "/v1/models":
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.engine.model_name,
                            "object": "model",
                            "owned_by": "pavullmo",
                        }
                    ],
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in {"/api/chat", "/v1/chat/completions"}:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not found: {path}"})
            return

        try:
            payload = self._read_json_body()
            history, system_prompt = _extract_messages_and_system(
                payload.get("messages"),
                payload.get("system_prompt"),
                self.default_system_prompt,
            )
            params = _parse_sampling_params(payload, self.engine.sequence_length)
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return

        generator: torch.Generator | None = None
        if params["seed"] is not None:
            generator = torch.Generator(device=self.engine.device)
            generator.manual_seed(params["seed"])

        if path == "/api/chat":
            self._handle_api_chat(history, system_prompt, params, generator)
            return

        stream = bool(payload.get("stream", False))
        self._handle_openai_chat(history, system_prompt, params, generator, stream=stream)

    def _handle_api_chat(
        self,
        history: list[dict[str, str]],
        system_prompt: str | None,
        params: dict[str, Any],
        generator: torch.Generator | None,
    ) -> None:
        cancel_event = threading.Event()
        stream_iter = self.engine.stream_reply(
            history,
            system_prompt=system_prompt,
            max_new_tokens=params["max_new_tokens"],
            temperature=params["temperature"],
            top_k=params["top_k"],
            top_p=params["top_p"],
            repetition_penalty=params["repetition_penalty"],
            generator=generator,
            cancel_event=cancel_event,
        )
        try:
            first_chunk = next(stream_iter)
        except ValueError as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        except StopIteration:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "empty stream"})
            return

        self._begin_sse()
        try:
            self._write_sse(json.dumps(_chunk_to_json(first_chunk), ensure_ascii=False))
            for chunk in stream_iter:
                self._write_sse(json.dumps(_chunk_to_json(chunk), ensure_ascii=False))
        except (BrokenPipeError, ConnectionResetError):
            cancel_event.set()
        finally:
            cancel_event.set()
            stream_iter.close()

    def _handle_openai_chat(
        self,
        history: list[dict[str, str]],
        system_prompt: str | None,
        params: dict[str, Any],
        generator: torch.Generator | None,
        *,
        stream: bool,
    ) -> None:
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        cancel_event = threading.Event()
        stream_iter = self.engine.stream_reply(
            history,
            system_prompt=system_prompt,
            max_new_tokens=params["max_new_tokens"],
            temperature=params["temperature"],
            top_k=params["top_k"],
            top_p=params["top_p"],
            repetition_penalty=params["repetition_penalty"],
            generator=generator,
            cancel_event=cancel_event,
        )
        try:
            first_chunk = next(stream_iter)
        except ValueError as error:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        except StopIteration:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "empty stream"})
            return

        if not stream:
            try:
                parts = [first_chunk.delta]
                last_chunk = first_chunk
                for chunk in stream_iter:
                    if chunk.delta:
                        parts.append(chunk.delta)
                    last_chunk = chunk
            finally:
                stream_iter.close()
            content = "".join(parts).strip()
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": self.engine.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": last_chunk.finish_reason or "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": last_chunk.prompt_tokens,
                        "completion_tokens": last_chunk.generated_tokens,
                        "total_tokens": last_chunk.prompt_tokens + last_chunk.generated_tokens,
                    },
                },
            )
            return

        self._begin_sse()
        try:
            role_frame = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.engine.model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            self._write_sse(json.dumps(role_frame, ensure_ascii=False))

            def _emit_openai_chunk(chunk: StreamChunk) -> None:
                delta_obj: dict[str, Any] = {"content": chunk.delta} if chunk.delta else {}
                frame = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.engine.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta_obj,
                            "finish_reason": chunk.finish_reason if chunk.done else None,
                        }
                    ],
                }
                self._write_sse(json.dumps(frame, ensure_ascii=False))

            _emit_openai_chunk(first_chunk)
            for chunk in stream_iter:
                _emit_openai_chunk(chunk)
            self._write_sse("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            cancel_event.set()
        finally:
            cancel_event.set()
            stream_iter.close()


class PavullmoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    engine: ChatEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    title: str = "PavuLLMo Chat",
    default_system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> PavullmoHTTPServer:
    """Create a configured multi-threaded HTTP server bound to `host:port`."""
    handler_cls = partial(
        _ChatHTTPHandler,
        engine=engine,
        title=title,
        default_system_prompt=default_system_prompt,
    )
    return PavullmoHTTPServer((host, port), handler_cls)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a fast KV-cached streaming Chat Web UI for PavuLLMo."
    )
    parser.add_argument(
        "model_path",
        type=Path,
        help="Saved run directory (e.g. artifacts/runs/<name>) or direct .pt checkpoint file",
    )
    parser.add_argument(
        "tokenizer",
        type=Path,
        help="Path to SentencePiece tokenizer.model",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Specific checkpoint path (absolute or relative to model_path)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device (default: auto)",
    )
    sys_group = parser.add_mutually_exclusive_group()
    sys_group.add_argument(
        "--system",
        type=str,
        default=None,
        help="Custom default system prompt",
    )
    sys_group.add_argument(
        "--no-default-system",
        action="store_true",
        help="Start with an empty system prompt instead of the default Italian prompt",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile CUDA graph decode acceleration",
    )
    parser.add_argument(
        "--compile-mode",
        default="reduce-overhead",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        help="torch.compile mode for 1-token decode (default: reduce-overhead)",
    )
    parser.add_argument(
        "--title",
        default="PavuLLMo Chat",
        help="Page title displayed in the UI header",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = _select_device(args.device)
    engine = ChatEngine.from_paths(
        args.model_path,
        args.tokenizer,
        checkpoint=args.checkpoint,
        device=device,
        compile_decode=not args.no_compile,
        compile_mode=args.compile_mode,
    )
    default_system = None if args.no_default_system else (args.system or DEFAULT_SYSTEM_PROMPT)
    server = create_server(
        engine,
        host=args.host,
        port=args.port,
        title=args.title,
        default_system_prompt=default_system,
    )
    info = engine.info()
    logger.info(
        "PavuLLMo Chat UI listening on http://{}:{} (model={}, device={}, dtype={}, compiled={})",
        args.host,
        server.server_address[1],
        info["model_name"],
        info["device_name"],
        info["dtype"],
        info["compiled"],
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down PavuLLMo Chat UI")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
