// ChatPanel - the conversation: messages, a question box, and the settings that let you
// experiment (model, grounded on/off).
import { useEffect, useRef, useState } from "react";
import * as api from "../api.js";
import SourceList from "./SourceList.jsx";

export default function ChatPanel({ hasDocuments, models, defaultModel, onError }) {
  const [messages, setMessages] = useState([]);   // [{role, content, sources?}]
  const [question, setQuestion] = useState("");
  const [sessionId, setSessionId] = useState(null); // the server's memory key; null = brand-new conversation
  const [model, setModel] = useState("");           // "" = server default
  const [grounded, setGrounded] = useState(true);
  const [thinking, setThinking] = useState(false);
  const bottom = useRef(null);

  // Whenever messages change, scroll the newest one into view.
  useEffect(() => {
    bottom.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [messages, thinking]);

  async function send(event) {
    event.preventDefault(); // a <form> submit would otherwise reload the page
    const text = question.trim();
    if (!text || thinking) return;

    setMessages((m) => [...m, { role: "user", content: text }]); // show the question immediately
    setQuestion("");
    setThinking(true);
    try {
      const reply = await api.ask({
        question: text,
        session_id: sessionId || undefined,
        model: model || undefined,
        grounded,
      });
      setSessionId(reply.session_id); // keep it: the next question continues THIS conversation
      setMessages((m) => [
        ...m,
        { role: "assistant", content: reply.answer, sources: reply.sources, standalone: reply.standalone_question, text },
      ]);
    } catch (e) {
      onError(e.message);
    } finally {
      setThinking(false);
    }
  }

  async function newConversation() {
    if (sessionId) await api.clearSession(sessionId).catch(() => {});
    setSessionId(null);
    setMessages([]);
  }

  return (
    <section className="panel chat" aria-label="Chat">
      <h2>Ask</h2>

      <div className="settings">
        <label>
          Model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="">Default ({defaultModel || "…"})</option>
            {models.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
        </label>
        <label title="ON: the model must answer only from your documents, or say it does not know. OFF: naive prompt (Step 4).">
          <input type="checkbox" checked={grounded} onChange={(e) => setGrounded(e.target.checked)} />
          Grounded answers
        </label>
        <button onClick={newConversation} disabled={messages.length === 0}>New conversation</button>
      </div>

      <div className="messages" aria-live="polite">
        {messages.length === 0 && (
          <p className="empty">
            Try: “What is the mobile phone policy?”, then “Can I eat in company vehicles?”, then a follow-up like “What am I
            not allowed to do while driving?”
          </p>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`bubble ${m.role}`}>
            <p style={{ whiteSpace: "pre-wrap" }}>{m.content}</p>
            {/* Show how the follow-up was rewritten by the memory step, only when it actually changed. */}
            {m.standalone && m.standalone !== m.text && <small className="rewritten">Searched for: “{m.standalone}”</small>}
            {m.sources?.length > 0 && <SourceList sources={m.sources} />}
          </div>
        ))}
        {thinking && <div className="bubble assistant thinking" role="status">Thinking…</div>}
        <div ref={bottom} />
      </div>

      <form onSubmit={send} className="ask-form">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={hasDocuments ? "Ask about your documents…" : "Load a document first"}
          disabled={!hasDocuments || thinking}
          maxLength={2000}
          aria-label="Your question"
        />
        <button type="submit" disabled={!hasDocuments || thinking || !question.trim()}>Send</button>
      </form>
    </section>
  );
}
