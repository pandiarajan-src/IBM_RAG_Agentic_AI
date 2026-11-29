// DocumentsPanel - the library: upload, list, summarise, delete.
import { useState } from "react";
import * as api from "../api.js";

export default function DocumentsPanel({ documents, onChanged, onError, defaultModel }) {
  const [busy, setBusy] = useState("");        // text describing the slow thing in progress ("" = idle)
  const [summary, setSummary] = useState(null); // {filename, summary, chunks_used} of the last summary

  // One helper wraps every slow action: show "busy", run it, report errors, refresh the list.
  // (try/finally guarantees the busy label is cleared even when something fails.)
  async function run(label, action) {
    setBusy(label);
    try {
      await action();
      await onChanged();
    } catch (e) {
      onError(e.message);
    } finally {
      setBusy("");
    }
  }

  const onUpload = (event) => {
    const file = event.target.files[0];
    event.target.value = ""; // allow choosing the same file again later
    if (file) run(`Reading ${file.name}…`, () => api.uploadDocument(file));
  };

  const onSummarise = (doc) =>
    run(`Summarising ${doc.filename}… (one model call per chunk, this can take a minute)`, async () => {
      setSummary(null);
      setSummary(await api.summarize(doc.id, undefined)); // undefined = use the server's default model
    });

  return (
    <section className="panel" aria-label="Documents">
      <h2>Documents</h2>

      <div className="actions">
        <label className="button">
          Upload file
          <input type="file" accept=".txt,.md,.pdf" onChange={onUpload} hidden disabled={!!busy} />
        </label>
        <button onClick={() => run("Loading samples…", api.loadSamples)} disabled={!!busy}>
          Load sample documents
        </button>
      </div>
      <p className="hint">Accepted: .txt, .md, .pdf (max 10 MB)</p>

      {busy && <p className="busy" role="status">{busy}</p>}

      {documents.length === 0 ? (
        <p className="empty">No documents yet. Upload one, or load the Innovatech samples.</p>
      ) : (
        <ul className="doc-list">
          {documents.map((doc) => (
            <li key={doc.id}>
              <div>
                <strong>{doc.filename}</strong>
                <small>{doc.chunks} chunks</small>
              </div>
              <div className="row">
                <button onClick={() => onSummarise(doc)} disabled={!!busy}>Summarise</button>
                <button className="danger" onClick={() => run("Removing…", () => api.deleteDocument(doc.id))} disabled={!!busy}>
                  Remove
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}

      {summary && (
        <article className="summary">
          <h3>Summary of {summary.filename}</h3>
          {/* whiteSpace: pre-wrap keeps the model's line breaks and bullet points */}
          <p style={{ whiteSpace: "pre-wrap" }}>{summary.summary}</p>
          <small>Read {summary.chunks_used} chunks with {summary.model || defaultModel}</small>
        </article>
      )}
    </section>
  );
}
