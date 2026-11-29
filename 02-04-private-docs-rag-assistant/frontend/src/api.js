// api.js - the ONLY file that knows how to talk to the backend.
//
// Analogy: a switchboard operator. Components say "ask this question" or "delete that
// document"; this file knows the phone numbers (URLs) and how to read the replies.
// Keeping all fetch() calls here means that if an endpoint changes, you edit one file.

/** Call the API and return parsed JSON. Throws an Error with a human-readable message on failure. */
export async function request(path, options = {}) {
  const response = await fetch(path, options);

  if (response.status === 204) return null; // "No Content" (e.g. after DELETE): nothing to parse

  let body = null;
  try {
    body = await response.json();
  } catch {
    /* the reply was not JSON; handled below */
  }

  if (!response.ok) {
    // FastAPI sends errors as {"detail": "..."}; for validation errors "detail" is a list.
    const detail = body?.detail;
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
    throw new Error(message || `Request failed (${response.status})`);
  }
  return body;
}

const json = (payload) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload),
});

export const getHealth = () => request("/api/health");
export const getModels = () => request("/api/models");
export const listDocuments = () => request("/api/documents");
export const loadSamples = () => request("/api/documents/samples", { method: "POST" });
export const deleteDocument = (id) => request(`/api/documents/${id}`, { method: "DELETE" });
export const summarize = (docId, model) => request("/api/summarize", json({ doc_id: docId, model }));
export const clearSession = (id) => request(`/api/sessions/${id}`, { method: "DELETE" });

/** Upload a file. We use FormData (multipart) - the browser sets the right headers itself. */
export function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/api/documents", { method: "POST", body: form });
}

/** Ask a question. `payload` = { question, session_id?, model?, grounded?, k? } */
export const ask = (payload) => request("/api/ask", json(payload));
