// App.jsx - the top-level component. It owns the shared STATE and passes it down.
//
// React in one paragraph: a component is a function that returns what the screen should look
// like for the current state. When state changes (setX is called), React re-runs the function
// and updates only the parts of the page that changed. You never edit the page by hand.
//
// State lives HERE (not in the child components) because two children need it:
//   DocumentsPanel changes the document list; ChatPanel needs to know whether any exist.
// This pattern is called "lifting state up".
import { useCallback, useEffect, useState } from "react";
import * as api from "./api.js";
import DocumentsPanel from "./components/DocumentsPanel.jsx";
import ChatPanel from "./components/ChatPanel.jsx";

export default function App() {
  const [health, setHealth] = useState(null);      // {ollama: bool, missing: [...]}  null = still checking
  const [models, setModels] = useState([]);        // chat models installed in Ollama
  const [defaultModel, setDefaultModel] = useState("");
  const [documents, setDocuments] = useState([]);  // what is in the library
  const [error, setError] = useState("");

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await api.listDocuments());
    } catch (e) {
      setError(e.message);
    }
  }, []);

  // useEffect with [] runs ONCE, after the first render: perfect for "load initial data".
  useEffect(() => {
    api.getHealth().then(setHealth).catch((e) => setError(e.message));
    api.getModels()
      .then((m) => {
        setModels(m.models);
        setDefaultModel(m.default);
      })
      .catch(() => {}); // /api/models fails when Ollama is down; the health banner already explains it
    refreshDocuments();
  }, [refreshDocuments]);

  return (
    <div className="app">
      <header>
        <h1>Private Docs Assistant</h1>
        <p>Ask questions and get summaries from your own documents. Everything runs on this computer.</p>
      </header>

      {/* Banners: tell the user what to fix instead of showing a blank screen. */}
      {health && !health.ollama && <div className="banner error">{health.detail}</div>}
      {health?.ollama && health.missing.length > 0 && (
        <div className="banner error">
          Missing model(s): run {health.missing.map((m) => <code key={m}>ollama pull {m}</code>)} and reload.
        </div>
      )}
      {error && (
        <div className="banner error" role="alert">
          {error} <button onClick={() => setError("")}>Dismiss</button>
        </div>
      )}

      <main>
        <DocumentsPanel
          documents={documents}
          models={models}
          defaultModel={defaultModel}
          onChanged={refreshDocuments}
          onError={setError}
        />
        <ChatPanel
          hasDocuments={documents.length > 0}
          models={models}
          defaultModel={defaultModel}
          onError={setError}
        />
      </main>
    </div>
  );
}
