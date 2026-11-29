// SourceList - "show your working": the exact chunks the answer was based on (Exercise 2).
// <details> is a built-in HTML element: click to expand, no JavaScript needed.
export default function SourceList({ sources }) {
  return (
    <details className="sources">
      <summary>Sources ({sources.length})</summary>
      <ol>
        {sources.map((s) => (
          <li key={s.n}>
            <strong>{s.source}</strong>
            {s.page ? `, page ${s.page}` : ""} · chunk {s.chunk}
            <blockquote>{s.text}</blockquote>
          </li>
        ))}
      </ol>
    </details>
  );
}
