import { useState } from "react";
import { useRouter } from "next/router";

import { authFetch } from "../lib/api";
import type { RAGResponse } from "../lib/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

function formatErrorDetail(detail: unknown): string {
  if (typeof detail === "string") {
    return detail;
  }

  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (typeof item === "object" && item !== null && "msg" in item) {
          return String((item as { msg: unknown }).msg);
        }

        return JSON.stringify(item);
      })
      .join("; ");
  }

  if (typeof detail === "object" && detail !== null) {
    return JSON.stringify(detail);
  }

  return "Something went wrong.";
}

function renderAnswerWithCitationMarkers(answer: string) {
  const parts = answer.split(/(\[\d+\])/g);

  return parts.map((part, index) => {
    const match = part.match(/^\[(\d+)\]$/);

    if (!match) {
      return <span key={`${part}-${index}`}>{part}</span>;
    }

    return (
      <sup key={`${part}-${index}`} data-testid="citation-marker">
        {part}
      </sup>
    );
  });
}

export default function RagPage() {
  const router = useRouter();

  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<RAGResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit() {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await authFetch(`${API_URL}/rag/answer`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question, k: 4 }),
      });

      if (response.status === 401) {
        router.push("/login");
        return;
      }

      if (response.status === 403) {
        setError(
          "Insufficient scope. Your account is not allowed to access this endpoint.",
        );
        return;
      }

      if (response.status === 422) {
        const payload = await response.json();
        setError(formatErrorDetail(payload.detail));
        return;
      }

      if (response.status === 503) {
        setError("The backend is starting up — please try again in a moment.");
        return;
      }

      if (!response.ok) {
        setError(`Request failed with status ${response.status}.`);
        return;
      }

      const data = (await response.json()) as RAGResponse;
      setResult(data);
    } catch {
      setError("Could not reach the backend.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <h1>RAG — Cited Answer</h1>

      <p>
        Ask a recipe-domain question. The backend retrieves recipe chunks,
        generates an answer, and refuses when it cannot ground the answer in
        citations.
      </p>

      <input
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
        placeholder="Ask a recipe question..."
      />

      <button onClick={submit} disabled={!question || loading}>
        {loading ? "Answering..." : "Ask"}
      </button>

      {error && (
        <section role="alert">
          <h2>Error</h2>
          <p>{error}</p>
        </section>
      )}

      {result && (
        <section>
          <h2>Answer</h2>
          <p>{renderAnswerWithCitationMarkers(result.answer)}</p>

          <h2>Citations</h2>

          {result.citations.length === 0 ? (
            <p>No citations returned.</p>
          ) : (
            <ul>
              {result.citations.map((citation, index) => (
                <li key={`${citation.chunk_id}-${index}`}>
                  Chunk {citation.chunk_id} — score{" "}
                  {citation.score.toFixed(3)}
                </li>
              ))}
            </ul>
          )}

          <p>Confidence: {result.confidence.toFixed(3)}</p>
        </section>
      )}
    </main>
  );
}