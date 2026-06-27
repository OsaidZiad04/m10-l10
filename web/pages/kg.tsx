import { useState } from "react";
import { useRouter } from "next/router";

import { authFetch } from "../lib/api";
import type { KGResponse } from "../lib/types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type UnsupportedQuestionDetail = {
  reason?: string;
  supported_patterns?: string[];
};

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
    const unsupported = detail as UnsupportedQuestionDetail;

    if (
      unsupported.reason === "unsupported_question" &&
      Array.isArray(unsupported.supported_patterns)
    ) {
      return `Unsupported question. Try one of these patterns: ${unsupported.supported_patterns.join(
        "; ",
      )}`;
    }

    return JSON.stringify(detail);
  }

  return "Something went wrong.";
}

function getColumns(rows: Record<string, unknown>[]): string[] {
  const columns = new Set<string>();

  rows.forEach((row) => {
    Object.keys(row).forEach((key) => columns.add(key));
  });

  return Array.from(columns);
}

function formatCell(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }

  if (typeof value === "object") {
    return JSON.stringify(value);
  }

  return String(value);
}

export default function KgPage() {
  const router = useRouter();

  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<KGResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit() {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await authFetch(`${API_URL}/kg/query`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question }),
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

      const data = (await response.json()) as KGResponse;
      setResult(data);
    } catch {
      setError("Could not reach the backend.");
    } finally {
      setLoading(false);
    }
  }

  const columns = result ? getColumns(result.rows) : [];

  return (
    <main>
      <h1>Knowledge Graph — Recipe Query</h1>

      <p>
        Ask a supported recipe-domain question. The backend maps it to Cypher
        and executes it against the recipe knowledge graph.
      </p>

      <input
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
        placeholder="e.g. Find Sichuan recipes"
      />

      <button onClick={submit} disabled={!question || loading}>
        {loading ? "Asking..." : "Ask"}
      </button>

      {error && (
        <section role="alert">
          <h2>Error</h2>
          <p>{error}</p>
        </section>
      )}

      {result && (
        <section>
          <h2>Generated Cypher</h2>
          <pre>{result.cypher}</pre>

          <h2>Rows</h2>
          <p>Count: {result.count}</p>

          {result.rows.length === 0 ? (
            <p>No rows returned.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  {columns.map((column) => (
                    <th key={column}>{column}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.rows.map((row, rowIndex) => (
                  <tr key={rowIndex} data-testid="kg-row">
                    {columns.map((column) => (
                      <td key={column}>{formatCell(row[column])}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}
    </main>
  );
}