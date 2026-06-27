import { useState } from "react";
import { useRouter } from "next/router";

import { authFetch } from "../lib/api";
import type { ExtractResponse } from "../lib/types";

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

export default function ExtractPage() {
  const router = useRouter();

  const [text, setText] = useState("");
  const [result, setResult] = useState<ExtractResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit() {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await authFetch(`${API_URL}/extract`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ text }),
      });

      if (response.status === 401) {
        router.push("/login");
        return;
      }

      if (response.status === 403) {
        setError("Insufficient scope. Your account is not allowed to access this endpoint.");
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

      const data = (await response.json()) as ExtractResponse;
      setResult(data);
    } catch {
      setError("Could not reach the backend.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <h1>Extract — Named Entity Recognition</h1>

      <p>
        Enter recipe-domain or general English text, then extract named entities
        using the FastAPI NLP endpoint.
      </p>

      <textarea
        value={text}
        onChange={(event) => setText(event.target.value)}
        rows={8}
        placeholder="Example: Gordon Ramsay cooked Italian pasta in London."
      />

      <div>
        <button onClick={submit} disabled={!text || loading}>
          {loading ? "Extracting..." : "Extract"}
        </button>
      </div>

      {error && (
        <section role="alert">
          <h2>Error</h2>
          <p>{error}</p>
        </section>
      )}

      {result && (
        <section>
          <h2>Entities</h2>

          {result.entities.length === 0 ? (
            <p>No entities found.</p>
          ) : (
            <ul>
              {result.entities.map((entity, index) => (
                <li
                  key={`${entity.text}-${entity.start}-${entity.end}-${index}`}
                  data-testid="entity-span"
                >
                  <strong>{entity.text}</strong>{" "}
                  <span>({entity.label})</span>{" "}
                  <small>
                    start={entity.start}, end={entity.end}
                  </small>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}
    </main>
  );
}