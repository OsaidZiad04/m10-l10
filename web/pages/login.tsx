import { FormEvent, useState } from "react";
import { useRouter } from "next/router";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

type LoginResponse = {
  access_token: string;
  token_type: string;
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
    return JSON.stringify(detail);
  }

  return "Login failed.";
}

export default function LoginPage() {
  const router = useRouter();

  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("admin");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    setLoading(true);
    setError("");

    try {
      const response = await fetch(`${API_URL}/auth/login`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          username,
          password,
        }),
      });

      if (response.status === 401) {
        setError("Invalid username or password.");
        return;
      }

      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        setError(
          payload && "detail" in payload
            ? formatErrorDetail(payload.detail)
            : `Login failed with status ${response.status}.`,
        );
        return;
      }

      const data = (await response.json()) as LoginResponse;

      if (!data.access_token) {
        setError("Login succeeded, but the backend did not return a token.");
        return;
      }

      localStorage.setItem("access_token", data.access_token);
      await router.push("/extract");
    } catch {
      setError("Could not reach the backend. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main>
      <h1>Login</h1>

      <p>
        Sign in to receive a JWT access token. The frontend will use this token
        on protected API calls.
      </p>

      <form onSubmit={submit}>
        <div>
          <label htmlFor="username">Username</label>
          <input
            id="username"
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            autoComplete="username"
          />
        </div>

        <div>
          <label htmlFor="password">Password</label>
          <input
            id="password"
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete="current-password"
          />
        </div>

        <button type="submit" disabled={!username || !password || loading}>
          {loading ? "Signing in..." : "Sign in"}
        </button>
      </form>

      {error && (
        <section role="alert">
          <h2>Error</h2>
          <p>{error}</p>
        </section>
      )}
    </main>
  );
}