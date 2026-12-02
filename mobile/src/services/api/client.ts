import { API_BASE } from "@/constants/env";

const FETCH_TIMEOUT_MS = 30_000;

export class ApiRequestError extends Error {
  status: number;
  body: unknown;
  constructor(status: number, body: unknown) {
    super(`API ${status}`);
    this.status = status;
    this.body = body;
  }
}

function parseSafeJson<T>(raw: string): T {
  // Flask / Python may emit bare NaN or Infinity; sanitize to null before JSON.parse
  const sanitized = raw.replace(/:\s*(-?Infinity|NaN)\b/g, ": null");
  return JSON.parse(sanitized) as T;
}

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      let body: unknown = {};
      if (text) {
        try {
          body = parseSafeJson<unknown>(text);
        } catch {
          body = { error: text };
        }
      }
      throw new ApiRequestError(res.status, body);
    }
    const text = await res.text();
    return parseSafeJson<T>(text);
  } finally {
    clearTimeout(timer);
  }
}
