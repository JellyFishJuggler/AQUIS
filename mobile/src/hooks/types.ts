import { ApiRequestError } from "@/services/api/client";
import type { ApiError } from "@/types/assistant";

export interface HookError {
  status: number;
  body: ApiError;
}

export function toHookError(e: unknown): HookError {
  if (e instanceof ApiRequestError) {
    return { status: e.status, body: e.body as ApiError };
  }
  return { status: 0, body: { error: "network error", detail: String(e) } };
}
