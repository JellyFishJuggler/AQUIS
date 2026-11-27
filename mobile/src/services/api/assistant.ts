import { USE_MOCKS } from "@/constants/env";
import type { AssistantRequest, AssistantResponse } from "@/types/assistant";
import { apiFetch } from "./client";
import { getMockAssistantResponse } from "./mocks/assistant";

export async function postAssistantChat(
  req: AssistantRequest
): Promise<AssistantResponse> {
  if (USE_MOCKS) {
    return getMockAssistantResponse(req.question, req.station);
  }
  return apiFetch<AssistantResponse>("/assistant/chat", {
    method: "POST",
    body: JSON.stringify(req),
  });
}
