import type { AssistantResponse } from "@/types/assistant";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  facts?: AssistantResponse["facts"];
  stationName?: string;
  mentions?: string[];
  showRecoveryCurve?: boolean;
  showSpatialMatrix?: boolean;
  timestamp: Date;
}

export const SUGGESTED_QUESTIONS = [
  "Is the groundwater level rising?",
  "What is the 30-day forecast?",
  "How does this compare to district average?",
];

export function extractStationCode(slug: string): string {
  const match = slug.match(/([A-Z]{2}-\d+)/i);
  return match ? match[1].toUpperCase() : slug.split("-").pop()?.toUpperCase() ?? "";
}

export function formatChatTime(date: Date): string {
  const now = new Date();
  const diff = now.getTime() - date.getTime();
  const seconds = Math.floor(diff / 1000);
  if (seconds < 60) return "just now";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  return `${Math.floor(hours / 24)}d ago`;
}

export function shouldShowRecoveryCurve(question: string, answer: string): boolean {
  const keywords = [
    "rising",
    "falling",
    "trend",
    "forecast",
    "recovery",
    "change",
    "trajectory",
    "level",
    "head",
    "recharge",
  ];
  const combined = (question + " " + answer).toLowerCase();
  return keywords.some((k) => combined.includes(k));
}

export function shouldShowSpatialMatrix(question: string, answer: string): boolean {
  const keywords = [
    "compare",
    "district",
    "median",
    "higher",
    "lower",
    "above",
    "below",
    "average",
  ];
  const combined = (question + " " + answer).toLowerCase();
  return keywords.some((k) => combined.includes(k));
}
