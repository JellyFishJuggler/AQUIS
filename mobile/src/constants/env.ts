import { Platform } from "react-native";

// ml-build-spec §12.3 — API_BASE points at ML service.
// Set EXPO_PUBLIC_API_URL in .env to override the default.
const DEFAULT_API_BASE =
  Platform.OS === "android"
    ? "http://10.0.2.2:5000"
    : "http://localhost:5000";

export const API_BASE =
  process.env.EXPO_PUBLIC_API_URL || DEFAULT_API_BASE;
export const USE_MOCKS = process.env.EXPO_PUBLIC_USE_MOCKS === "true";
