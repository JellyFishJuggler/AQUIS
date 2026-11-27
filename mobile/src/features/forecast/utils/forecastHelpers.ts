import { colors } from "@/constants/colors";

export const CONFIDENCE_COLORS: Record<string, string> = {
  HIGH: colors.positive,
  high: colors.positive,
  DIRECTIONAL: colors.warning,
  directional: colors.warning,
  LOW: colors.negative,
  low: colors.negative,
};

export const DIRECTION_COLORS: Record<string, string> = {
  "expected rise": colors.positive,
  "expected decline": colors.negative,
  stable: colors.textSecondary,
  rising: colors.positive,
  declining: colors.negative,
};

export function formatIstShort(iso: string): string {
  if (!iso) return "—";
  try {
    const d = new Date(iso.replace(" ", "T"));
    const ist = new Date(d.getTime() + 5.5 * 3600 * 1000);
    const dd = ist.getUTCDate();
    const mon = [
      "Jan",
      "Feb",
      "Mar",
      "Apr",
      "May",
      "Jun",
      "Jul",
      "Aug",
      "Sep",
      "Oct",
      "Nov",
      "Dec",
    ][ist.getUTCMonth()];
    const hh = String(ist.getUTCHours()).padStart(2, "0");
    const mm = String(ist.getUTCMinutes()).padStart(2, "0");
    return `${dd} ${mon} ${hh}:${mm} IST`;
  } catch {
    return iso;
  }
}

export function strengthLabel(corr: number): string {
  const abs = Math.abs(corr);
  if (abs >= 0.6) return "strong";
  if (abs >= 0.3) return "moderate";
  return "weak";
}

export function confLevelLabel(forecast: any): string {
  const oc = forecast?.overall_confidence?.level;
  if (oc) return oc.toUpperCase();
  const u = forecast?.uncertainty;
  if (!u) return "LOW";
  if (u < 0.3) return "HIGH";
  if (u < 0.6) return "DIRECTIONAL";
  return "LOW";
}
