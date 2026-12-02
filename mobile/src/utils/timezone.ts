import { formatInTimeZone } from "date-fns-tz";

const IST = "Asia/Kolkata";

/**
 * Parse an ISO timestamp (always UTC) and format for IST display.
 * All backend timestamps are UTC — this is the ONLY place to convert.
 */

/** "5 Sep 2026, 18:00" IST */
export function formatIstDateTime(iso: string): string {
  return formatInTimeZone(new Date(iso), IST, "d MMM yyyy, HH:mm");
}

/** "5 Sep 2026" IST */
export function formatIstDate(iso: string): string {
  return formatInTimeZone(new Date(iso), IST, "d MMM yyyy");
}

/** "5 Sep" IST — short for chart labels */
export function formatIstShort(iso: string): string {
  return formatInTimeZone(new Date(iso), IST, "d MMM");
}

/** "5 Sep 18:00 IST" — used in sync & anchor timestamps */
export function formatIstTimestamp(iso: string): string {
  if (!iso) return "—";
  try {
    const normalized = iso.includes("T") ? iso : iso.replace(" ", "T");
    return `${formatInTimeZone(new Date(normalized), IST, "d MMM HH:mm")} IST`;
  } catch {
    return iso;
  }
}

/** "2h ago" relative time (accepts ISO string or Date) */
export function formatRelativeTime(input: string | Date): string {
  if (!input) return "—";
  const ts = input instanceof Date ? input.getTime() : new Date(input).getTime();
  if (isNaN(ts)) return "—";
  const diff = Date.now() - ts;
  if (diff < 60_000) return "just now";
  if (diff < 3_600_000) return `${Math.floor(diff / 60_000)}m ago`;
  if (diff < 86_400_000) return `${Math.floor(diff / 3_600_000)}h ago`;
  return `${Math.floor(diff / 86_400_000)}d ago`;
}

/** "Thursday, 5 September 2026" IST — greeting header */
export function formatIstFullDate(iso: string): string {
  return formatInTimeZone(new Date(iso), IST, "EEEE, d MMMM yyyy");
}

/** "18:00" IST */
export function formatIstTime(iso: string): string {
  return formatInTimeZone(new Date(iso), IST, "HH:mm");
}
