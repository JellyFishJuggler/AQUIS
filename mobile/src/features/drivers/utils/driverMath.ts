import type { PairedPoint } from "../constants/driverConfig";

function mean(arr: number[]): number {
  if (arr.length === 0) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function stddev(arr: number[]): number {
  if (arr.length < 2) return 1;
  const m = mean(arr);
  const variance =
    arr.reduce((sum, v) => sum + (v - m) * (v - m), 0) / (arr.length - 1);
  return Math.sqrt(variance) || 1;
}

export function zScoreNormalize(values: number[]): number[] {
  const m = mean(values);
  const s = stddev(values);
  if (s === 0) return values.map(() => 0);
  return values.map((v) => (v - m) / s);
}

export function getPairedData(points: any[], driverKey: string): PairedPoint[] {
  const paired: PairedPoint[] = [];
  for (const pt of points) {
    const gwl = pt.gwl;
    const drv = pt[driverKey];
    if (
      gwl != null &&
      typeof gwl === "number" &&
      !isNaN(gwl) &&
      drv != null &&
      typeof drv === "number" &&
      !isNaN(drv)
    ) {
      const ts = new Date(pt.time).getTime();
      if (!isNaN(ts)) {
        paired.push({ time: pt.time, ts, gwl, driver: drv });
      }
    }
  }
  paired.sort((a, b) => a.ts - b.ts);
  return paired;
}
