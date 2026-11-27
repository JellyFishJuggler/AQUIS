export const DRIVER_CONFIG: Record<
  string,
  { label: string; description: string; unit: string; color: string }
> = {
  rain: {
    label: "Rain Accumulation",
    description: "Rainfall (mm) vs Aquifer GWL (mbgl)",
    unit: "mm",
    color: "#3B82F6",
  },
  temp: {
    label: "Air Temperature",
    description: "Ambient temperature (\u00B0C) vs Aquifer GWL",
    unit: "\u00B0C",
    color: "#EF4444",
  },
  river_level: {
    label: "River Stage",
    description: "River water level (m) vs Aquifer GWL",
    unit: "m",
    color: "#0EA5E9",
  },
  humidity: {
    label: "Relative Humidity",
    description: "Ambient vapor (%) vs Aquifer GWL",
    unit: "%",
    color: "#8B5CF6",
  },
  solar: {
    label: "Solar Radiation",
    description: "MODIS Surface (MJ/m\u00B2/day) vs Aquifer GWL",
    unit: "MJ/m\u00B2/d",
    color: "#F59E0B",
  },
  wind_speed: {
    label: "Surface Wind Speed",
    description: "Anemometer (km/h) vs Aquifer GWL",
    unit: "km/h",
    color: "#6366F1",
  },
  pressure: {
    label: "Barometric Pressure",
    description: "Atmospheric head (hPa) vs Aquifer GWL",
    unit: "hPa",
    color: "#14B8A6",
  },
  canal_level: {
    label: "Canal Water Level",
    description: "Canal feeder level (m) vs Aquifer GWL",
    unit: "m",
    color: "#06B6D4",
  },
};

export interface DriverInfo {
  key: string;
  label: string;
  description: string;
  unit: string;
  color: string;
  pairedCount: number;
  corr: number | null;
  pValue: number | null;
  n: number | null;
}

export interface PairedPoint {
  time: string;
  ts: number;
  gwl: number;
  driver: number;
}
