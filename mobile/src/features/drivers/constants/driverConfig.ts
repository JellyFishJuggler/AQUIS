import { colors } from "@/constants/colors";

export const DRIVER_CONFIG: Record<
  string,
  { label: string; description: string; unit: string; color: string }
> = {
  rain: {
    label: "Rain Accumulation",
    description: "Rainfall (mm) vs Aquifer GWL (mbgl)",
    unit: "mm",
    color: colors.driverRain,
  },
  temp: {
    label: "Air Temperature",
    description: "Ambient temperature (\u00B0C) vs Aquifer GWL",
    unit: "\u00B0C",
    color: colors.driverTemp,
  },
  river_level: {
    label: "River Stage",
    description: "River water level (m) vs Aquifer GWL",
    unit: "m",
    color: colors.driverRiver,
  },
  humidity: {
    label: "Relative Humidity",
    description: "Ambient vapor (%) vs Aquifer GWL",
    unit: "%",
    color: colors.driverHumidity,
  },
  solar: {
    label: "Solar Radiation",
    description: "MODIS Surface (MJ/m\u00B2/day) vs Aquifer GWL",
    unit: "MJ/m\u00B2/d",
    color: colors.driverSolar,
  },
  wind_speed: {
    label: "Surface Wind Speed",
    description: "Anemometer (km/h) vs Aquifer GWL",
    unit: "km/h",
    color: colors.driverWind,
  },
  pressure: {
    label: "Barometric Pressure",
    description: "Atmospheric head (hPa) vs Aquifer GWL",
    unit: "hPa",
    color: colors.driverPressure,
  },
  canal_level: {
    label: "Canal Water Level",
    description: "Canal feeder level (m) vs Aquifer GWL",
    unit: "m",
    color: colors.driverCanal,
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
