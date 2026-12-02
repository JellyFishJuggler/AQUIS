import type { StationListItem } from "@/types/station";

export interface UpAreaPlace {
  name: string;
  aliases: string[];
  districtHint?: string;
  lat: number;
  lon: number;
}

export interface AreaSearchResult {
  id: string;
  label: string;
  sublabel: string;
  lat: number;
  lon: number;
  source: "local" | "nominatim";
}

export interface DistrictMatchResult {
  district: string;
  matchedAlias?: string;
  count: number;
  lat: number;
  lon: number;
  coords: Array<[number, number]>;
}

/**
 * Canonical district alias lookup -> matches official ML dataset district names.
 */
export const DISTRICT_ALIASES: Record<string, string[]> = {
  ALIGARH: ["aligarh", "koil", "khair", "atrauli", "iglas", "jawa"],
  AZAMGARH: ["azamgarh", "lalganj", "mubarakpur", "phulpur", "sagri", "ahiraula"],
  BAGHPAT: ["baghpat", "bagpat", "baraut", "khekra", "chhaprauli"],
  BANDA: ["banda", "tindwara", "baberu", "atarra", "naraini"],
  BAREILLY: ["bareilly", "bareli", "aonla", "baheri", "faridpur", "nawabganj"],
  BUDAUN: ["budaun", "badaun", "badaon", "dataganj", "sahawan", "bisauli", "ujhani"],
  CHITRAKOOT: ["chitrakoot", "karwi", "karvi", "manikpur", "mau", "rajapur"],
  DEORIA: ["deoria", "salempur", "rudrapur", "barhaj", "bhatpar rani"],
  ETAH: ["etah", "awagarh", "jalesar", "aliganj", "marhara"],
  FATEHPUR: ["fatehpur", "bindki", "khaga", "jahanabad"],
  FIROZABAD: ["firozabad", "shikohabad", "tundla", "jasrana", "sirsaganj"],
  GHAZIABAD: ["ghaziabad", "loni", "modinagar", "muradnagar", "indirapuram", "vaishali"],
  GORAKHPUR: ["gorakhpur", "gkp", "bansgaon", "chauri chaura", "sahjanwa", "campierganj"],
  HAMIRPUR: ["hamirpur", "rath", "maudaha", "sumerpur", "sarila"],
  HATHRAS: ["hathras", "mahamaya nagar", "sadabad", "sikandra rao", "sasni"],
  JALAUN: ["jalaun", "orai", "konch", "kalpi", "madhogarh"],
  JAUNPUR: ["jaunpur", "machhlishahr", "shahganj", "kerakat", "badlapur", "mariahu"],
  JHANSI: ["jhansi", "babina", "mauranipur", "garautha", "moth"],
  "KANSIRAM NAGAR": ["kansiram nagar", "kanshiram nagar", "kasganj", "soron", "sahawar", "patiyali"],
  KAUSHAMBI: ["kaushambi", "manjhanpur", "chail", "sirathu", "bharwari"],
  KUSHINAGAR: ["kushinagar", "kushi nagar", "padrauna", "kasia", "fazilnagar", "hatta", "tamkuhi"],
  LALITPUR: ["lalitpur", "talbehat", "mahroni", "pali"],
  MAHARAJGANJ: ["maharajganj", "mahrajganj", "nautanwa", "pharenda", "nichlaul"],
  MAHOBA: ["mahoba", "charkhari", "panwari", "kulapahar", "kabrai"],
  MAINPURI: ["mainpuri", "bhongaon", "karhal", "kishni", "ghiror"],
  MATHURA: ["mathura", "vrindavan", "chhata", "govardhan", "mant", "baldeo"],
  MEERUT: ["meerut", "merrut", "sardhana", "mawana", "daurala", "hastinapur"],
  MIRZAPUR: ["mirzapur", "chunar", "marihan", "vindhyachal", "lalganj"],
  MUZAFFARNAGAR: ["muzaffarnagar", "muzzafarnagar", "mzn", "khatauli", "jansath", "budhana"],
  PRATAPGARH: ["pratapgarh", "bela pratapgarh", "kunda", "patti", "raniganj", "lalganj"],
  SAHARANPUR: ["saharanpur", "deoband", "nakur", "behat", "gangoh"],
  "SANT RAVIDAS NAGAR": ["sant ravidas nagar", "bhadohi", "gyanpur", "aurai", "suriyawan"],
  SHAHJAHANPUR: ["shahjahanpur", "spn", "tilhar", "jalalabad", "puwayan"],
  SHRAWASTI: ["shrawasti", "shravasti", "sravasti", "bhinga", "ikauna"],
  SIDDHARTHNAGAR: ["siddharthnagar", "siddharth nagar", "naugarh", "bansi", "domariyaganj", "itwa"],
  SONBHADRA: ["sonbhadra", "sonebhadra", "robertsganj", "chopan", "myorpur", "renukoot", "duddhi", "obra"],
  VARANASI: ["varanasi", "varansi", "banaras", "benares", "kashi", "harahua", "pindra", "chiraigaon"],
};

/**
 * Major UP cities, districts & metro regions with coordinates for instant local area search.
 */
export const UP_CITY_PLACES: UpAreaPlace[] = [
  { name: "Lucknow", aliases: ["lucknow", "lko", "gomti nagar", "alambagh", "hazratganj", "indira nagar", "chinhat"], lat: 26.8467, lon: 80.9462 },
  { name: "Kanpur", aliases: ["kanpur", "kanpur nagar", "kanpur dehat", "kalyanpur", "swaroop nagar"], lat: 26.4499, lon: 80.3319 },
  { name: "Agra", aliases: ["agra", "tajganj", "sikandra", "fatehabad", "etmadpur"], lat: 27.1767, lon: 78.0081 },
  { name: "Prayagraj (Allahabad)", aliases: ["prayagraj", "allahabad", "civil lines prayagraj", "naini", "phaphamau", "jhusi"], lat: 25.4358, lon: 81.8463 },
  { name: "Noida", aliases: ["noida", "greater noida", "gautam buddha nagar", "gb nagar", "dadri", "jewar"], lat: 28.5355, lon: 77.391 },
  { name: "Ayodhya (Faizabad)", aliases: ["ayodhya", "faizabad", "bikapur", "ruadauli"], lat: 26.7922, lon: 82.1998 },
  { name: "Varanasi (Banaras)", aliases: ["varanasi", "varansi", "banaras", "benares", "kashi", "sarnath"], lat: 25.3176, lon: 82.9739 },
  { name: "Gorakhpur", aliases: ["gorakhpur", "gkp"], lat: 26.7606, lon: 83.3732 },
  { name: "Ghaziabad", aliases: ["ghaziabad", "indirapuram", "vaishali", "modinagar"], lat: 28.6692, lon: 77.4538 },
  { name: "Meerut", aliases: ["meerut", "merrut"], lat: 28.9845, lon: 77.7064 },
  { name: "Bareilly", aliases: ["bareilly", "bareli"], lat: 28.367, lon: 79.4304 },
  { name: "Aligarh", aliases: ["aligarh"], lat: 27.8974, lon: 78.088 },
  { name: "Moradabad", aliases: ["moradabad", "mbd"], lat: 28.8386, lon: 78.7733 },
  { name: "Saharanpur", aliases: ["saharanpur"], lat: 29.968, lon: 77.5552 },
  { name: "Jhansi", aliases: ["jhansi"], lat: 25.4484, lon: 78.5685 },
  { name: "Mathura", aliases: ["mathura", "vrindavan"], lat: 27.4924, lon: 77.6737 },
  { name: "Muzaffarnagar", aliases: ["muzaffarnagar", "muzzafarnagar"], lat: 29.4727, lon: 77.7085 },
  { name: "Sitapur", aliases: ["sitapur", "biswan", "misrikh"], lat: 27.5619, lon: 80.6824 },
  { name: "Hardoi", aliases: ["hardoi", "sandila", "shahabad"], lat: 27.3949, lon: 80.1312 },
  { name: "Unnao", aliases: ["unnao", "shuklaganj", "safipur"], lat: 26.5393, lon: 80.4878 },
  { name: "Raebareli", aliases: ["raebareli", "rae bareli", "lalganj raebareli"], lat: 26.2345, lon: 81.2409 },
  { name: "Barabanki", aliases: ["barabanki", "bara banki", "ramnagar"], lat: 26.9428, lon: 81.3849 },
  { name: "Sultanpur", aliases: ["sultanpur", "kadipur", "lambhua"], lat: 26.2648, lon: 82.0727 },
  { name: "Amethi", aliases: ["amethi", "gauriganj", "musafirkhana"], lat: 26.1541, lon: 81.8142 },
  { name: "Gonda", aliases: ["gonda", "mankapur", "nawabganj gonda"], lat: 27.1339, lon: 81.9619 },
  { name: "Bahraich", aliases: ["bahraich", "nanpara"], lat: 27.5705, lon: 81.5977 },
  { name: "Basti", aliases: ["basti", "harraiya"], lat: 26.814, lon: 82.763 },
  { name: "Lakhimpur Kheri", aliases: ["lakhimpur", "kheri", "lakhimpur kheri", "gola gokarannath"], lat: 27.9462, lon: 80.7787 },
  { name: "Pilibhit", aliases: ["pilibhit", "bisalpur", "puranpur"], lat: 28.6312, lon: 79.8044 },
  { name: "Rampur", aliases: ["rampur", "bilaspur", "milak"], lat: 28.8154, lon: 79.025 },
  { name: "Amroha", aliases: ["amroha", "jp nagar", "jyotiba phule nagar", "gajraula"], lat: 28.9044, lon: 78.4673 },
  { name: "Bijnor", aliases: ["bijnor", "najibabad", "dhampur", "nagina"], lat: 29.3724, lon: 78.1358 },
  { name: "Bulandshahr", aliases: ["bulandshahr", "khurja", "sikandrabad", "anupshahr"], lat: 28.407, lon: 77.8498 },
  { name: "Hapur", aliases: ["hapur", "pilkhuwa", "garhmukteshwar"], lat: 28.7306, lon: 77.7759 },
  { name: "Shamli", aliases: ["shamli", "kairana"], lat: 29.4502, lon: 77.3172 },
  { name: "Sambhal", aliases: ["sambhal", "chandausi"], lat: 28.5844, lon: 78.5718 },
  { name: "Etawah", aliases: ["etawah", "saifai", "bharthana"], lat: 26.7855, lon: 79.0215 },
  { name: "Kannauj", aliases: ["kannauj", "chhibramau"], lat: 27.0514, lon: 79.9137 },
  { name: "Farrukhabad", aliases: ["farrukhabad", "fatehgarh", "kaimganj"], lat: 27.3906, lon: 79.58 },
  { name: "Ghazipur", aliases: ["ghazipur", "saidpur", "zamania"], lat: 25.5878, lon: 83.5783 },
  { name: "Ballia", aliases: ["ballia", "rasra"], lat: 25.758, lon: 84.1487 },
  { name: "Mau", aliases: ["mau", "maunath bhanjan", "ghosi"], lat: 25.9417, lon: 83.5611 },
  { name: "Chandauli", aliases: ["chandauli", "mughalsarai", "ddu nagar"], lat: 25.2584, lon: 83.2712 },
  { name: "Balrampur", aliases: ["balrampur", "tulsipur", "utraul"], lat: 27.4294, lon: 82.1818 },
  { name: "Ambedkar Nagar", aliases: ["ambedkar nagar", "akbarpur", "tanda"], lat: 26.4055, lon: 82.5313 },
  { name: "Auraiya", aliases: ["auraiya", "dibiyapur"], lat: 26.4655, lon: 79.5122 },
  { name: "Kasganj", aliases: ["kasganj", "kansiram nagar"], lat: 27.808, lon: 78.6458 },
  { name: "Bhadohi", aliases: ["bhadohi", "sant ravidas nagar", "gyanpur"], lat: 25.3941, lon: 82.5674 },
  { name: "Orai (Jalaun)", aliases: ["orai", "jalaun", "kalpi"], lat: 25.9912, lon: 79.4525 },
  { name: "Robertsganj (Sonbhadra)", aliases: ["robertsganj", "sonbhadra", "renukoot"], lat: 24.6887, lon: 83.0637 },
];

export function normalizeSearchText(input: string | null | undefined): string {
  if (!input) return "";
  return input
    .toLowerCase()
    .replace(/[_./\\,-]+/g, " ")
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const R = 6371;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function isFuzzyTokenMatch(haystackToken: string, queryToken: string): boolean {
  if (queryToken.length < 3) return haystackToken.startsWith(queryToken);
  if (haystackToken.includes(queryToken)) return true;
  if (Math.abs(haystackToken.length - queryToken.length) > 1) return false;

  // Allow 1 edit distance for minor spelling differences (e.g. varansi/varanasi, bagpat/baghpat)
  let i = 0;
  let j = 0;
  let edits = 0;
  while (i < haystackToken.length && j < queryToken.length) {
    if (haystackToken[i] === queryToken[j]) {
      i++;
      j++;
    } else {
      edits++;
      if (edits > 1) return false;
      if (haystackToken.length > queryToken.length) i++;
      else if (queryToken.length > haystackToken.length) j++;
      else {
        i++;
        j++;
      }
    }
  }
  edits += (haystackToken.length - i) + (queryToken.length - j);
  return edits <= 1;
}

function getDistrictAliasText(district: string): string {
  const key = district.trim().toUpperCase();
  const aliases = DISTRICT_ALIASES[key];
  return aliases ? aliases.join(" ") : "";
}

export function scoreStationMatch(station: StationListItem, query: string): number {
  const qNorm = normalizeSearchText(query);
  if (!qNorm) return 0;

  const nameNorm = normalizeSearchText(station.station);
  const distNorm = normalizeSearchText(station.district);
  const slugNorm = normalizeSearchText(station.slug);
  const aliasNorm = normalizeSearchText(getDistrictAliasText(station.district));

  if (nameNorm === qNorm) return 120;
  if (distNorm === qNorm) return 110;
  if (nameNorm.startsWith(qNorm)) return 95;
  if (distNorm.startsWith(qNorm)) return 88;
  if (nameNorm.includes(qNorm)) return 80;
  if (distNorm.includes(qNorm)) return 72;
  if (slugNorm.includes(qNorm)) return 64;
  if (aliasNorm && aliasNorm.split(" ").some((a) => a === qNorm || a.startsWith(qNorm))) {
    return 60;
  }

  // Multi-token + fuzzy match across all searchable fields combined
  const combined = `${nameNorm} ${distNorm} ${slugNorm} ${aliasNorm}`;
  const hayTokens = combined.split(" ").filter(Boolean);
  const queryTokens = qNorm.split(" ").filter(Boolean);

  if (queryTokens.length > 0) {
    const allTokensMatch = queryTokens.every(
      (qt) =>
        combined.includes(qt) || hayTokens.some((ht) => isFuzzyTokenMatch(ht, qt))
    );
    if (allTokensMatch) return 45 + Math.min(queryTokens.length * 5, 15);
  }

  return 0;
}

export function filterAndRankStations<T extends StationListItem>(
  stations: T[],
  query: string
): T[] {
  const qNorm = normalizeSearchText(query);
  if (!qNorm) return stations;
  return stations
    .map((item) => ({ item, score: scoreStationMatch(item, qNorm) }))
    .filter((entry) => entry.score > 0)
    .sort((a, b) => b.score - a.score)
    .map((entry) => entry.item);
}

export function matchDistricts(
  stations: StationListItem[],
  query: string
): DistrictMatchResult[] {
  const qNorm = normalizeSearchText(query);
  if (!qNorm) return [];

  const grouped = new Map<string, StationListItem[]>();
  for (const s of stations) {
    if (!s.district || s.lat === 0 || s.lon === 0) continue;
    const arr = grouped.get(s.district);
    if (arr) arr.push(s);
    else grouped.set(s.district, [s]);
  }

  const matches: Array<DistrictMatchResult & { score: number }> = [];
  for (const [district, list] of grouped.entries()) {
    const distNorm = normalizeSearchText(district);
    const aliases = DISTRICT_ALIASES[district.trim().toUpperCase()] ?? [];
    let score = 0;
    let matchedAlias: string | undefined;

    if (distNorm === qNorm) score = 100;
    else if (distNorm.startsWith(qNorm)) score = 85;
    else if (distNorm.includes(qNorm)) score = 70;
    else {
      const aliasHit = aliases.find((a) => {
        const an = normalizeSearchText(a);
        return an === qNorm || an.startsWith(qNorm) || isFuzzyTokenMatch(an, qNorm);
      });
      if (aliasHit) {
        score = normalizeSearchText(aliasHit) === qNorm ? 80 : 62;
        if (normalizeSearchText(aliasHit) !== distNorm) {
          matchedAlias = aliasHit;
        }
      } else if (distNorm.split(" ").some((t) => isFuzzyTokenMatch(t, qNorm))) {
        score = 55;
      }
    }

    if (score > 0) {
      const lat = list.reduce((sum, s) => sum + s.lat, 0) / list.length;
      const lon = list.reduce((sum, s) => sum + s.lon, 0) / list.length;
      matches.push({
        district,
        matchedAlias,
        count: list.length,
        lat,
        lon,
        coords: list.map((s) => [s.lat, s.lon]),
        score,
      });
    }
  }

  return matches
    .sort((a, b) => b.score - a.score || b.count - a.count)
    .slice(0, 4)
    .map(({ score: _score, ...rest }) => rest);
}

export function matchBuiltInAreas(query: string): AreaSearchResult[] {
  const qNorm = normalizeSearchText(query);
  if (qNorm.length < 2) return [];

  const scored: Array<AreaSearchResult & { score: number }> = [];
  for (const place of UP_CITY_PLACES) {
    const nameNorm = normalizeSearchText(place.name);
    let score = 0;
    if (nameNorm === qNorm) score = 100;
    else if (nameNorm.startsWith(qNorm)) score = 85;
    else if (nameNorm.includes(qNorm)) score = 70;
    else {
      const aliasHit = place.aliases.find((a) => {
        const an = normalizeSearchText(a);
        return an === qNorm || an.startsWith(qNorm) || an.includes(qNorm) || isFuzzyTokenMatch(an, qNorm);
      });
      if (aliasHit) {
        score = normalizeSearchText(aliasHit) === qNorm ? 90 : 65;
      }
    }

    if (score > 0) {
      scored.push({
        id: `local-${place.name}`,
        label: place.name,
        sublabel: "Uttar Pradesh · City / Area",
        lat: place.lat,
        lon: place.lon,
        source: "local",
        score,
      });
    }
  }

  return scored
    .sort((a, b) => b.score - a.score)
    .slice(0, 4)
    .map(({ score: _s, ...rest }) => rest);
}

/**
 * Online OpenStreetMap Nominatim geocoder scoped to India (biased to Uttar Pradesh bounding box)
 * for any town, village, tehsil, or locality name not in the local index.
 */
export async function geocodeAreaNominatim(
  query: string,
  signal?: AbortSignal
): Promise<AreaSearchResult[]> {
  const trimmed = query.trim();
  if (trimmed.length < 3) return [];

  const params = new URLSearchParams({
    format: "json",
    limit: "4",
    countrycodes: "in",
    viewbox: "76.5,30.6,85.0,23.5",
    q: `${trimmed}, Uttar Pradesh`,
  });

  const res = await fetch(`https://nominatim.openstreetmap.org/search?${params.toString()}`, {
    signal,
    headers: {
      Accept: "application/json",
      "Accept-Language": "en",
      "User-Agent": "AQUIS-Groundwater-Mobile/1.0",
    },
  });

  if (!res.ok) return [];
  const data = (await res.json()) as Array<{
    place_id: number;
    display_name: string;
    lat: string;
    lon: string;
    type?: string;
  }>;

  if (!Array.isArray(data)) return [];
  return data
    .map((item): AreaSearchResult | null => {
      const lat = Number(item.lat);
      const lon = Number(item.lon);
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
      const parts = item.display_name.split(",").map((p) => p.trim());
      return {
        id: `osm-${item.place_id}`,
        label: parts[0] || trimmed,
        sublabel: parts.slice(1, 4).join(", ") || "India",
        lat,
        lon,
        source: "nominatim" as const,
      };
    })
    .filter((x): x is AreaSearchResult => x !== null);
}
