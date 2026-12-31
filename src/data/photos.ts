// photos.ts - how the photographs are laid out. The photographs themselves are
// rows of frames.json (`npm run photos` adds to it).
//
// A photograph is always shown whole and a row shares one height. ROWS says
// which frames stand side by side; a frame that is not named here is still
// shown, in rows of three at the end of its place.
import data from "./frames.json";
import { t, type L } from "../config/i18n";

export interface Photo {
  frame: string;
  full: string;
  thumb: string;
  width: number;
  height: number;
  place: L;
}

/** Opens the photos page, across the whole width. */
const OPENING = "6560";
/** The strip on the home page. */
const HOME = ["6381", "7098", "5597", "4108"];

const ROWS = [
  ["6381", "6706", "6674"],
  ["6862", "6836"],
  ["7125", "7098"],
  ["5597", "5317", "5636"],
  ["3921", "4108", "3925"],
  ["4052", "3658"],
];

const all: Photo[] = data.map((f) => ({
  frame: f.frame,
  full: f.src,
  thumb: f.src.replace("/img/g/", "/img/g/thumb/"),
  width: f.width,
  height: f.height,
  place: t(f.place, f.placeZh?.trim() || f.place),
}));

const find = (frame: string): Photo => {
  const photo = all.find((p) => p.frame === frame);
  if (!photo) throw new Error(`photos.ts names frame ${frame}, which is not in frames.json`);
  return photo;
};

export const opening = find(OPENING);
export const homeRow = HOME.map(find);

export const places: { name: L; rows: Photo[][] }[] = [];
const spread = (name: L) => {
  let place = places.find((p) => p.name.en === name.en);
  if (!place) places.push((place = { name, rows: [] }));
  return place;
};
for (const row of ROWS.map((r) => r.map(find))) spread(row[0].place).rows.push(row);

const named = new Set([OPENING, ...ROWS.flat()]);
for (const photo of all.filter((p) => !named.has(p.frame))) {
  const { rows } = spread(photo.place);
  const last = rows.at(-1);
  if (last && last.length < 3 && last.every((p) => !named.has(p.frame))) last.push(photo);
  else rows.push([photo]);
}
