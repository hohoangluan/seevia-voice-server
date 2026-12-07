const HAZARD_NAMES = { person: "người", car: "ô tô", motorcycle: "xe máy", bicycle: "xe đạp", bus: "xe buýt", truck: "xe tải", dog: "chó" };
const HAZARD_DIR = { left: "bên trái", center: "phía trước", right: "bên phải" };

export function hazardText({ level, kind, dir }) {
  const name = HAZARD_NAMES[kind] || kind || "vật cản";
  return `Mức ${level} · ${name} ${HAZARD_DIR[dir] || ""}`.trim();
}
