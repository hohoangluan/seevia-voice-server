const HAZARD_NAMES = {
  object: "vật chưa rõ",
  person: "người", car: "ô tô", motorcycle: "xe máy", motorbike: "xe máy", bicycle: "xe đạp", bus: "xe buýt", truck: "xe tải",
  tricycle: "xe ba bánh", dog: "chó", chair: "ghế", bench: "ghế dài", plant: "cây", pole: "cột", warning_column: "cọc cảnh báo",
  reflective_cone: "cọc tiêu", spherical_roadblock: "trụ chắn", ashcan: "thùng rác", hydrant: "trụ cứu hỏa",
  fire_hydrant: "trụ cứu hỏa", stop_sign: "biển báo", traffic_light: "đèn giao thông", parking_meter: "trụ đỗ xe",
  bag: "túi", table: "bàn", screen: "màn hình", door: "cửa", stairs: "cầu thang", cabinet: "tủ", bed: "giường", fan: "quạt",
};
const HAZARD_DIR = { left: "bên trái", center: "phía trước", right: "bên phải" };

export const hazardName = (kind) => HAZARD_NAMES[kind] || kind || "vật cản";

export function hazardText({ level, kind, dir }) {
  return `Mức ${level} · ${hazardName(kind)} ${HAZARD_DIR[dir] || ""}`.trim();
}
