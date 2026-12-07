// Mỗi phiên chỉ có một cuộc gọi. Khi AB cấp id thật, các khung tiếp theo dùng id mới.
export const CALL_PHASE = { ringing_in: "Cuộc gọi đến", ringing_out: "Đang đổ chuông", active: "Đang gọi" };
const END_REASON = {
  glasses_hangup: "Đã cúp máy",
  app_hangup: "Đầu kia đã cúp máy",
  rejected: "Cuộc gọi bị từ chối",
  missed: "Cuộc gọi nhỡ",
  timeout: "Hết thời gian chờ",
  emergency_exhausted: "Chưa liên lạc được người thân",
  peer_disconnect: "Mất kết nối với đầu kia",
  media_timeout: "Mất âm thanh cuộc gọi",
  revoked: "Quyền gọi đã thay đổi",
  busy: "Đầu kia đang bận",
  glasses_offline: "Kính mất kết nối",
  glasses_disconnect: "Kính mất kết nối",
};

export function updateCall(prev, frame) {
  const { call, state, peer, reason } = frame;
  if (!call || (!Object.hasOwn(CALL_PHASE, state) && state !== "ended")) return prev;
  if (state === "ended" && prev && prev.call !== call && !(prev.state === "ringing_out" && prev.call.startsWith("local-"))) return prev;
  const same = prev?.call === call || (prev?.state === "ringing_out" && state !== "ringing_in");
  return { call, state, peer: peer || (same ? prev.peer : ""), reason };
}

export function callText({ peer, state, reason }) {
  const phase = state === "ended" ? (END_REASON[reason] || "Cuộc gọi đã kết thúc") : CALL_PHASE[state];
  return [peer, phase].filter(Boolean).join(" · ");
}
