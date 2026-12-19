#!/usr/bin/env bash
# Bật server kính (cổng 18888, sau Cloudflare tunnel: wss://api.visioncare-host.uk/v2/session).
#   ./run.sh          bật nền, chờ sẵn sàng      ./run.sh stop   tắt      ./run.sh log   xem log
# Bật kèm trang demo https://<IP>:18443 (WEB=0 để bỏ, WEB_PORT=... để đổi cổng); stop tắt cả hai.
# Nối app server (AB): VISIONCARE_HOST_URL=http://127.0.0.1:18001 ./run.sh (thắng dòng trong .env).
# Đổi GPU/cổng: GPU=3 PORT=18888 ./run.sh. Token, khoá đọc từ .env (app tự nạp, không source ở đây).
set -euo pipefail
cd "$(dirname "$0")"
PORT=${PORT:-18888}
LOG=storage/server.log
# Trang demo (demo-web/serve.py, https tự ký cho camera/micro). WEB=0 để không bật.
WEB=${WEB:-1}
WEB_PORT=${WEB_PORT:-18443}
WEB_LOG=storage/demo-web.log
WEB_LOCAL_PORT=${WEB_LOCAL_PORT:-18080}
# Kính có token RIÊNG (VISIONCARE_DEVICE_TOKENS) thì token chung .env bị từ chối (4401) khi xem/đóng vai kính đó:
# trang demo phải mang token riêng. WEB_DEVICE=... để đổi kính, WEB_TOKEN_FILE= (rỗng) để dùng token chung.
WEB_DEVICE=${WEB_DEVICE:-glasses-123}
WEB_TOKEN_FILE=${WEB_TOKEN_FILE-$HOME/.config/seevia/$WEB_DEVICE.token}
WEB_ARGS=()
[ -n "$WEB_TOKEN_FILE" ] && [ -r "$WEB_TOKEN_FILE" ] && WEB_ARGS=(--token-file "$WEB_TOKEN_FILE" --device "$WEB_DEVICE")

case "${1:-start}" in
  stop)
    fuser -k "$WEB_LOCAL_PORT/tcp" >/dev/null 2>&1 || true
    fuser -k "$WEB_PORT/tcp" >/dev/null 2>&1 && echo "Đã tắt trang demo (cổng $WEB_PORT, $WEB_LOCAL_PORT)" || true
    fuser -k "$PORT/tcp" >/dev/null 2>&1 && echo "Đã tắt cổng $PORT" || echo "Không có gì chạy ở cổng $PORT"; exit 0 ;;
  log)  exec tail -f "$LOG" ;;
  start) ;;
  *) echo "Dùng: ./run.sh [start|stop|log]"; exit 1 ;;
esac

if fuser "$PORT/tcp" >/dev/null 2>&1; then echo "Cổng $PORT đang chạy rồi (./run.sh stop để tắt)"; exit 1; fi

# Venv: ưu tiên bản local ~/.venvs-local/seevia; ~/.venvs/seevia là symlink sang NAS /workingspace_aiclub, chỉ dùng
# được khi NAS đã mount. Chọn hẳn một venv: VENV=/đường/dẫn ./run.sh
if [ -z "${VENV:-}" ]; then
  for v in "$HOME/.venvs-local/seevia" "$HOME/.venvs/seevia"; do
    [ -x "$v/bin/python" ] && { VENV=$v; break; }
  done
fi
[ -n "${VENV:-}" ] && [ -x "$VENV/bin/python" ] || { echo "Không thấy venv seevia (~/.venvs-local/seevia hoặc ~/.venvs/seevia; đặt VENV=...)"; exit 1; }
PY="$VENV/bin/python"

# GPU trống nhất (cần ~2 GB); máy dùng chung nên không lùi về CPU.
if [ -z "${GPU:-}" ]; then
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
  [ "$free" -lt 2500 ] && { echo "Không GPU nào trống đủ 2,5 GB (GPU $GPU còn $free MiB)"; exit 1; }
fi

mkdir -p storage
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # code lives in src/
echo "Bật server trên GPU $GPU, cổng $PORT, venv $VENV, log: $LOG"
# Giữ log của tiến trình cũ để còn đối chiếu lỗi sau khi bật lại.
if [ -s "$LOG" ]; then
  mv "$LOG" "$LOG.$(date +%Y%m%d-%H%M%S)" || exit 1
fi
CUDA_VISIBLE_DEVICES=$GPU ONNX_DEVICE=cuda nohup "$PY" -m uvicorn app:app --app-dir src \
  --host 127.0.0.1 --port "$PORT" --loop uvloop --http httptools --ws-max-size 2100000 > "$LOG" 2>&1 &
pid=$!

# Lần đầu ~3 phút (dựng sẵn câu TTS), sau đó ~25 s.
for _ in $(seq 1 300); do
  grep -q "Application startup complete" "$LOG" && break
  kill -0 $pid 2>/dev/null || { echo "Server chết khi khởi động:"; tail -20 "$LOG"; exit 1; }
  sleep 1
done
grep -q "Application startup complete" "$LOG" || { echo "Quá 5 phút chưa sẵn sàng, xem $LOG"; exit 1; }
echo "Sẵn sàng: http://127.0.0.1:$PORT  |  kính: wss://api.visioncare-host.uk/v2/session"
echo "Server lộ ra ngoài qua tunnel — test xong nhớ ./run.sh stop"

if [ "$WEB" = 1 ]; then
  fuser -k "$WEB_PORT/tcp" >/dev/null 2>&1 || true   # bật lại để luôn trỏ đúng server vừa bật
  nohup "$PY" demo-web/serve.py --lan --port "$WEB_PORT" \
    --upstream "http://127.0.0.1:$PORT" "${WEB_ARGS[@]}" > "$WEB_LOG" 2>&1 &
  # Bản http chỉ nghe localhost cho VS Code forward cổng (localhost vẫn cho camera/micro, khỏi cảnh báo chứng chỉ).
  fuser -k "$WEB_LOCAL_PORT/tcp" >/dev/null 2>&1 || true
  nohup "$PY" demo-web/serve.py --port "$WEB_LOCAL_PORT" \
    --upstream "http://127.0.0.1:$PORT" "${WEB_ARGS[@]}" > "$WEB_LOG.local" 2>&1 &
  echo "Trang demo qua VS Code forward: http://localhost:$WEB_LOCAL_PORT"
  for _ in $(seq 1 20); do fuser "$WEB_PORT/tcp" >/dev/null 2>&1 && break; sleep 0.5; done
  if fuser "$WEB_PORT/tcp" >/dev/null 2>&1; then
    echo "Trang demo: https://$(hostname -I | cut -d' ' -f1):$WEB_PORT  (token + mã kính đọc sẵn từ .env, không cần nhập; log: $WEB_LOG)"
  else
    echo "Trang demo không lên, xem $WEB_LOG"
  fi
fi
