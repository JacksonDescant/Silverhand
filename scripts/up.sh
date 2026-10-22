#!/usr/bin/env bash
# Everything she needs on this Mac, restarted together in one terminal (`make up`; `make up BRAIN=dense` picks the
# brain): the brain (`make server`) and LiveKit (`make livekit`) in the background, logging to data/logs/, then her
# voice bot (`make headset`) here in the foreground once both are ready. Whatever of hers is already running is
# stopped first, so this is also the restart. Ctrl-C stops all three.
#
# Each of the three used to be started by hand in its own terminal; with one missing, the headset still shows her,
# but she can't hear or answer (2026-10-22: the voice bot wasn't running).

set -uo pipefail
cd "$(dirname "$0")/.."
LOGS=data/logs
BRAIN_HEALTH=http://127.0.0.1:8080/health  # server/config.yaml brain host and port; answers once the model is loaded
LIVEKIT_PORT=7880                          # server/config.yaml transport.livekit.port
PATTERNS=("server.voice.bot" "scripts.run_brain" "mlx_vlm.server" "livekit-server")
mkdir -p "$LOGS"

stop_all() {
  for pattern in "${PATTERNS[@]}"; do pkill -f "$pattern" 2>/dev/null; done
  for _ in $(seq 20); do  # up to 10 s to exit cleanly
    pgrep -f "server.voice.bot|scripts.run_brain|mlx_vlm.server|livekit-server" >/dev/null || return 0
    sleep 0.5
  done
  for pattern in "${PATTERNS[@]}"; do pkill -9 -f "$pattern" 2>/dev/null; done
}

wait_for() {  # name, seconds, then a command that succeeds once it's ready
  local name=$1 seconds=$2
  shift 2
  for _ in $(seq $((seconds * 2))); do
    if "$@" >/dev/null 2>&1; then
      echo "$name ready"
      return 0
    fi
    sleep 0.5
  done
  echo "$name didn't come up within ${seconds} s. The end of its log:"
  return 1
}

echo "stopping whatever of hers is already running..."
stop_all
trap 'echo; echo "stopping the brain, LiveKit and her voice bot..."; stop_all' EXIT

echo "starting the brain${BRAIN:+ ($BRAIN)} (log: $LOGS/brain.log)"
make --no-print-directory server ${BRAIN:+BRAIN=$BRAIN} > "$LOGS/brain.log" 2>&1 &
echo "starting LiveKit (log: $LOGS/livekit.log)"
make --no-print-directory livekit > "$LOGS/livekit.log" 2>&1 &

wait_for LiveKit 30 nc -z 127.0.0.1 "$LIVEKIT_PORT" || { tail -20 "$LOGS/livekit.log"; exit 1; }
wait_for "the brain" 300 curl -sf "$BRAIN_HEALTH" || { tail -20 "$LOGS/brain.log"; exit 1; }

echo "starting her voice bot. Ctrl-C stops everything."
make --no-print-directory headset
