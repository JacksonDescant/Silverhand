#!/usr/bin/env bash
# Everything she needs on this Mac, restarted together in one terminal (`make up`; `make up BRAIN=dense` picks the
# brain): the brain (`make server`) and LiveKit (`make livekit`), logging to data/logs/, then her voice bot
# (`make headset`), whose log shows here, once both are ready. It's also the restart: an earlier `make up` is asked
# to stop first (and stops its own three), then anything of hers started by hand. Ctrl-C stops all three.
#
# Each of the three used to be started by hand in its own terminal; with one missing, the headset still shows her,
# but she can't hear or answer (2026-10-22: the voice bot wasn't running).
#
# Each process gets its own process group (job control), so Ctrl-C reaches only this script, which then stops them
# in order, and it only ever stops its own: a first version stopped processes by name on exit, so two `make up`s
# killed each other's brain, and Ctrl-C reached the brain directly while the bot was still shutting down.

set -uo pipefail
set -m
cd "$(dirname "$0")/.."
LOGS=data/logs
LOCK=$LOGS/up.pid                          # the running `make up`
BRAIN_HEALTH=http://127.0.0.1:8080/health  # server/config.yaml brain host and port; answers once the model is loaded
LIVEKIT_PORT=7880                          # server/config.yaml transport.livekit.port
HERS="server.voice.bot|scripts.run_brain|mlx_vlm.server|livekit-server"
mkdir -p "$LOGS"

gone_within() {  # seconds, pids...: true once none of them is alive
  local tries=$(($1 * 2))
  shift
  for _ in $(seq "$tries"); do
    kill -0 "$@" 2>/dev/null || return 0
    sleep 0.5
  done
  return 1
}

# An earlier `make up`: ask it to stop, and wait while it stops its brain, LiveKit and voice bot.
if [[ -f $LOCK ]] && other=$(<"$LOCK") && [[ $other != "$$" ]] && kill -0 "$other" 2>/dev/null; then
  echo "stopping the \`make up\` already running (pid $other)..."
  kill -TERM "$other"
  gone_within 30 "$other" || { echo "it didn't stop; stop it with Ctrl-C in its terminal"; exit 1; }
fi
# Anything of hers started by hand (`make server`, `make livekit`, `make headset`).
if pgrep -f "$HERS" >/dev/null; then
  echo "stopping what of hers was started by hand..."
  pkill -TERM -f "$HERS"
  sleep 2
  pkill -KILL -f "$HERS" 2>/dev/null
fi
echo $$ >"$LOCK"

GROUPS_RUNNING=()  # each process's group, to stop it and everything it started
cleanup() {
  trap - EXIT INT TERM
  echo
  echo "stopping her voice bot, the brain and LiveKit..."
  local group
  for group in "${GROUPS_RUNNING[@]}"; do kill -TERM -- "-$group" 2>/dev/null; done
  if ! gone_within 15 "${GROUPS_RUNNING[@]}"; then
    for group in "${GROUPS_RUNNING[@]}"; do kill -KILL -- "-$group" 2>/dev/null; done
  fi
  [[ $(<"$LOCK") == "$$" ]] && rm -f "$LOCK"
  exit 0
}
trap cleanup EXIT INT TERM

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

echo "starting the brain${BRAIN:+ ($BRAIN)} (log: $LOGS/brain.log)"
make --no-print-directory server ${BRAIN:+BRAIN=$BRAIN} >"$LOGS/brain.log" 2>&1 </dev/null &
GROUPS_RUNNING+=($!)
echo "starting LiveKit (log: $LOGS/livekit.log)"
make --no-print-directory livekit >"$LOGS/livekit.log" 2>&1 </dev/null &
GROUPS_RUNNING+=($!)

wait_for LiveKit 30 nc -z 127.0.0.1 "$LIVEKIT_PORT" || { tail -20 "$LOGS/livekit.log"; exit 1; }
wait_for "the brain" 300 curl -sf "$BRAIN_HEALTH" || { tail -20 "$LOGS/brain.log"; exit 1; }

echo "starting her voice bot. Ctrl-C stops everything."
make --no-print-directory headset </dev/null &
BOT=$!
GROUPS_RUNNING+=("$BOT")
wait "$BOT"  # until it exits on its own, or a signal runs cleanup
