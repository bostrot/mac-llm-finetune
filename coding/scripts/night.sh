#!/bin/bash
# Night schedule: the Mac serves the model during the day and trains at night.
# usage: night.sh full|baselines|train
#   full      : at START_H stop SWE-Gym generation -> build the SFT mix -> base-model SWE baseline -> SFT until END_H
#   baselines : at START_H run the base-model SWE baseline -> SFT (resume) until END_H
#   train     : SFT (resume) from now until END_H
# oMLX is stopped only for SFT and restarted (serving model loaded and checked) at the end.
# Every step is logged with a time stamp.
#
# Environment (defaults in brackets):
#   SERVE_MODEL   model served during the day            [Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp]
#   BASE_MODEL    model for the baseline run              [Qwen4-35B-A3B-oQ4e-mtp]
#   TRAIN_MODEL   local folder of the FP16 training base  (required for full/train)
#   TRAIN_PYTHON  python with mlx, mlx-vlm and oMLX       [python3]
#   SFT_INPUTS    extra prep_sft.py inputs (space separated, file.jsonl[:weight]) besides data/gym_train.jsonl and data/commitpack_train.jsonl
#   START_H [17]  END_H [08]  SKIP_SFT [0]
#   OMLX_BASE_URL, OMLX_API_KEY (see om.sh)
set -u
MODE=${1:-train}
HERE=$(cd "$(dirname "$0")" && pwd); C=$(dirname "$HERE"); REPO=$(dirname "$C"); O=$HERE/om.sh
PI=${SERVE_MODEL:-Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp}; Q=${BASE_MODEL:-Qwen4-35B-A3B-oQ4e-mtp}
FP16=${TRAIN_MODEL:-}
PY=${TRAIN_PYTHON:-python3}
START_H=${START_H:-17}; END_H=${END_H:-08}
log(){ echo "$(date '+%m-%d %H:%M') $*"; }
hour(){ date +%H | sed 's/^0//'; }
S=${START_H#0}; E=${END_H#0}
cd "$C" || exit 1
mkdir -p data runs

pi_up(){   # start oMLX if needed, load the serving model, check one answer
  brew services start omlx >/dev/null 2>&1
  for _ in $(seq 1 60); do "$O" GET /v1/models 2>/dev/null | grep -q "$PI" && break; sleep 10; done
  "$O" POST "/admin/api/models/$PI/load" >/dev/null 2>&1
  for _ in $(seq 1 30); do
    r=$("$O" POST /v1/chat/completions "{\"model\":\"$PI\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}],\"max_tokens\":8,\"chat_template_kwargs\":{\"enable_thinking\":false}}" 2>/dev/null)
    echo "$r" | grep -q '"content"' && { log "UP: oMLX up, $PI answering"; return 0; }; sleep 10; done
  log "UP_FAILED"; return 1
}

if [ "$MODE" = full ]; then
  while [ "$(hour)" -lt "$S" ]; do sleep 60; done
  log "stopping generation"; touch "$C/STOP_GEN"
  while pgrep -f swegym_gen >/dev/null; do sleep 20; done
  docker ps -a --format '{{.Names}}' | grep '^gym-' | xargs -r docker rm -f >/dev/null
  python3 scripts/build_gym.py data/gym_train.jsonl runs/gym_* | sed "s/^/$(date '+%H:%M') build_gym /"
  # shellcheck disable=SC2086  # SFT_INPUTS is a space separated list on purpose
  "$PY" scripts/prep_sft.py "$FP16" data/sft_v2.jsonl data/gym_train.jsonl data/commitpack_train.jsonl ${SFT_INPUTS:-} \
      2>/dev/null | tail -1 | sed "s/^/$(date '+%H:%M') prep /"
fi
if [ "$MODE" = baselines ]; then while [ "$(hour)" -lt "$S" ]; do sleep 60; done; fi
if [ "$MODE" = full ] || [ "$MODE" = baselines ]; then
  # base-model baseline with the same agent and tasks. AGENT_EVICT: if something reloads the serving model and
  # oMLX refuses the tested one (HTTP 507), the agent unloads the serving model and reloads the tested one.
  export AGENT_EVICT=$PI
  log "DOWN: unloading $PI for the baseline"
  "$O" POST "/admin/api/models/$PI/unload" >/dev/null; "$O" POST "/admin/api/models/$Q/load" >/dev/null
  KEEP=1 python3 scripts/swe_eval.py "$Q" runs/swe_base >> runs/swe_base.log 2>&1
  log "baseline done: swe $(grep -c '"resolved": true' runs/swe_base.log)/$(grep -c '"id"' runs/swe_base.log)"
  "$O" POST "/admin/api/models/$Q/unload" >/dev/null
fi

# SFT until END_H (resumable; SIGTERM -> checkpoint -> exit)
h=$(hour)
if [ "${SKIP_SFT:-0}" != 1 ] && { [ "$h" -ge "$S" ] || [ "$h" -lt "$E" ]; }; then
  [ -n "$FP16" ] || { log "TRAIN_MODEL is not set"; exit 1; }
  log "DOWN: stopping oMLX for SFT"
  brew services stop omlx >/dev/null 2>&1; sleep 15
  "$PY" "$REPO/train/train_sft.py" --model "$FP16" --data data/sft_v2.jsonl --ckpt runs/sft_v2 --save-every 20 >> runs/sft_v2.log 2>&1 &
  TRAINER=$!
  while kill -0 $TRAINER 2>/dev/null; do
    h=$(hour)
    if [ "$h" -ge "$E" ] && [ "$h" -lt "$S" ]; then log "$END_H:00 reached: pausing SFT"; kill -TERM $TRAINER; wait $TRAINER; break; fi
    sleep 60
  done
  log "SFT: $(grep -E '^step|DONE|PAUSED' runs/sft_v2.log | tail -2 | tr '\n' ' ')"
fi
pi_up
log "NIGHT_DONE"
