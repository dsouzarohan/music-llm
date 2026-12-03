#!/usr/bin/env bash
# Drives a Lightning.ai Studio for training. See docs/lightning.md.
#
#   scripts/lightning.sh start [machine]          start the Studio (default MACHINE, on-demand, not interruptible)
#   scripts/lightning.sh switch <machine>         move the Studio to another machine (CPU, A100_80GB, ...)
#   scripts/lightning.sh setup [--verify]         wait for SSH and the disk restore, update the repo to BRANCH,
#                                                 install deps, check GPU and corpus; --verify also runs the gate
#   scripts/lightning.sh build [flags]            rebuild the corpus from ~/data/music, detached (scripts/build-corpus.sh;
#                                                 RESUME=1 continues an interrupted extraction)
#   scripts/lightning.sh push <local dir>...      copy local folders into ~/data/<name> on the Studio (tar over SSH)
#   scripts/lightning.sh train <config> [flags]   launch train.py detached; runs in ~/data/runs
#   scripts/lightning.sh queue <queue file>...    run queue files in order (scripts/queue.sh) detached
#   scripts/lightning.sh logs [n]                 tail the latest training log
#   scripts/lightning.sh status                   nvidia-smi and the training processes
#   scripts/lightning.sh fetch <remote> <local>   download a file or folder from the Studio (scp -r)
#   scripts/lightning.sh ssh [command]            shell on the Studio, or run one command there
#   scripts/lightning.sh stop                     stop the Studio (billing stops; its disk stays)
#
# Env: STUDIO (default music-llm), TEAMSPACE (default pi-y227c/pi-lightning), MACHINE (default A100_80GB),
# BRANCH (default master), LIGHTNING_SSH (the Studio's SSH login, from its "Connect via SSH" dialog).
# The Studio's home (/teamspace/studios/this_studio) is persistent; /tmp and system paths are not.
set -euo pipefail

STUDIO="${STUDIO:-music-llm}"
TEAMSPACE="${TEAMSPACE:-pi-y227c/pi-lightning}"
MACHINE="${MACHINE:-A100_80GB}"
BRANCH="${BRANCH:-master}"
SSH_HOST="${LIGHTNING_SSH:-s_01m8kdq98gexa97pk42y6w3vyz@ssh.lightning.ai}"
REPO_URL="https://github.com/dsouzarohan/music-llm.git"
HOME_DIR="/teamspace/studios/this_studio"
REPO="$HOME_DIR/music-llm"
DATA="${STUDIO_DATA:-$HOME_DIR/data}"
RUNS="$DATA/runs"
LOGS="$DATA/logs"
PY="$REPO/.venv/bin/python"

STUDIO_ARGS=(--name "$STUDIO" --teamspace "$TEAMSPACE")
LIGHTNING_PY="${LIGHTNING_PY:-$HOME/.local/share/uv/tools/lightning-sdk/bin/python}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o LogLevel=ERROR)

remote() {
  # remote <timeout_s> <bash command>: runs a shell command on the Studio, streams output, propagates failure
  ssh "${SSH_OPTS[@]}" "$SSH_HOST" "timeout $1 bash -c $(printf %q "$2")"
}

wait_ssh() {
  for _ in $(seq 60); do
    ssh "${SSH_OPTS[@]}" "$SSH_HOST" true 2>/dev/null && return 0
    sleep 10
  done
  echo "No SSH to $SSH_HOST after 10 min. Is the Studio running? scripts/lightning.sh start" >&2
  exit 1
}

studio_sdk() {
  # studio_sdk start|switch <machine>: through the SDK, which accepts machines the CLI hides (A100_80GB)
  "$LIGHTNING_PY" - "$1" "$2" "$STUDIO" "$TEAMSPACE" <<'PY'
import sys
from lightning_sdk import Machine, Studio
action, machine, name, teamspace = sys.argv[1:]
org, ts = teamspace.split("/", 1)
studio = Studio(name=name, teamspace=ts, org=org, create_ok=False)
m = getattr(Machine, machine)
studio.start(m, interruptible=False) if action == "start" else studio.switch_machine(m, interruptible=False)
print(f"{name}: {studio.status} on {studio.machine}")
PY
}

launch() {
  # launch <command run in $REPO>: detached, log in $LOGS
  remote 30 "mkdir -p $RUNS $LOGS && cd $REPO && log=$LOGS/train_\$(date +%Y%m%d_%H%M%S).log && \
    { nohup $1 > \$log 2>&1 < /dev/null & } && echo started pid \$! log \$log"
}

cmd="${1:-}"
shift || true

case "$cmd" in
  start)
    studio_sdk start "${1:-$MACHINE}"
    ;;
  switch)
    studio_sdk switch "${1:?usage: scripts/lightning.sh switch <machine>}"
    ;;
  stop)
    lightning studio stop "${STUDIO_ARGS[@]}"
    ;;
  setup)
    wait_ssh
    echo "== repo ($BRANCH)"
    remote 120 "if [ -d $REPO/.git ]; then cd $REPO && git fetch -q origin && git checkout -q $BRANCH && git reset -q --hard origin/$BRANCH; \
      else git clone -q -b $BRANCH $REPO_URL $REPO; fi && mkdir -p $DATA && ln -sfn $DATA $REPO/data && cd $REPO && git log --oneline -1"
    # After a start or switch the persistent disk restores files in the background; a half-restored .venv fails imports
    echo "== waiting for the disk restore"
    remote 900 "cd $REPO && [ ! -d .venv ] || until $PY -c 'import torch, miditok' 2>/dev/null; do \
      echo \"  .venv: \$(find .venv -type f | wc -l) files so far\"; sleep 30; done"
    echo "== deps"
    remote 900 "cd $REPO && scripts/setup.sh 2>&1 | tail -1"
    echo "== GPU"
    remote 60 "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo 'no GPU (CPU machine)'; \
      $PY -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())'"
    echo "== corpus"
    # expected counts come from the build record, so a half-restored disk is waited for
    remote 600 "rec=$DATA/tokenized/config/corpus.json; \
      [ -f \$rec ] || { echo 'no corpus in $DATA/tokenized: run scripts/lightning.sh build'; exit 0; }; \
      want() { $PY -c \"import json; print(json.load(open('\$rec'))['files']['\$1'])\"; }; \
      wt=\$(want train_tokenized); wv=\$(want val_tokenized); \
      count() { find $DATA/tokenized/\$1 -name '*.json' 2>/dev/null | wc -l; }; \
      for _ in \$(seq 20); do t=\$(count train-aug); v=\$(count val); \
        [ \$t -ge \$wt ] && [ \$v -ge \$wv ] && break; echo \"  restoring: \$t/\$wt train, \$v/\$wv val\"; sleep 30; done; \
      echo \"\$t train / \$v val files (record: \$wt / \$wv), built at \$($PY -c \"import json; print(json.load(open('\$rec'))['git_commit'][:7])\")\""
    if [[ "${1:-}" == "--verify" ]]; then
      echo "== scripts/verify.sh"
      remote 900 "cd $REPO && scripts/verify.sh -q 2>&1 | tail -3"
    fi
    ;;
  build)
    flags=""; if [[ $# -gt 0 ]]; then flags=$(printf ' %q' "$@"); fi
    # RESUME and JOBS pass through to build-corpus.sh (JOBS defaults to the Studio's CPU count)
    launch "env PYTHON=$PY RESUME=${RESUME:-0} ${JOBS:+JOBS=$JOBS} scripts/build-corpus.sh$flags"
    ;;
  push)
    [[ $# -ge 1 ]] || { echo "usage: scripts/lightning.sh push <local dir>..." >&2; exit 2; }
    wait_ssh
    for dir in "$@"; do
      dir="${dir%/}"
      echo "== $dir -> $DATA/$(basename "$dir") ($(du -sh "$dir" | cut -f1))"
      # COPYFILE_DISABLE stops macOS tar adding ._ resource-fork files
      COPYFILE_DISABLE=1 tar --no-xattrs -C "$(dirname "$dir")" -cf - "$(basename "$dir")" \
        | ssh "${SSH_OPTS[@]}" "$SSH_HOST" "mkdir -p $DATA && tar -C $DATA -xf - && \
            echo \$(find $DATA/$(basename "$dir") -type f | wc -l) files in $DATA/$(basename "$dir")"
    done
    ;;
  train)
    config="${1:?usage: scripts/lightning.sh train <config.toml> [train.py flags]}"
    shift
    flags=""; if [[ $# -gt 0 ]]; then flags=$(printf ' %q' "$@"); fi
    launch "$PY -u -m src.utils.train --config $config --data_root $DATA --runs_dir $RUNS $flags"
    ;;
  queue)
    [[ $# -ge 1 ]] || { echo "usage: scripts/lightning.sh queue <queue file>..." >&2; exit 2; }
    queue=$(printf ' %q' "$@")
    launch "env PYTHON=$PY DATA_ROOT=$DATA RUNS_DIR=$RUNS scripts/queue.sh$queue"
    ;;
  logs)
    remote 30 "tail -n ${1:-20} \$(ls -t $LOGS/train_*.log | head -1)"
    ;;
  status)
    lightning studio list --teamspace "$TEAMSPACE" 2>/dev/null | grep -F "$STUDIO" || true
    remote 30 "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv 2>/dev/null || echo 'no GPU'; \
      pgrep -af 'src.utils|queue.sh' || echo 'no training process'"
    ;;
  fetch)
    scp -r "${SSH_OPTS[@]}" "$SSH_HOST:${1:?remote path}" "${2:?local path}"
    ;;
  ssh)
    ssh -o LogLevel=ERROR "$SSH_HOST" "$@"
    ;;
  *)
    sed -n '2,21p' "$0"
    exit 1
    ;;
esac
