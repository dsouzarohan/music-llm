# Lightning.ai

Training runs on a Lightning **Studio**: a persistent workspace whose disk outlives the machine
attached to it. `scripts/lightning.sh` drives it from this Mac over SSH and the `lightning` CLI.

- Studio `music-llm`, teamspace `pi-y227c/pi-lightning`.
- One Studio, one machine at a time, switched per task (`scripts/lightning.sh switch <machine>`):

  | Machine | What it is | Use it for |
  |---|---|---|
  | `CPU` | 4 vCPUs (2 cores, EPYC 7B13), the default | editing, setup, idling |
  | `DATA_PREP` | 32 vCPUs, 125 GB RAM | corpus builds: extraction and tokenizing |
  | `A100_80GB` | A100 80 GB, 12 vCPUs, 167 GB RAM | training and sampling, on demand (not interruptible) |

  On the free plan, `CPU_X_8` and `CPU_X_16` are refused ("Your plan does not include this CPU
  machine"); `DATA_PREP` is allowed. A switch takes ~1–9 min.
- Home is `/teamspace/studios/this_studio`: the repo at `music-llm/`, the corpus at
  `data/tokenized/`, raw Lakh MIDI Clean at `data/music/` with `data/lists/`, runs at `data/runs/`,
  logs at `data/logs/`.

## One-time setup (done 2026-11-29)

1. Install the CLI as a uv tool and log in:
   ```bash
   uv tool install lightning-sdk
   lightning login                     # opens a browser
   ```
2. SSH key. Lightning's script (`https://platform.lightning.ai/ssh-setup.sh`) creates
   `~/.ssh/lightning_ed25519` and adds a `Host ssh.lightning.ai` entry to `~/.ssh/config`. Paste the
   public key into the Studio's SSH dialog. The dialog shows the login `s_…@ssh.lightning.ai`, which
   is `LIGHTNING_SSH` in the script.
3. Raw data: `scripts/lightning.sh push data/lists data/music` (Lakh Clean from the Mac, 820 MB,
   17,232 MIDIs, ~7 min as one tar stream over SSH).
4. Corpus: `switch DATA_PREP`, then `scripts/lightning.sh build`. It runs `scripts/build-corpus.sh`
   detached: guitar extraction in one batch per CPU, then split, augment, BPE and tokenize. The
   record is `data/tokenized/config/corpus.json`; progress is in `data/logs/extract_batch_*.log` and
   the build log in `data/logs/train_*.log`. If it's interrupted (a switch kills running jobs),
   `RESUME=1 scripts/lightning.sh build` skips the songs already extracted. Extraction runs at
   ~35 MIDIs/min on `CPU` and ~430/min on `DATA_PREP`.

## How code gets to the Studio

Code is edited only on the Mac. Commit and push to the branch, then `lightning.sh setup` on the
Studio runs `git fetch` and `git reset --hard origin/$BRANCH` in the persistent clone (it clones
only the first time). Edits made on the Studio are wiped by the next `setup`. So every run's
`git_commit` in its `config.json` is code that exists on GitHub. For one-off experiments, prefer
flags (`lightning.sh train <config> --learning_rate 6e-4`) over code changes.

## Session workflow

```bash
git push                                       # on the Mac: the Studio only runs pushed code
scripts/lightning.sh start                     # A100_80GB; or `switch A100_80GB` from another machine
BRANCH=<branch> scripts/lightning.sh setup     # repo, deps, disk restore, GPU, corpus; --verify runs the gate
BRANCH=<branch> scripts/lightning.sh queue configs/queues/t6-equal-compute.txt
scripts/lightning.sh logs 40                   # or `status` for nvidia-smi and the running jobs
scripts/lightning.sh fetch /teamspace/studios/this_studio/data/runs/<date>/<run>/metrics.jsonl data/runs/...
scripts/lightning.sh switch CPU                # or stop; the disk stays either way

scripts/lightning.sh push <local dir>          # copy a local folder to ~/data/<name> (tar over SSH)
scripts/lightning.sh ssh [command]             # a shell, or one command
```

Checkpoint retention keeps disk use small: `best.pt`, `last.pt` and `keep_last` snapshots per run.

## Gotchas

- **Credits.** Machines bill the teamspace's credit balance, but credits belong to the org: an org
  admin transfers them to the teamspace in the UI. The A100 80GB costs 5.68 credits/h. When the
  teamspace runs dry, the Studio stops mid-job; the disk stays, so resume from `last.pt`.
- **The CLI hides `A100_80GB`.** Its `--machine` list only has `A100`, which can be the 40 or 80 GB
  card. `lightning.sh start/switch` go through the SDK (`Studio.start` / `switch_machine`), which
  accepts it. The SDK takes the teamspace and org separately (`pi-lightning`, `pi-y227c`).
- **Auto-sleep** stops the Studio after 10 idle minutes. A training job on the GPU keeps it awake.

- **The disk restores in the background after a start or switch.** Files show up over several
  minutes: right after a switch, `.venv` had 25k of its 41k files and `import torch` failed. `setup`
  waits until imports work and the corpus counts are complete before anything runs.
- **Only the Studio home and `/home/zeus` persist.** `/tmp`, `/opt` and anything installed with
  `apt` are gone after a switch (checked with marker files).
- **The system Python has no `Python.h`**, so `torch.compile`'s Triton build fails. `scripts/setup.sh`
  builds the venv on a uv-managed Python, which ships the headers.
- **Don't download `tokenized/` from Drive's web UI.** Zipping 20k small files never finished.
  Rebuilding from the raw MIDIs on the Studio is faster.
- **Don't run `setup` with `STUDIO_DATA` set while a job runs.** `setup` re-points the repo's `data`
  link, and the running job loses its files.
- **`pkill -f <pattern>` over SSH kills its own shell** when the pattern appears in the command
  line. Bracket a character (`pkill -f '[s]rc.utils.train'`) or loop over pids.
- **The repo is cloned over https**, pull only. Commit and push from the Mac.
- **Parts of the CLI were down** on 2026-11-29 ("temporarily unavailable" for `studio list` and
  `auth whoami`), but `studio start/switch/stop` and SSH worked. Studios need `--name` and
  `--teamspace` because the CLI can't look them up then.
