# Lightning.ai

Training runs on a Lightning **Studio**: a persistent workspace whose disk outlives the machine
attached to it. `scripts/lightning.sh` drives it from this Mac over SSH and the `lightning` CLI.

- Studio `music-llm`, teamspace `pi-y227c/pi-lightning`.
- Machine: `A100_80GB`, on-demand (not interruptible). `CPU` for setup and idle time.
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
4. Corpus: `scripts/lightning.sh build` on the CPU machine. It runs `scripts/build-corpus.sh`
   detached: guitar extraction in parallel artist batches, then split, augment, BPE and tokenize.
   The record is `data/tokenized/config/corpus.json`; progress is in `data/logs/extract_batch_*.log`.

## Session workflow

```bash
scripts/lightning.sh start                     # A100_80GB; or `switch A100_80GB` from CPU (~9 min)
BRANCH=<branch> scripts/lightning.sh setup     # add --verify to run the test gate on the machine
BRANCH=<branch> scripts/lightning.sh queue configs/queues/t6-equal-compute.txt
scripts/lightning.sh logs 40
scripts/lightning.sh fetch /teamspace/studios/this_studio/data/runs/<date>/<run>/metrics.jsonl data/runs/...
scripts/lightning.sh switch CPU                # or stop; the disk stays either way
```

Checkpoint retention keeps disk use small: `best.pt`, `last.pt` and `keep_last` snapshots per run.

## Gotchas

- **The disk restores in the background after a start or switch.** Files show up over several
  minutes: right after a switch, `.venv` had 25k of its 41k files and `import torch` failed. `setup`
  waits until imports work and the corpus counts are complete before anything runs.
- **Only the Studio home and `/home/zeus` persist.** `/tmp`, `/opt` and anything installed with
  `apt` are gone after a switch (checked with marker files).
- **The system Python has no `Python.h`**, so `torch.compile`'s Triton build fails. `scripts/setup.sh`
  builds the venv on a uv-managed Python, which ships the headers.
- **Don't download `tokenized/` from Drive's web UI.** Zipping 20k small files never finished.
  Rebuilding from the raw MIDIs on the Studio is faster.
- **The repo is cloned over https**, pull only. Commit and push from the Mac.
- **Parts of the CLI were down** on 2026-11-29 ("temporarily unavailable" for `studio list` and
  `auth whoami`), but `studio start/switch/stop` and SSH worked. Studios need `--name` and
  `--teamspace` because the CLI can't look them up then.
