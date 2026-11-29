#!/usr/bin/env bash
# Rebuilds the training corpus from data/music (Lakh MIDI Clean) and data/lists. CPU only.
#   1. midi_extractor.py in JOBS parallel artist batches: music/ -> midi/ (one file per guitar part)
#   2. tokenizer.py: seeded split -> train-midi/, val-midi/, splits/; augment -> augmented/;
#      BPE -> tokenized/config/tokenizer.json; encode -> tokenized/{train-aug,val}/
# Destructive: replaces data/midi, splits, train-midi, val-midi, augmented and tokenized.
# The build is recorded in data/tokenized/config/corpus.json (commit, seed, settings, file counts).
#
#   scripts/build-corpus.sh [--vocab_size N] [--seed N]     extra flags go to tokenizer.py (vocab 3500, seed 0)
#
# Env: JOBS (default: CPU count), PYTHON (default "uv run python"),
#      RESUME=1 continues an interrupted extraction instead of starting over.
set -euo pipefail
cd "$(dirname "$0")/.."

JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}"
PYTHON="${PYTHON:-uv run python}"
EXTRACT_LOG=data/logs/midi_extraction_log.csv

[[ -d data/music && -f data/lists/training_artist_names.csv ]] || {
  echo "data/music and data/lists/training_artist_names.csv are needed" >&2; exit 1; }

if [[ "${RESUME:-0}" != 1 ]]; then
  # the extractor's --resume skips songs its log marks done, so a fresh build clears both
  rm -rf data/midi "$EXTRACT_LOG"
fi
mkdir -p data/logs

artists=$(wc -l < data/lists/training_artist_names.csv)
chunk=$(( (artists + JOBS - 1) / JOBS ))
echo "== extract: $artists artists in $JOBS batches of $chunk ($(date '+%F %T'))"
pids=()
for i in $(seq 0 $((JOBS - 1))); do
  (cd src/utils && $PYTHON midi_extractor.py --artist-offset $((i * chunk)) --artist-limit "$chunk" --resume \
    > "../../data/logs/extract_batch_$i.log" 2>&1) &
  pids+=($!)
  # batch 0 creates the shared extraction log before the others append to it
  if [[ $i == 0 ]]; then sleep 15; fi
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "== extract done: $(find data/midi -name '*.mid' | wc -l) guitar MIDIs, $failed batches failed ($(date '+%F %T'))"
[[ $failed == 0 ]] || { echo "see data/logs/extract_batch_*.log; rerun with RESUME=1" >&2; exit 1; }

echo "== tokenize ($(date '+%F %T'))"
# vocab 3500 unless a flag overrides it (argparse keeps the last value)
$PYTHON -m src.utils.tokenizer --data_root data --vocab_size 3500 "$@"
echo "== done ($(date '+%F %T'))"
cat data/tokenized/config/corpus.json
