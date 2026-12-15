#!/bin/bash
# Copy logs and the small result files into results/isambard/ and push them to GitHub.
# Run on a login node from the repo root, whenever you want to see results elsewhere:
#   bash scripts/isambard/sync_results.sh
# Copied: logs/*.out, and under experiments/ every results JSON, the CSV summaries, fisher.npz, the
# trajectories' w.npz and
# the certificate files (hypothesis_combined.bin.br, a few bytes each: the quantised adapter itself).
# Not copied: full adapters, tokenizers (all inside lora_adapter* or
# quantized_adapter_* folders), so the repo stays small. experiments/ itself stays ignored.

set -euo pipefail
cd "$(dirname "$0")/../.."
DEST=results/isambard
mkdir -p "$DEST/logs"

cp -u logs/*.out "$DEST/logs/" 2>/dev/null || true

find experiments -type f \( \
        \( \( -name '*.json' -o -name '*.csv' -o -name 'fisher.npz' -o -name 'w.npz' \) \
           -not -path '*/lora_adapter*' -not -path '*/quantized_adapter_*' -not -path '*/base_lora/*' \) \
        -o -path '*/quantized_adapter_*bit/hypothesis_combined.bin.br' \) \
    -print0 2>/dev/null |
while IFS= read -r -d '' f; do
    mkdir -p "$DEST/$(dirname "$f")"
    cp -u "$f" "$DEST/$f"
done

echo "results/isambard: $(find "$DEST" -type f | wc -l) files, $(du -sh "$DEST" | cut -f1)"
git add -f "$DEST"
if git diff --cached --quiet -- "$DEST"; then
    echo "Nothing new to push."
    exit 0
fi
git commit -q -m "Isambard results $(date +%Y-%m-%d_%H:%M)" -- "$DEST"
git pull --rebase --autostash -q
git push -q
echo "Pushed. On GitHub: results/isambard/"
