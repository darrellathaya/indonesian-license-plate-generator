#!/usr/bin/env bash
# Idempotent bootstrap: venv + deps + baked assets + smoke run.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d venv ]; then
    python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

python -m pip install -q --upgrade pip
pip install -q -r requirements.txt

# Regenerate plate templates + glyphs if missing (glyphs are provisional; swap
# the font via: python scripts/bake_glyphs.py --font <YourFont.ttf>).
[ -f components/plates/white.png ] || python scripts/make_plates.py
[ -f components/numbers/0.png ]    || python scripts/bake_glyphs.py

echo "--- smoke run (4 images, discarded) ---"
python main.py --count 4 --package 4 --seed 0 --outdir output/_smoke > /dev/null
rm -rf output/_smoke
echo "init.sh done. Activate with: source venv/bin/activate"
