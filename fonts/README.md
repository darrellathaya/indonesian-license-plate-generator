# Bundled fonts — provenance and licensing

Every font file in this directory must have an entry here (enforced by
`tests/test_fonts.py`).

| File | Face | License | Source | Role |
|---|---|---|---|---|
| `Indonesia License Plate.ttf` | Indonesia License Plate | dafont.com, Budiman Ramadhan — **free for personal use only**; not licensed for commercial use or redistribution | dafont.com, added 2026-09-08 | Primary. Faithful tracing of the real plate letterform (task.md H1 option A). Symbol-encoded TTF: only exposes a (3,0) Microsoft-Symbol cmap, so `scripts/bake_glyphs.py --font ...` must load it with `encoding="symb"` — the script auto-detects this per font, no flag needed for this one. Missing the `.` glyph, which is irrelevant here: the expiry separator is drawn as a shape (`_bake_dot`), never rendered as text. |

## Licence status — resolve before any commercial or redistributed use

This is exactly task.md's H1 option A: the closest fidelity available without
commissioning a tracing (option B) or cutting glyphs from photographs
(option C, task.md's recommendation), but its licence is personal-use-only.
Adopting it here unblocks F1 for local development and testing; it does
**not** clear it for a dataset that ships, gets sold, or leaves personal use.
Before that, either replace it with option B/C, or confirm this specific
use qualifies as personal use under dafont's terms.

Because the renderer fits glyphs into fixed-pitch slot boxes, font metrics do
not affect annotations — only letterform style differs between fonts.

## Swapping in a different font

Drop the `.ttf` in this directory, add its row to the table above, then:

    python scripts/bake_glyphs.py --font "fonts/Your Font.ttf"

This overwrites `components/{numbers,letters,mini_numbers}/*.png` in place.
`--encoding {unic,symb}` overrides the auto-detected cmap encoding if a font
needs one `_detect_encoding` doesn't try.
