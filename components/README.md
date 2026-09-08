# components/

Runtime assets globbed by `asset_manager.py` (paths in
`project_configurations.json`). Mirrors the reference generator's layout.

| dir | contents | source |
|---|---|---|
| `plates/` | 4 variant templates (white/black/yellow/red) | generated: `scripts/make_plates.py` |
| `numbers/` | `0`–`9` glyph silhouettes | baked: `scripts/bake_glyphs.py` |
| `letters/` | `A`–`Z` glyph silhouettes | baked: `scripts/bake_glyphs.py` |
| `mini_numbers/` | `*_mini` digits + `dot` for the expiry row | baked: `scripts/bake_glyphs.py` |
| `dirt/`, `misc/` | degradation overlays | reused from the original prototype |
| `backgrounds/` | scene backdrops (only 1 bundled) | drop your own in |

## Glyphs — font

Baked from `fonts/Indonesia License Plate.ttf`, a faithful tracing of the real
Indonesian plate letterform (see `fonts/README.md` — **its licence is
personal-use-only**, unresolved for anything commercial or redistributed). To
swap in a different font, nothing else changes:

```bash
python scripts/bake_glyphs.py --font fonts/YourChosenFont.ttf
```

Glyphs are stored as BGRA silhouettes (RGB=0, alpha=shape); text colour is
applied per variant at composite time, so one baked set serves all four plates.
