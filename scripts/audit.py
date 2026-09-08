"""Audit harness — reproduces every measurement in task.md Sec.0 and Sec.F7 on demand.

Three things this prints:

1. Per-asset-class pixel metrics (unique BGR under alpha, per-channel std,
   alpha level count, image dimensions, fully-transparent count) for this
   repo's components/, and the same three core metrics for the reference
   repo's components/ (../license-plate-generator-master), side by side.
   This is Sec.0's table, generalised from the two exemplar files to every
   asset class.

2. The misc-noise-lands-in-main-text-band rate (Sec.F5.1): a Monte Carlo
   estimate of how often a misc overlay's vertical extent overlaps the main
   text row, using the real component sizes and the real placement formula
   from plate_generator.py's apply_misc_noise block.

3. Content-sampler plausibility (Sec.F7): over N calls to the real
   AssetManager.sample_content()/get_rnd_plate(), the plate-variant mix, the
   expiry-year histogram plus the share falling in a plausible window, and
   the suffix-length / number-length mixes.

The F5 and F7 numbers are Monte Carlo estimates, not deterministic pixel
counts like Sec.0's -- rerunning this script will not reproduce task.md's
figures bit-for-bit, only within sampling noise of the reported N. Sec.0's
numbers are exact pixel measurements and must reproduce exactly.

    python scripts/audit.py                                   # human-readable report
    python scripts/audit.py --json audit_baseline.json         # also write machine-readable results
    python scripts/audit.py --content-n 4000 --misc-n 50000 --seed 0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
REF_ROOT = os.path.normpath(os.path.join(ROOT, '..', 'license-plate-generator-master'))

ASSET_CLASSES = ['plates', 'numbers', 'letters', 'mini_numbers', 'dirt', 'misc']
ALPHA_THRESHOLD = 128  # matches the reproduce snippet in task.md Sec.0

# The two exemplar files task.md Sec.0 quotes numbers for directly.
EXEMPLARS = [
    (os.path.join(REF_ROOT, 'components', 'numbers', '5.png'), 'reference glyph 5.png'),
    (os.path.join(ROOT, 'components', 'numbers', '5.png'), 'this repo glyph 5.png'),
    (os.path.join(REF_ROOT, 'components', 'plates', 'plate.png'), 'reference plate body'),
    (os.path.join(ROOT, 'components', 'plates', 'white.png'), 'this repo plate body (white)'),
]


# ---------------------------------------------------------------------------
# Sec.0 -- per-file / per-class pixel metrics
# ---------------------------------------------------------------------------

def analyze_image(path: str) -> dict | None:
    im = cv2.imread(path, -1)
    if im is None or im.ndim != 3 or im.shape[2] < 4:
        return None
    alpha = im[:, :, 3]
    mask = alpha > ALPHA_THRESHOLD
    fully_transparent = not bool(mask.any())
    if mask.any():
        px = im[:, :, :3][mask].reshape(-1, 3)
        uniq_bgr = int(len(np.unique(px, axis=0)))
        std = px.std(axis=0).round(2).tolist()
        mean = px.mean(axis=0).round(2).tolist()
    else:
        uniq_bgr, std, mean = 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    return {
        'path': os.path.relpath(path, ROOT if path.startswith(ROOT) else REF_ROOT),
        'h': int(im.shape[0]), 'w': int(im.shape[1]),
        'uniq_bgr': uniq_bgr, 'std': std, 'mean_bgr': mean,
        'alpha_levels': int(len(np.unique(alpha))),
        'fully_transparent': fully_transparent,
    }


def analyze_class(root: str, cls: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(root, 'components', cls, '*.png')))
    return [r for r in (analyze_image(p) for p in files) if r is not None]


def class_summary(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    n = len(rows)
    return {
        'n_files': n,
        'uniq_bgr_mean': round(sum(r['uniq_bgr'] for r in rows) / n, 1),
        'uniq_bgr_range': [min(r['uniq_bgr'] for r in rows), max(r['uniq_bgr'] for r in rows)],
        'std_mean': np.mean([r['std'] for r in rows], axis=0).round(2).tolist(),
        'alpha_levels_mean': round(sum(r['alpha_levels'] for r in rows) / n, 1),
        'alpha_levels_range': [min(r['alpha_levels'] for r in rows), max(r['alpha_levels'] for r in rows)],
        'dims': sorted(set((r['h'], r['w']) for r in rows)),
        'n_fully_transparent': sum(1 for r in rows if r['fully_transparent']),
    }


def audit_components() -> dict:
    out = {'this_repo': {}, 'reference': {}}
    for cls in ASSET_CLASSES:
        out['this_repo'][cls] = class_summary(analyze_class(ROOT, cls))
        out['reference'][cls] = class_summary(analyze_class(REF_ROOT, cls))
    out['exemplars'] = {label: analyze_image(path) for path, label in EXEMPLARS}
    return out


def print_components_report(data: dict) -> None:
    print('\n=== Sec.0 -- exemplar files (as quoted in task.md) ===')
    for _, label in EXEMPLARS:
        r = data['exemplars'][label]
        if r is None:
            print(f'  {label}: MISSING')
            continue
        print(f"  {label:32s} uniq_bgr={r['uniq_bgr']:>6} std={r['std']} "
              f"alpha_levels={r['alpha_levels']:>4} dims={r['h']}x{r['w']}")

    print('\n=== Sec.0, generalised -- per-asset-class pixel metrics ===')
    header = f"{'class':13s} {'repo':10s} {'n':>3s} {'uniq_bgr(mean)':>15s} {'std(mean)':>22s} {'alpha_lvls(mean)':>17s} {'dims':>14s} {'transparent':>12s}"
    print(header)
    print('-' * len(header))
    for cls in ASSET_CLASSES:
        for repo_key, repo_label in [('this_repo', 'this repo'), ('reference', 'reference')]:
            s = data[repo_key][cls]
            if s is None:
                print(f"{cls:13s} {repo_label:10s} {'--':>3s} {'(no files)':>15s}")
                continue
            dims = s['dims'][0] if len(s['dims']) == 1 else f"{len(s['dims'])} distinct"
            dims_str = f"{dims[0]}x{dims[1]}" if isinstance(dims, tuple) else dims
            print(f"{cls:13s} {repo_label:10s} {s['n_files']:>3d} "
                  f"{s['uniq_bgr_mean']:>15.1f} {str(s['std_mean']):>22s} "
                  f"{s['alpha_levels_mean']:>17.1f} {dims_str:>14s} {s['n_fully_transparent']:>12d}")


# ---------------------------------------------------------------------------
# Sec.F5.1 -- misc-noise-lands-in-main-text-band rate
# ---------------------------------------------------------------------------

def audit_misc_band_rate(am, n: int) -> dict:
    """Mirrors the exact placement formula in plate_generator.py's
    apply_misc_noise block: y = randint(0, H - h - 1), x = randint(0, W - w - 1)
    (uniform top-left corner). 'Lands in the main text band' = the misc's
    vertical extent overlaps [main_top, main_top + main_height), independent
    of x (the main row spans nearly the full plate width)."""
    _, plate = am.get_rnd_plate()
    H, W = plate.shape[:2]
    main_top = am.plate_config['main_top']
    main_h = am.plate_config['main_height']
    hits = 0
    for _ in range(n):
        misc = am.get_rnd_misc()
        h, w = misc.shape[:2]
        y = random.randint(0, H - h - 1)
        _x = random.randint(0, W - w - 1)  # drawn for fidelity to the real call order; unused in the band test
        if y < main_top + main_h and y + h > main_top:
            hits += 1
    return {'n': n, 'rate': round(hits / n, 4), 'plate_size': [H, W],
            'main_band': [main_top, main_top + main_h]}


# ---------------------------------------------------------------------------
# Sec.F7 -- content-sampler plausibility
# ---------------------------------------------------------------------------

def audit_content(am, n: int, plausible_years: set[int]) -> dict:
    variant_counts = Counter()
    expiry_yy = Counter()
    suffix_len_counts = Counter()
    number_len_counts = Counter()
    plausible = 0
    for _ in range(n):
        name, _ = am.get_rnd_plate()
        variant_counts[name] += 1
        content = am.sample_content()
        yy = int(content['expiry'].split('.')[1])
        expiry_yy[yy] += 1
        if yy in plausible_years:
            plausible += 1
        suffix_len_counts[len(content['suffix'])] += 1
        number_len_counts[len(content['number'])] += 1

    grid = [[expiry_yy.get(10 * row + col, 0) for col in range(10)] for row in range(10)]
    return {
        'n': n,
        'plate_variant_mix': dict(sorted(variant_counts.items())),
        'expiry_plausible_window_yy': sorted(plausible_years),
        'expiry_plausible_share': round(plausible / n, 4),
        'expiry_yy_histogram_grid': grid,  # rows = tens digit, cols = ones digit
        'suffix_length_mix': {k: round(v / n, 4) for k, v in sorted(suffix_len_counts.items())},
        'number_length_mix': {k: round(v / n, 4) for k, v in sorted(number_len_counts.items())},
    }


def print_content_report(data: dict) -> None:
    print(f"\n=== Sec.F5.1 -- misc-in-main-text-band rate (Monte Carlo, N={data['misc_band']['n']}) ===")
    mb = data['misc_band']
    print(f"  rate: {mb['rate']*100:.1f}%  (plate {mb['plate_size'][1]}x{mb['plate_size'][0]}, "
          f"main band y in {mb['main_band']})")
    print("  task.md reports 71.7%; this is a Monte Carlo estimate so expect noise, not exact equality.")

    c = data['content']
    print(f"\n=== Sec.F7 -- content plausibility (N={c['n']}) ===")
    total = sum(c['plate_variant_mix'].values())
    print('  plate-variant mix:')
    for k, v in c['plate_variant_mix'].items():
        print(f"    {k:8s} {v:>5d}  ({v/total*100:.1f}%)")
    print(f"  expiry plausible window (yy): {c['expiry_plausible_window_yy']}")
    print(f"  expiry plausible share: {c['expiry_plausible_share']*100:.1f}%")
    print('  expiry-year histogram (rows=tens digit 0-9, cols=ones digit 0-9):')
    for i, row in enumerate(c['expiry_yy_histogram_grid']):
        print(f"    {i:>2d}x: " + ' '.join(f'{v:>3d}' for v in row))
    print('  suffix-length mix:', {k: f'{v*100:.1f}%' for k, v in c['suffix_length_mix'].items()})
    print('  number-length mix:', {k: f'{v*100:.1f}%' for k, v in c['number_length_mix'].items()})


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--content-n', type=int, default=4000, help='samples for Sec.F7 content audit')
    ap.add_argument('--misc-n', type=int, default=50000, help='trials for Sec.F5.1 misc-band Monte Carlo')
    ap.add_argument('--seed', type=int, default=0, help='seed for this audit run (reproducibility of the audit itself)')
    ap.add_argument('--json', default=None, help='also write full machine-readable results to this path')
    ap.add_argument('--plausible-from-year', type=int, default=2026,
                     help='start of the plausible expiry window (inclusive), full years')
    ap.add_argument('--plausible-years', type=int, default=6,
                     help='width in years of the plausible expiry window')
    args = ap.parse_args()

    random.seed(args.seed)

    import main as m
    from asset_manager import AssetManager
    config = m.load_config()
    am = AssetManager(config)

    plausible_years = {y % 100 for y in range(args.plausible_from_year, args.plausible_from_year + args.plausible_years)}

    components = audit_components()
    misc_band = audit_misc_band_rate(am, args.misc_n)
    content = audit_content(am, args.content_n, plausible_years)

    print_components_report(components)
    print_content_report({'misc_band': misc_band, 'content': content})

    if args.json:
        payload = {
            'seed': args.seed,
            'components': components,
            'misc_band': misc_band,
            'content': content,
        }
        out_path = args.json if os.path.isabs(args.json) else os.path.join(ROOT, args.json)
        with open(out_path, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f'\nwrote {out_path}')


if __name__ == '__main__':
    main()
