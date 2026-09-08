# Project Spec — Indonesian Synthetic License Plate Generator

Agreed with the project owner on 2026-07-12. This is the source of truth for
scope decisions; `feature_list.json` derives from it.

## What this is

A **generation-only** Python project (`ilpg`) that produces synthetic
Indonesian license plate datasets for training:

1. a **YOLO plate detector** — full scenes (plates composited onto background
   photos) with plate bounding boxes, and
2. a **CRNN OCR model** — tight plate crops with text labels, plus
   per-character bounding boxes.

The previous prototype was moved to `legacy/` and is reference-only. No model
training code ships in this repo; a tiny CPU-only CRNN smoke-train is used
purely as a verification gate that generated labels are learnable.

## Decisions

| Topic | Decision |
|---|---|
| Existing prototype | Rebuild from scratch; `legacy/` kept for reference until surpassed |
| Downstream targets | Both detection (scenes + boxes) and OCR (crops + text) |
| Rendering | Hybrid: TTF font text rendering + PNG asset overlays (dirt, rivets, cracks from `assets/`) |
| Plate variants | White (post-2022 civilian), black (pre-2022 civilian), yellow (public transport), red (government) |
| Text realism | Full spec: real region codes with configurable distribution, valid digit/suffix rules, expiry row (MM.YY) |
| Backgrounds | Auto-download script for COCO val2017 (~1GB, direct URL, no registration) |
| Fonts | Source an accurately licensed Indonesian-plate-like font; keep `fonts/fe.ttf` (FE-Schrift) as secondary variant |
| Annotations | Scenes: plate bbox (YOLO/VOC). Crops: text string (CSV) + per-character boxes (YOLO/VOC) |
| Verification gate | pytest + visual contact sheets + CPU-only tiny-CRNN smoke train on generated data |
| Compute | Everything runs CPU-only on this machine; torch is an optional `train` extra only |

## Plate format (target)

`{prefix} {number} {suffix}` + expiry row `MM.YY`:

- **prefix**: 1–2 letters, a real Indonesian region code (B Jakarta, D Bandung,
  F Bogor, L Surabaya, AB Yogyakarta, …)
- **number**: 1–4 digits, no leading zeros (1–9999)
- **suffix**: 1–3 letters (configurable length distribution and alphabet)
- **expiry**: month 01–12, two-digit year, rendered small at bottom center

## Output layout (target)

One pipeline, two products sharing the same rendering core so labels always
agree with pixels:

- `crops/` — e.g. 200×64 tight plates for OCR (CSV labels + per-char YOLO/VOC)
- `scenes/` — plates perspective-warped onto COCO backgrounds (plate-box YOLO/VOC)
- train/val/test splits, deterministic under a seed
