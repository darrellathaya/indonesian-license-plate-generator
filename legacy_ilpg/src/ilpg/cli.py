"""Command-line interface for ilpg.

Subcommands are added as their features land; unimplemented ones exit
with a clear message instead of pretending to work.
"""

from __future__ import annotations

import argparse
import sys

from ilpg import __version__


def _not_implemented(name: str) -> int:
    print(f"'{name}' is not implemented yet (see feature_list.json).", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ilpg",
        description="Generate synthetic Indonesian license plate datasets "
        "for detection (YOLO) and OCR (CRNN) training.",
    )
    parser.add_argument("--version", action="version", version=f"ilpg {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    generate = subparsers.add_parser("generate", help="Generate a dataset")
    generate.add_argument("--config", type=str, default=None, help="YAML config path")
    generate.add_argument("--samples", type=int, default=None, help="Override sample count")
    generate.add_argument("--output", type=str, default=None, help="Override output directory")
    generate.add_argument("--seed", type=int, default=None, help="Override RNG seed")

    subparsers.add_parser(
        "download-backgrounds", help="Fetch COCO val2017 images used as scene backgrounds"
    )

    preview = subparsers.add_parser(
        "preview", help="Render a contact sheet of sample plates for visual inspection"
    )
    preview.add_argument("--count", type=int, default=16)
    preview.add_argument("--output", type=str, default="output/preview.png")
    preview.add_argument("--seed", type=int, default=None)
    preview.add_argument(
        "--boxes", default=True, action=argparse.BooleanOptionalAction,
        help="Draw per-character annotation boxes",
    )

    return parser


def _cmd_preview(args) -> int:
    import random

    from ilpg.content import PlateContentSampler
    from ilpg.render import PLATE_STYLES
    from ilpg.render.fonts import FontLibrary
    from ilpg.render.plate_renderer import render_plate
    from ilpg.render.sheet import contact_sheet, draw_boxes, save_png

    rng = random.Random(args.seed)
    sampler = PlateContentSampler(seed=args.seed)
    library = FontLibrary()
    styles = list(PLATE_STYLES)
    tiles = []
    for i in range(args.count):
        plate = render_plate(
            sampler.sample(), style=styles[i % len(styles)], library=library, rng=rng
        )
        tiles.append(draw_boxes(plate) if args.boxes else plate.image)
    path = save_png(contact_sheet(tiles), args.output)
    print(f"wrote {args.count} plates to {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "preview":
        return _cmd_preview(args)
    return _not_implemented(args.command)


if __name__ == "__main__":
    sys.exit(main())
