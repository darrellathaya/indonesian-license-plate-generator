"""Indonesian synthetic plate generator — end-to-end run.

Ports the reference generator's pipeline: sample content -> composite plate ->
perspective warp -> drop onto a background -> write image + annotation mask,
then convert masks to YOLO labels. Detection labels use class 36 (plate);
per-character classes (0-35) are emitted too for later OCR use.

    python main.py --count 40
    python main.py --no-transform --no-fill      # clean crops
    python main.py --seed 0                       # reproducible
"""
import argparse
import json
import os
import shutil

import cv2
from tqdm import tqdm

from asset_manager import AssetManager
from pascal_voc import bounding_rects_to_yolo
from plate_generator import PlateGenerator
from transformations import perspective_transform

CONFIG_PATH = 'project_configurations.json'


def load_config():
    # Prefer the jsonnet source if the optional dep is installed; otherwise use
    # the pre-evaluated JSON (mirrors the reference repo's win_conf.json path).
    try:
        import _jsonnet
        src = 'project_configurations.jsonnet'
        if os.path.exists(src):
            return json.loads(_jsonnet.evaluate_file(src))
    except ImportError:
        pass
    with open(CONFIG_PATH) as f:
        return json.load(f)


def main():
    config = load_config()
    gen = config['generator_config']
    parser = argparse.ArgumentParser(description='Indonesian plate dataset generator.')
    parser.add_argument('--count', default=gen['num_out_img'], type=int)
    parser.add_argument('--outdir', default=gen['output_directory'], type=str)
    parser.add_argument('--package', default=gen['img_per_package'], type=int)
    parser.add_argument('--seed', default=None, type=int)
    parser.add_argument('--noise', default=gen['apply_misc_noise'], action=argparse.BooleanOptionalAction)
    parser.add_argument('--dirt', default=gen['apply_dirt'], action=argparse.BooleanOptionalAction)
    parser.add_argument('--transform', default=gen['apply_transform'], action=argparse.BooleanOptionalAction)
    parser.add_argument('--fill', default=gen['fill_background'], action=argparse.BooleanOptionalAction)
    args = parser.parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)

    assets = AssetManager(config)
    plate_generator = PlateGenerator(assets)

    shutil.rmtree(args.outdir, ignore_errors=True)
    os.makedirs(args.outdir)

    images_path = anns_path = ''
    package_counter = 0
    print(f'\ngenerating {args.count} images.')
    for index in tqdm(range(args.count)):
        plate, annotation = plate_generator.get_rnd_plate(
            apply_misc_noise=args.noise, apply_dirt=args.dirt)
        if args.transform:
            plate, annotation = perspective_transform(plate, annotation, assets.transformations_config)
        if args.fill:
            plate = plate_generator.fill_background(plate)

        if index % args.package == 0:
            current = os.path.join(args.outdir, f'{package_counter:02}')
            anns_path = os.path.join(current, 'anns')
            images_path = os.path.join(current, 'imgs')
            os.makedirs(anns_path)
            os.makedirs(images_path)
            package_counter += 1

        cv2.imwrite(os.path.join(images_path, f'{index:05}.jpg'), plate[:, :, :3])
        cv2.imwrite(os.path.join(anns_path, f'{index:05}.png'), annotation)

    for pkg in range(package_counter):
        anns = os.path.join(args.outdir, f'{pkg:02}', 'anns')
        bounding_rects_to_yolo(anns + '/*.png', os.path.join(anns, 'labels'),
                               assets.annotations_config)
    print(f'\ndone -> {args.outdir}')


if __name__ == '__main__':
    main()
