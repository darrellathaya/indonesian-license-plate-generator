"""Visual contact sheet: clean crops of every variant + a scene with its box."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np

from asset_manager import AssetManager
from plate_generator import PlateGenerator
from transformations import perspective_transform
import main as m

cfg = m.load_config()
am = AssetManager(cfg)
pg = PlateGenerator(am)
os.makedirs('docs/samples', exist_ok=True)

# one clean crop per variant (force the plate name)
rows = []
for name in ['white', 'black', 'yellow', 'red']:
    am.get_rnd_plate = (lambda n=name: (n, am.plates[n].copy()))
    plate, _ = pg.get_rnd_plate(apply_misc_noise=False, apply_dirt=False)
    rows.append(cv2.copyMakeBorder(plate[:, :, :3], 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(160, 160, 160)))
cv2.imwrite('docs/samples/variants.png', np.vstack(rows))

# a scene + its plate box drawn from the annotation mask
am2 = AssetManager(cfg)
pg2 = PlateGenerator(am2)
plate, ann = pg2.get_rnd_plate(apply_misc_noise=True, apply_dirt=True)
plate, ann = perspective_transform(plate, ann, am2.transformations_config)
scene = pg2.fill_background(plate)[:, :, :3].copy()
ys, xs = np.where(ann == cfg['annotations_config']['plate'][0])
if len(xs):
    cv2.rectangle(scene, (xs.min(), ys.min()), (xs.max(), ys.max()), (0, 0, 255), 3)
cv2.imwrite('docs/samples/scene_boxed.png', scene)
print('wrote docs/samples/variants.png and scene_boxed.png')
