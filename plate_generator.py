"""Composite a plate from baked glyphs (the reference generator's model).

alpha_blend / annotation_blend are ported unchanged. Because Indonesian plates
are variable length, glyphs are laid out left-to-right dynamically (and scaled
down to fit) instead of pasted at fixed offsets, but the mechanism is identical:
paste a BGRA glyph, record its shape in the annotation mask.
"""
import random

import numpy

from asset_manager import AssetManager

# Per-variant text colour in BGR (matches cv2 channel order).
TEXT_COLORS = {
    'white':  (20, 20, 20),
    'black':  (235, 235, 235),
    'yellow': (20, 20, 20),
    'red':    (245, 245, 245),
}


def alpha_blend(src: numpy.ndarray, temp: numpy.ndarray, point) -> numpy.ndarray:
    alpha_temp = temp[:, :, 3] / 255.0
    alpha_n_temp = 1.0 - alpha_temp
    for ch in range(0, 3):
        src[point[0]:point[0] + temp.shape[0], point[1]:point[1] + temp.shape[1], ch] = (
            alpha_temp * temp[:, :, ch]
            + alpha_n_temp * src[point[0]:point[0] + temp.shape[0],
                                 point[1]:point[1] + temp.shape[1], ch])
    return src


def annotation_blend(src: numpy.ndarray, temp: numpy.ndarray, point) -> numpy.ndarray:
    src[point[0]:point[0] + temp.shape[0], point[1]:point[1] + temp.shape[1]] = numpy.maximum(
        temp[:, :], src[point[0]:point[0] + temp.shape[0], point[1]:point[1] + temp.shape[1]])
    return src


def _colorize(glyph: numpy.ndarray, bgr) -> numpy.ndarray:
    glyph[:, :, 0] = bgr[0]
    glyph[:, :, 1] = bgr[1]
    glyph[:, :, 2] = bgr[2]
    return glyph


class PlateGenerator:
    def __init__(self, asset_manager: AssetManager):
        self.am = asset_manager
        self.cfg = asset_manager.plate_config
        self.ann = asset_manager.annotations_config

    def _paste_char(self, plate, annotation, glyph, key, top, left, scale):
        if scale != 1.0:
            import cv2
            gw = max(1, round(glyph.shape[1] * scale))
            gh = max(1, round(glyph.shape[0] * scale))
            glyph = cv2.resize(glyph, (gw, gh), interpolation=cv2.INTER_AREA)
        alpha_blend(plate, glyph, (top, left))
        if key is not None:  # expiry row passes key=None -> unlabelled
            value = self.ann[key][0]
            mask = (glyph[:, :, 3] > 192).astype(numpy.uint8) * value
            annotation_blend(annotation, mask, (top, left))
        return left + glyph.shape[1]

    def _layout_row(self, plate, annotation, groups, text_bgr, height, top, labelled):
        margin = self.cfg['side_margin']
        kern = self.cfg['kerning']
        gap = self.cfg['group_gap']
        glyphs = [[(ch, self._get(ch, height)) for ch in g] for g in groups]

        def row_width(scale):
            w = 0.0
            for gi, group in enumerate(glyphs):
                if gi:
                    w += gap * scale
                for ci, (_, gl) in enumerate(group):
                    if ci:
                        w += kern * scale
                    w += gl.shape[1] * scale
            return w

        usable = plate.shape[1] - 2 * margin
        scale = min(1.0, usable / row_width(1.0))
        total = row_width(scale)
        left = (plate.shape[1] - total) / 2.0
        row_top = round(top + (height - height * scale) / 2)
        for gi, group in enumerate(glyphs):
            if gi:
                left += gap * scale
            for ci, (ch, glyph) in enumerate(group):
                if ci:
                    left += kern * scale
                key = ch if labelled else None
                new_left = self._paste_char(plate, annotation, _colorize(glyph, text_bgr),
                                            key, row_top, round(left), scale)
                left += new_left - round(left)

    def _get(self, ch, height):
        # main glyphs are baked at cfg['main_height']; mini at cfg['mini_height'].
        if height == self.cfg['main_height']:
            return self.am.main_glyph(ch)
        return self.am.mini_glyph(ch)

    def get_rnd_plate(self, apply_misc_noise=False, apply_dirt=False):
        name, plate = self.am.get_rnd_plate()
        annotation = numpy.zeros(plate.shape[:2], dtype=numpy.uint8)
        text_bgr = TEXT_COLORS[name]
        content = self.am.sample_content()

        # plate-level annotation: everything inside the opaque plate body.
        annotation[plate[:, :, 3] > 192] = self.ann['plate'][0]

        # main row: prefix / number / suffix as three kerned groups.
        self._layout_row(
            plate, annotation,
            [content['prefix'], content['number'], content['suffix']],
            text_bgr, self.cfg['main_height'], self.cfg['main_top'], labelled=True)

        # expiry row (unlabelled): MM.YY, small, centred below.
        self._layout_row(
            plate, annotation, [list(content['expiry'])],
            text_bgr, self.cfg['mini_height'], self.cfg['mini_top'], labelled=False)

        if apply_misc_noise:
            for _ in range(self.noise_count()):
                misc = self.am.get_rnd_misc()
                y = random.randint(0, plate.shape[0] - misc.shape[0] - 1)
                x = random.randint(0, plate.shape[1] - misc.shape[1] - 1)
                alpha_blend(plate, misc, (y, x))

        if apply_dirt and random.random() < self.am.noise_config['dirt_probability']:
            dirt = self.am.get_rnd_dirt()
            import cv2
            dirt = cv2.resize(dirt, (plate.shape[1], plate.shape[0]))
            alpha_blend(plate, dirt, (0, 0))

        return plate, annotation

    def noise_count(self):
        p = self.am.noise_config['misc_probability']
        return sum(1 for _ in range(self.am.noise_config['misc_max']) if random.random() < p)

    def fill_background(self, plate: numpy.ndarray) -> numpy.ndarray:
        bg = self.am.get_nxt_background()
        point = ((bg.shape[0] - plate.shape[0]) // 2, (bg.shape[1] - plate.shape[1]) // 2)
        return alpha_blend(bg, plate, point)
