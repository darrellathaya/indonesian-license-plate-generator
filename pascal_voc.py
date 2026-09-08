"""Turn annotation masks into YOLO label files.

Ported from the reference generator. Each glyph/plate occupies a distinct
grayscale value in the annotation image; we threshold per value, extract
contours, and emit YOLO boxes. Class ids: digits 0-9 -> 0-9, letters A-Z ->
10-35, plate -> 36 (see classes.txt). For a pure detector, keep only class 36.
"""
import glob
import os

import cv2
import numpy
from tqdm import tqdm

kernel = numpy.ones((2, 2), numpy.uint8)


def get_rects(img, threshold, single_instance) -> [tuple]:
    bbox_list = []
    thresh = (img == threshold).astype(numpy.uint8)
    thresh = cv2.erode(thresh, kernel, iterations=1)  # noise removal steps
    thresh = cv2.dilate(thresh, kernel, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        bbox_list.append((max(x - 2, 0), max(y - 2, 0), x + w - 2, y + h - 2))  # compensate dilation

    if single_instance and len(bbox_list) != 0:
        xmin = min(elem[0] for elem in bbox_list)
        ymin = min(elem[1] for elem in bbox_list)
        xmax = max(elem[2] for elem in bbox_list)
        ymax = max(elem[3] for elem in bbox_list)
        bbox_list = [(xmin, ymin, xmax, ymax)]
    return bbox_list


def xml_to_yolo_bbox(bbox, w, h):
    x_center = ((bbox[2] + bbox[0]) / 2) / w
    y_center = ((bbox[3] + bbox[1]) / 2) / h
    width = (bbox[2] - bbox[0]) / w
    height = (bbox[3] - bbox[1]) / h
    return [x_center, y_center, width, height]


def get_label_from_key(key):
    """Map an annotation key to its YOLO class id (see classes.txt)."""
    if key.isdigit():
        return int(key)
    if len(key) == 1 and key.isalpha():
        return 10 + (ord(key.upper()) - ord('A'))
    if key == 'plate':
        return 36
    raise KeyError(f'no class id for annotation key {key!r}')


def bounding_rects_to_yolo(input_directory, output_directory, annotations_config):
    print('\ngenerating yolo labels...')
    os.makedirs(output_directory, exist_ok=True)
    for file in tqdm(glob.glob(input_directory)):
        annotation = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
        h, w = annotation.shape[0], annotation.shape[1]
        lines = []
        for key, (value, single_instance) in annotations_config.items():
            for rect in get_rects(annotation, value, single_instance=single_instance):
                xc, yc, bw, bh = xml_to_yolo_bbox(rect, w, h)
                lines.append(f'{get_label_from_key(key)} {xc} {yc} {bw} {bh}')
        out_name = os.path.basename(file).replace('.png', '.txt')
        with open(os.path.join(output_directory, out_name), 'w') as f_out:
            f_out.write('\n'.join(lines) + ('\n' if lines else ''))
