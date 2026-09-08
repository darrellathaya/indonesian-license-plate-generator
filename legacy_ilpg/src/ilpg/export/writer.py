"""DatasetWriter: streams Samples to disk in CSV / YOLO / VOC formats.

Layout under `root`:

    classes.txt                    one class name per line (YOLO ids)
    {train,val,test}/
        images/000042.jpg
        labels/000042.txt          YOLO: "id cx cy w h" normalized
        voc/000042.xml             Pascal VOC (xmin/ymin/xmax/ymax, exclusive max)
        labels.csv                 "filename,text" per image in the split

Split assignment is a seeded draw per sample, so a given (seed, sample
order) always yields the same dataset.
"""

from __future__ import annotations

import csv
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from ilpg.export.records import CLASSES, Sample

SPLITS = ("train", "val", "test")
FORMATS = ("csv", "yolo", "voc")


class DatasetWriter:
    def __init__(
        self,
        root: str | Path,
        formats: tuple[str, ...] = FORMATS,
        split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
        seed: int | None = None,
        jpeg_quality: int = 95,
    ):
        unknown = set(formats) - set(FORMATS)
        if unknown:
            raise ValueError(f"unknown formats {sorted(unknown)}; have {FORMATS}")
        if not formats:
            raise ValueError("at least one format required")
        if len(split_ratios) != 3 or any(r < 0 for r in split_ratios) or sum(split_ratios) <= 0:
            raise ValueError("split_ratios must be 3 non-negative values with positive sum")

        self.root = Path(root)
        self.formats = tuple(formats)
        self.split_ratios = split_ratios
        self.jpeg_quality = jpeg_quality
        self._rng = random.Random(seed)
        self._index = 0
        self._csv_rows: dict[str, list[tuple[str, str]]] = {s: [] for s in SPLITS}
        self.counts: dict[str, int] = {s: 0 for s in SPLITS}

        for split in SPLITS:
            (self.root / split / "images").mkdir(parents=True, exist_ok=True)
            if "yolo" in self.formats:
                (self.root / split / "labels").mkdir(parents=True, exist_ok=True)
            if "voc" in self.formats:
                (self.root / split / "voc").mkdir(parents=True, exist_ok=True)

    def add(self, sample: Sample) -> tuple[str, str]:
        """Write one sample; returns (split, image filename)."""
        split = self._rng.choices(SPLITS, weights=self.split_ratios)[0]
        stem = f"{self._index:06d}"
        self._index += 1
        self.counts[split] += 1

        image_name = f"{stem}.jpg"
        Image.fromarray(sample.image).save(
            self.root / split / "images" / image_name, quality=self.jpeg_quality
        )
        if "csv" in self.formats:
            self._csv_rows[split].append((image_name, sample.text))
        if "yolo" in self.formats:
            self._write_yolo(self.root / split / "labels" / f"{stem}.txt", sample)
        if "voc" in self.formats:
            self._write_voc(self.root / split / "voc" / f"{stem}.xml", sample, image_name)
        return split, image_name

    @staticmethod
    def _write_yolo(path: Path, sample: Sample) -> None:
        height, width = sample.image.shape[:2]
        lines = []
        for box in sample.boxes:
            cx = (box.x + box.w / 2) / width
            cy = (box.y + box.h / 2) / height
            lines.append(
                f"{box.class_id} {cx:.6f} {cy:.6f} {box.w / width:.6f} {box.h / height:.6f}"
            )
        path.write_text("\n".join(lines) + "\n")

    @staticmethod
    def _write_voc(path: Path, sample: Sample, image_name: str) -> None:
        height, width = sample.image.shape[:2]
        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = image_name
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(width)
        ET.SubElement(size, "height").text = str(height)
        ET.SubElement(size, "depth").text = "3"
        for box in sample.boxes:
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = box.label
            bnd = ET.SubElement(obj, "bndbox")
            ET.SubElement(bnd, "xmin").text = str(box.x)
            ET.SubElement(bnd, "ymin").text = str(box.y)
            ET.SubElement(bnd, "xmax").text = str(box.x + box.w)
            ET.SubElement(bnd, "ymax").text = str(box.y + box.h)
        ET.ElementTree(root).write(path, encoding="unicode", xml_declaration=True)

    def close(self) -> None:
        """Write classes.txt and per-split CSVs."""
        (self.root / "classes.txt").write_text("\n".join(CLASSES) + "\n")
        if "csv" in self.formats:
            for split in SPLITS:
                with open(self.root / split / "labels.csv", "w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(("filename", "text"))
                    writer.writerows(self._csv_rows[split])

    def __enter__(self) -> "DatasetWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
