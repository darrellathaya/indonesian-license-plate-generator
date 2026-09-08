"""
Pascal VOC XML export for backward compatibility and legacy toolchains.
"""
import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import List, Tuple


class PascalVOCExporter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self._labels_dir = os.path.join(output_dir, 'voc_labels')
        os.makedirs(self._labels_dir, exist_ok=True)

    def export_split(self, split_name: str, samples: List[Tuple], images_dir: str):
        """Export VOC XML labels for a dataset split."""
        voc_dir = os.path.join(self._labels_dir, split_name)
        os.makedirs(voc_dir, exist_ok=True)

        for plate, metadata, sample_id in samples:
            filename = f"{sample_id:06d}.png"
            w, h = plate.size

            root = ET.Element("annotation")
            ET.SubElement(root, "filename").text = filename

            size = ET.SubElement(root, "size")
            ET.SubElement(size, "width").text = str(w)
            ET.SubElement(size, "height").text = str(h)
            ET.SubElement(size, "depth").text = "3" if plate.mode == "RGB" else "1"

            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = "license_plate"
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"

            bbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bbox, "xmin").text = "0"
            ET.SubElement(bbox, "ymin").text = "0"
            ET.SubElement(bbox, "xmax").text = str(w)
            ET.SubElement(bbox, "ymax").text = str(h)

            # Pretty print XML
            rough_string = ET.tostring(root, encoding="utf-8")
            parsed = minidom.parseString(rough_string)
            xml_str = parsed.toprettyxml(indent="  ")
            if xml_str.startswith('<?xml'):
                xml_str = xml_str.split('?>', 1)[1].lstrip()

            xml_path = os.path.join(voc_dir, f"{sample_id:06d}.xml")
            with open(xml_path, 'w', encoding='utf-8') as f:
                f.write(xml_str)

        print(f"[VOCExporter] Exported {split_name}: {voc_dir}")