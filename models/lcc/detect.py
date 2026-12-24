"""Executable Phase 4 preprocessing → LCC example without neural weights."""

from pathlib import Path
import sys

_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "preprocessing" / "code"))
from preprocessing.code.binary_mask import generate_mask, read_rgb
if __package__:
    from .largest_component import largest_component
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from largest_component import largest_component


def detect_image(path, area_threshold=0.0):
    rgb = read_rgb(path)
    _, mask = generate_mask(rgb, variant="V0")
    detection, component_count = largest_component(mask, area_threshold=area_threshold)
    return detection, component_count, mask.shape


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python models/lcc/detect.py path/to/image.jpg")
    detection, components, shape = detect_image(sys.argv[1])
    print({"shape": shape, "components": components, "detection": detection})
