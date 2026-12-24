"""Generate lossless binary masks from one image or a directory tree."""

import argparse
from pathlib import Path

try:
    from .binary_mask import generate_mask, generate_stages, read_rgb, save_mask, save_stages
except ImportError:  # Direct execution from the repository root
    from binary_mask import generate_mask, generate_stages, read_rgb, save_mask, save_stages


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def process_one(input_path, output_path, variant, stages_root=None):
    rgb = read_rgb(input_path)
    if stages_root is not None:
        stages = generate_stages(rgb, variant)
        save_mask(stages["mask"], output_path)
        save_stages(stages, stages_root)
    else:
        _, mask = generate_mask(rgb, variant)
        save_mask(mask, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--input-dir", type=Path)
    parser.add_argument("--output", type=Path, help="Output PNG for --image")
    parser.add_argument("--output-dir", type=Path, help="Output directory for --input-dir")
    parser.add_argument("--variant", default="V0", choices=("V0", "V1", "V2", "V3"))
    parser.add_argument("--stages-dir", type=Path, help="Optional directory for stage PNGs")
    args = parser.parse_args()

    if args.image:
        if args.output is None:
            parser.error("--output is required with --image")
        process_one(args.image, args.output, args.variant, args.stages_dir)
        print(args.output)
        return

    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    if args.output_dir is None:
        parser.error("--output-dir is required with --input-dir")
    files = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    for path in files:
        relative = path.relative_to(args.input_dir).with_suffix(".png")
        output = args.output_dir / relative
        stages = None if args.stages_dir is None else args.stages_dir / relative.with_suffix("")
        process_one(path, output, args.variant, stages)
    print(f"Processed {len(files)} images into {args.output_dir}")


if __name__ == "__main__":
    main()
