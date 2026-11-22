"""Build the calibration set for activation quantization.

Activation encodings need data, and that data must not be the evaluation corpus.
This takes a fixed random draw of natural images from a source directory and
writes centre crops with the Kodak geometry (768x512), so calibration sees the
same resolution the evaluation does.

    python scripts/rdc/make_calib_set.py --src <dir with natural images>
"""
import argparse
import glob
import json
import os
import random

from PIL import Image

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Directory of source images (e.g. the DIV2K training set).")
    ap.add_argument("--source_name", default="DIV2K train", help="Name of the source set, recorded in the manifest.")
    ap.add_argument("--out", default="datasets/calib_div2k")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(args.src, "*")) if f.lower().endswith(EXTS))
    if len(files) < args.n:
        raise SystemExit(f"{len(files)} images in {args.src}, need {args.n}")
    picks = sorted(random.Random(args.seed).sample(files, args.n))

    os.makedirs(args.out, exist_ok=True)
    manifest = []
    for f in picks:
        im = Image.open(f).convert("RGB")
        w, h = im.size
        if w < args.width or h < args.height:
            raise SystemExit(f"{os.path.basename(f)} is {w}x{h}, smaller than the crop")
        left, top = (w - args.width) // 2, (h - args.height) // 2
        box = (left, top, left + args.width, top + args.height)
        name = os.path.splitext(os.path.basename(f))[0] + ".png"
        im.crop(box).save(os.path.join(args.out, name))
        manifest.append({"source": os.path.basename(f), "source_size": [w, h], "crop_box": list(box)})

    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump({"source_set": args.source_name, "n_source_images": len(files),
                   "seed": args.seed, "crop": [args.width, args.height], "images": manifest}, fh, indent=1)
    print(f"{len(manifest)} crops of {args.width}x{args.height} -> {args.out}")


if __name__ == "__main__":
    main()
