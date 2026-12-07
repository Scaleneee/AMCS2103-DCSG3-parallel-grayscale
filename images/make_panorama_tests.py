"""
AMCS2103 Parallel and Distributed Computing
Test image generator: real panorama -> 10 test images (10:1 ratio)

Takes ONE real photo (ideally a panorama), crops its centre to a 10:1
(width : height) ratio, and resizes it to the 10 test sizes used in the
results table. The same images are used by grayscale_seq, the OpenMP,
MPI and CUDA versions, so every version is tested on identical data.

Usage:
    python make_panorama_tests.py <panorama image> [output folder]

Example:
    python make_panorama_tests.py panorama.jpg test_images

Requires Pillow:  pip install pillow
"""

import os
import sys
import time

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # allow very large images (up to 302.5 million pixels)

# Test cases: (width, height), all with a 10:1 ratio
SIZES = [
    (10000, 1000), (15000, 1500), (20000, 2000), (25000, 2500), (30000, 3000),
    (35000, 3500), (40000, 4000), (45000, 4500), (50000, 5000), (55000, 5500),
]
RATIO = 10  # width : height


def crop_to_ratio(img, ratio):
    """Crop the centre of the image so that width / height == ratio."""
    w, h = img.size
    if w / h > ratio:                      # too wide: trim the left and right
        new_w = h * ratio
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))
    new_h = w // ratio                     # too tall: trim the top and bottom
    top = (h - new_h) // 2
    return img.crop((0, top, w, top + new_h))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    source_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) >= 3 else "."

    if not os.path.isfile(source_path):
        sys.exit(f"Error: cannot find '{source_path}'.")
    os.makedirs(out_dir, exist_ok=True)

    try:
        src = Image.open(source_path).convert("RGB")
    except Exception as e:
        sys.exit(f"Error: cannot open '{source_path}' as an image: {e}")

    print(f"Source image : {source_path}  ({src.size[0]} x {src.size[1]})")
    src = crop_to_ratio(src, RATIO)
    print(f"Cropped to   : {src.size[0]} x {src.size[1]}  (10:1)")
    if src.size[0] < SIZES[-1][0]:
        print(f"Note: source is narrower than {SIZES[-1][0]} px, so the larger "
              f"sizes are upscaled (slightly blurry, fine for timing).")
    print()

    for w, h in SIZES:
        start = time.time()
        out_path = os.path.join(out_dir, f"img_{w}x{h}.png")
        src.resize((w, h), Image.BICUBIC).save(out_path, compress_level=1)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"Saved {out_path:<40} {w*h:>12,} pixels  {size_mb:8.1f} MB  "
              f"({time.time() - start:.1f} s)")

    print("\nDone. Use these images for the sequential, OpenMP, MPI and CUDA versions.")


if __name__ == "__main__":
    main()
