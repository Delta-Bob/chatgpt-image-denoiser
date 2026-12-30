#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow", "numpy", "opencv-python-headless"]
# ///
"""Remove the noise from GPT Image pictures and keep the detail.

    uv run denoise.py picture.png

Saves picture-denoised.png beside it; the original is never changed. Everything runs on this computer.
Photos and other pictures full of fine texture are recognised and cleaned gently, so the texture stays (--photo 0 or 1
decides it by hand). It is all image math, without AI.
"""
import argparse, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import picture_core as core
from along import lines_back, noise_along, steady
from freckles import freckles
from print_dots import dots_back


MARK = "gpt-image-denoiser"


def to_8bit(a, top=0, scatter=0.5):
    """Round to whole colour values, scattering the ones near the middle between two so gradients don't form steps.
    More `scatter` (up to 1) hides steps better but adds a faint dot texture; each colour gets its own pattern."""
    h, w = a.shape[:2]
    y, x = np.mgrid[top:top + h, 0:w]
    dots = np.dstack([(52.9829189 * ((0.06711056 * (x + o) + 0.00583715 * (y + 2 * o)) % 1)) % 1 for o in (0, 37, 71)])
    return np.clip(np.floor(a + 0.5 + (dots - 0.5) * scatter), 0, 255).astype(np.uint8)


def even_out(a):
    """Even out clouds and smudges in flat colour and soft shading; nothing is rounded, or fine stripes would form."""
    a = core.even(a.astype(np.float32), 3.0)
    a = core.uncloud(a, core.CLOUD)
    return np.clip(core.unsmudge(a, core.SMUDGE), 0, 255).astype(np.float32)


PHOTO = 14.0    # pictures scoring above this count as photos: most drawings stay below 12, photos start at 20. A wrong guess here only cleans too little


def photo_score(rgb, cleaned):
    """High for photos and photo-like pictures: a lot of fine texture, hardly any flat colour, and soft shading."""
    a = cleaned.astype(np.float32)
    g = core.blur(core.luma(a), 1)
    slope = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 8
    soft = np.clip((core.soft_focus(a).mean() - 0.1) / 0.05, 0, 1)      # ink drawings have texture, but no soft shading
    return float(core.white_level(core.luma(rgb.astype(np.float32))) / max((slope < 0.15).mean(), 0.01) * soft)


def keep_detail(original, cleaned, textured=None, gentle=False):
    """Take the last noise out along the drawing's lines, and put back every detail the cleaning lost.
    `textured` is the picture before flat colour was evened out: crowded spots get their fine texture from it.
    `gentle` leaves out the stronger cleaning along steady lines."""
    a = freckles(original, cleaned)
    where = steady(a) * (not gentle)
    noise = noise_along(a, where)
    if textured is not None:
        x, y = (cv2.Sobel(core.blur(core.luma(a), 1.3), cv2.CV_32F, *o) / 8 for o in ((1, 0), (0, 1)))
        crowded = np.clip((core.blur((np.hypot(x, y) > 1.2).astype(np.float32), 7) - 0.6) / 0.2, 0, 1)      # lines close together
        lost = textured - a
        a = a + (lost - core.blur(lost, 2.5)) * (crowded * (1 - where))[..., None]
    return dots_back(original, lines_back(original, a + noise))


def main():
    p = argparse.ArgumentParser(description="Remove the noise from a picture and keep its detail.")
    p.add_argument("file", type=Path)
    p.add_argument("--photo", type=int, choices=(0, 1), help="1 = treat as a photo, 0 = as a drawing (default: decide by itself)")
    p.add_argument("--gentle", action="store_true", help="clean less along lines, if paint or other soft detail got lost there")
    p.add_argument("-o", "--output", type=Path, help="name of the result (default: picture-denoised.png)")
    p.add_argument("--overwrite", action="store_true", help="replace the result if it is already there")
    p.add_argument("--again", action="store_true", help="clean a picture that was already cleaned")
    a = p.parse_args()
    dst = a.output or a.file.with_name(a.file.stem + "-denoised.png")
    if not a.file.is_file():
        sys.exit(f"{a.file} not found")
    if dst.resolve() == a.file.resolve() or (dst.exists() and not a.overwrite):
        sys.exit(f"{dst} already exists (use --overwrite, or -o for another name)")
    im = Image.open(a.file)
    if getattr(im, "n_frames", 1) > 1:
        sys.exit("this is for still pictures, not animations")
    if im.info.get("Software") == MARK and not a.again:
        sys.exit("this picture was already cleaned; doing it twice only softens it (use --again to do it anyway)")
    im = im.convert("RGBA")
    rgb = np.asarray(im)[..., :3].copy()
    # exact colours until the very end, then rounded once
    base = core.clean(rgb, 1.2, 1.0, True)[0]
    photo = photo_score(rgb, base) > PHOTO if a.photo is None else bool(a.photo)
    if photo:       # the flattening for drawings would wipe out fine texture; half the cleaning takes the grain and leaves it
        print("cleaning gently, to keep its fine texture (--photo 0 cleans more)")
        base = keep_detail(rgb, core.clean(rgb, 0.6, 1.0, True)[0], gentle=a.gentle)
    else:
        base = keep_detail(rgb, even_out(base), base, a.gentle)
    out = Image.fromarray(np.concatenate([to_8bit(base[y:y + 128], y, 1) for y in range(0, len(base), 128)]))   # in strips, to save memory
    if im.getchannel("A").getextrema()[0] < 255:
        out.putalpha(im.getchannel("A"))
    note = PngInfo(); note.add_text("Software", MARK)
    out.save(dst, **({"pnginfo": note, "compress_level": 6} if dst.suffix.lower() == ".png" else {}))
    print("saved", dst)


if __name__ == "__main__":
    main()
