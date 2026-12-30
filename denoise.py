#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow", "numpy", "opencv-python-headless"]
# ///
"""Take the blotchy noise out of GPT Image pictures and keep the detail: freckles, lashes, stitches, single hairs.

    uv run denoise.py picture.png

Saves picture-denoised.png beside it; the original is never changed. Everything runs on this computer.
Photos and photo-like pictures are recognised and cleaned gently, so skin keeps its pores (--photo 0 or 1 decides it
by hand). A small AI finds the hair, so that knitting isn't taken for it; the cleaning itself is image math.
"""
import argparse, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import picture_core as core


MARK = "gpt-image-denoiser"


def to_8bit(a, top=0, scatter=0.5):
    """Round to whole colour values, scattering the ones near the middle between two so gradients don't form steps.
    More `scatter` (up to 1) hides steps better but adds a faint dot texture; each colour gets its own pattern."""
    h, w = a.shape[:2]
    y, x = np.mgrid[top:top + h, 0:w]
    dots = np.dstack([(52.9829189 * ((0.06711056 * (x + o) + 0.00583715 * (y + 2 * o)) % 1)) % 1 for o in (0, 37, 71)])
    return np.clip(np.floor(a + 0.5 + (dots - 0.5) * scatter), 0, 255).astype(np.uint8)


def unblotch(a):
    """Even out clouds and smudges in flat colour and soft shading; nothing is rounded, or fine stripes would form."""
    a = core.even(a.astype(np.float32), 3.0)
    a = core.uncloud(a, core.CLOUD)
    return np.clip(core.unsmudge(a, core.SMUDGE), 0, 255).astype(np.float32)


PHOTO = 14.0    # pictures scoring above this count as photos: drawings so far reach 10, photos start at 21


def photo_score(rgb, cleaned):
    """High for photos and photo-like pictures: a lot of fine texture, hardly any flat colour, and soft shading."""
    a = cleaned.astype(np.float32)
    g = core.blur(core.luma(a), 1)
    slope = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 8
    soft = np.clip((core.soft_focus(a).mean() - 0.1) / 0.05, 0, 1)      # ink drawings have texture, but no soft shading
    return float(core.white_level(core.luma(rgb.astype(np.float32))) / max((slope < 0.15).mean(), 0.01) * soft)


def even_hair(original, cleaned, textured=None):
    """Take smears out of hair, keep every small mark.
    `textured` is the picture before blotches were evened out: knitting and hatching get their fine texture from it."""
    import keep_detail as kd, strands
    from find_hair import find_hair
    from print_dots import dots_back
    J = kd.freckles(original, cleaned)
    try:        # knitting has the same texture as hair, so texture alone can't decide where to work
        hair = np.maximum(strands.field(J), strands.strandlike(J)) * find_hair(original)
    except (RuntimeError, OSError) as e:
        print(f"couldn't look for hair ({e}); leaving it as it is")
        hair = np.zeros(J.shape[:2], np.float32)
    def crowded(a):     # 0-1: lines close together
        x, y = (cv2.Sobel(kd.B(core.luma(a), 1.3), cv2.CV_32F, *o) / 8 for o in ((1, 0), (0, 1)))
        return np.clip((kd.B((np.hypot(x, y) > 1.2).astype(np.float32), 7) - 0.6) / 0.2, 0, 1)

    if textured is not None:
        lost = textured - J
        J = J + (lost - kd.B(lost, 2.5)) * (crowded(J) * (1 - np.minimum(hair, 1)))[..., None]
    out = J
    if hair.max() > 0:      # only the part of the picture with hair in it, plus as far as any step looks
        ys, xs = np.nonzero(hair > 0)
        box = np.s_[max(0, ys.min() - 64):ys.max() + 65, max(0, xs.min() - 64):xs.max() + 65]
        j, area = J[box], np.ascontiguousarray(hair[box])
        dense = crowded(j)
        part = strands.unpatch(strands.unsmear(j, area), area)      # short smears, then wide patches
        part = kd.restore(j, kd.freckles(j, part), area * dense)    # among strands only bold marks come back this way
        part = strands.lines_back(original[box], part, area)        # the strands themselves come back from the original
        inside = (area > 0)[..., None]
        out = J.copy()
        out[box] = np.where(inside, part, j)
    return dots_back(original, out, hair)


def main():
    p = argparse.ArgumentParser(description="Take the blotchy noise out of a picture and keep its detail.")
    p.add_argument("file", type=Path)
    p.add_argument("--photo", type=int, choices=(0, 1), help="1 = treat as a photo, 0 = as a drawing (default: decide by itself)")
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
    if photo:       # the flattening for drawings would wipe out skin; half the cleaning takes the grain and leaves the pores
        print("cleaning it gently, as a photo")
        base = even_hair(rgb, core.clean(rgb, 0.6, 1.0, True)[0])
    else:
        base = even_hair(rgb, unblotch(base), base)
    out = Image.fromarray(np.concatenate([to_8bit(base[y:y + 128], y, 1) for y in range(0, len(base), 128)]))   # in strips, to save memory
    if im.getchannel("A").getextrema()[0] < 255:
        out.putalpha(im.getchannel("A"))
    note = PngInfo(); note.add_text("Software", MARK)
    out.save(dst, **({"pnginfo": note, "compress_level": 6} if dst.suffix.lower() == ".png" else {}))
    print("saved", dst)


if __name__ == "__main__":
    main()
