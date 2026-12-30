#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9,<3.13"
# dependencies = ["numpy", "opencv-python-headless", "ai-edge-litert>=1.2,<1.4", "certifi"]
# ///
"""Find the hair of people in a picture, photo or drawing, with a small AI that runs on this computer's processor.

    from find_hair import find_hair
    where = find_hair(rgb)      # 0-1 for every pixel

Hair and knitting look alike up close: lines side by side with uneven shading. Only the whole picture tells them apart.
It runs as a program of its own, so its library is only loaded here. The model (Google's MediaPipe selfie segmenter,
Apache licence, 16 MB) is downloaded once; pictures never leave the computer.
"""
import hashlib, os, shutil, ssl, subprocess, sys, tempfile, urllib.request
from pathlib import Path
import cv2
import numpy as np

FILE = Path.home() / ".cache/gpt-image-denoiser/selfie_multiclass_256x256.tflite"
SITE = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/"
SUM = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
HAIR, SKIN, FACE, CLOTHES = 1, 2, 3, 4      # what the model tells apart, besides background (0) and other things (5)


def model_file():
    if not FILE.exists():
        import certifi      # some Python installs come without certificates of their own
        FILE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SITE + FILE.name, timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SUM:
            raise RuntimeError(f"{FILE.name} didn't download correctly")
        part = FILE.with_suffix(f".{os.getpid()}")
        part.write_bytes(data)
        part.replace(FILE)
    return FILE


def work(src, dst):
    from ai_edge_litert.interpreter import Interpreter
    net = Interpreter(str(model_file()), num_threads=2)
    net.allocate_tensors()
    net.set_tensor(net.get_input_details()[0]["index"], np.load(src)[None])
    net.invoke()
    p = net.get_tensor(net.get_output_details()[0]["index"])[0]
    p = np.exp(p - p.max(2, keepdims=True))
    p /= p.sum(2, keepdims=True)
    # holes inside hair (a parting, a dark patch) are filled, unless the model is sure that something else is there
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    edge = np.pad(p[..., HAIR], 32)
    full = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, disc)[32:-32, 32:-32]
    np.save(dst, np.maximum(p[..., HAIR], full * (1 - p[..., [SKIN, FACE, CLOTHES]].sum(2))))


def find_hair(rgb):
    uv = os.environ.get("UV") or shutil.which("uv") or shutil.which("uv", path=str(Path.home() / ".local/bin"))
    if not uv:
        raise RuntimeError("finding hair needs uv")
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "in.npy"), Path(tmp, "out.npy")
        np.save(src, cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)
        r = subprocess.run([uv, "run", "--quiet", "--script", str(Path(__file__).resolve()), str(src), str(dst)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode:
            raise RuntimeError((r.stderr.strip().splitlines() or ["finding hair stopped"])[-1])
        p = np.load(dst)
    h, w = rgb.shape[:2]
    p = cv2.dilate(cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR), np.ones((9, 9), np.uint8))    # thin strands at the rim
    return np.clip((p - 0.2) / 0.3, 0, 1).astype(np.float32)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("this is a helper of denoise.py")
    work(sys.argv[1], sys.argv[2])
