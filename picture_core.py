"""Shared picture maths: grain removal that keeps real marks, and evening out flat colour."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import cv2
import ctypes
import os
import sys
import numpy as np

blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
OPP = np.float32([[1, 1, 1], [1, 0, -1], [.5, -1, .5]]); OPP /= np.linalg.norm(OPP, axis=1, keepdims=True)
_d = np.float32([[np.cos((2 * x + 1) * k * np.pi / 16) * (np.sqrt(1 / 8) if k == 0 else .5) for x in range(8)] for k in range(8)])
D2 = np.kron(_d, _d).astype(np.float32)          # 8x8 cosine transform as one 64x64 matrix
STEP = 2
FAINT = 4.0  # beside lines, unevenness up to this many times the grain is smoothed away
ALIKE = 1.5  # how different two pixels there may be to be averaged, as a share of that, all three colours added up
DENSE = 2.0  # unevenness this many times stronger than the grain over a whole spot is texture and stays
TRUSTED = 0.9  # how much less a found mark needs
JUMP = 20.0  # colour steps bigger than this (0-255) are drawn edges, not banding
LINE = 8     # how close to a line (in drawn pixels) counts as beside it
DRIFT = 0.8  # how far (0-255) evening may shift the colour of an area
CRISP, WALL = 1.5, 2.0   # colour change per pixel (0-255) from which an edge is drawn, and how firmly it then stops colour
STEADY = 0.15             # share of its reach a slope needs as room before it is trusted
SMALL, BIG = 2.0, 24.0   # clouds are between these sizes, in pixels
CLOUD = 7.0  # strongest cloud (0-255) that is removed completely
AROUND, SPOTS = 48.0, 160  # how far to look for an area's true colour, and at how many spots
ALIKE_AREA = 18.0    # colours within this (0-255) may be the same area
SMUDGE = 10.0        # strongest smudge that is removed completely
OUTLINE = 0.4        # share of its strength a drawn shape gains from one pixel to the next at its outline
LEVEL = 0.11         # a drawn area is level: its slope per pixel is below this share of its strength
FOLLOW, STRAY = 40.0, 14.0  # how far to follow a line to even it out, and the largest difference evened
RIM = 0.12           # beside a line, only tints weaker than this share of the line's contrast are smudges
ROOMY = 8.0          # half the width, in pixels, from which a shape counts as an area of its own
TILE = 24     # size of the areas in which grain strength is measured
FINE, WIDE = 1.3, 3.0

if sys.platform == "linux":       # there, every thread hoards the memory it has freed; sharing two pools halves the peak
    try:
        ctypes.CDLL(None).mallopt(-8, 2)
    except (OSError, AttributeError):
        pass


def in_order(job, items, n=4):
    """Run jobs a few at a time and hand back results in order, so little memory is held."""
    with ThreadPoolExecutor(n) as pool:
        running = deque()
        for item in items:
            if len(running) == n:
                yield running.popleft().result()
            running.append(pool.submit(job, item))
        while running:
            yield running.popleft().result()


def white_level(g):
    """Grain strength of one channel; the quietest direction is used so stripes don't count as grain."""
    out = []
    for a in (g[1:-1] * 2 - g[:-2] - g[2:], (g[:, 1:-1] * 2 - g[:, :-2] - g[:, 2:])):
        out.append(np.median(np.abs(a[::2, ::2])) / 0.6745 / np.sqrt(6))
    return float(min(out))


def transform(p, back=False):
    """The cosine transform of a list of 8x8 patches, or back again."""
    return p @ (D2 if back else D2.T)


def transform_small(p, back=False):
    """The same, rows first and then columns: less work, but only faster where matrix products are slow, as in browsers."""
    m = np.ascontiguousarray(_d if back else _d.T)
    for _ in range(2):
        p = cv2.gemm(np.ascontiguousarray(p).reshape(-1, 8), m, 1, None, 0).reshape(-1, 8, 8).transpose(0, 2, 1)
    return p.reshape(-1, 64)


def patches(g):
    v = np.lib.stride_tricks.sliding_window_view(g, (8, 8))[::STEP, ::STEP]
    return v.reshape(-1, 64), v.shape[:2]


def grain_shape(chan):
    """Typical grain in each of the 64 frequencies, learned from the calmest patches."""
    p = np.lib.stride_tricks.sliding_window_view(chan, (8, 8))[::5, ::5].reshape(-1, 64)
    p = transform(p)
    p = p[np.argsort((p[:, [1, 2, 8, 9, 16]] ** 2).sum(1))[:max(200, len(p) // 4)]]
    s = np.sqrt(np.median(p ** 2, 0)) / 0.6745
    w = white_level(chan)
    s[0] = np.median(s[[1, 8, 9]])
    return np.clip(s, 0.5 * w + 0.15, 4 * w + 1.0)


def degrain(rgb, strength=1.0):
    h, w = rgb.shape[:2]
    pad = 8
    ph, pw = pad + (-h) % 2, pad + (-w) % 2
    mode = "reflect" if min(h, w) > 12 else "edge"
    a = np.pad(rgb.astype(np.float32) @ OPP.T, ((pad, ph), (pad, pw), (0, 0)), mode)
    S = [grain_shape(a[..., c]) * strength for c in range(3)]
    H, W = a.shape[:2]

    def go(pilot):
        def strip(y):
            cut = slice(y, min(y + rows + 6, H))
            C, shape = [], None
            for c in range(3):
                p, shape = patches(a[cut, :, c]); q = transform(p)
                if pilot is None:
                    g = (np.abs(q) > 2.7 * S[c]).astype(np.float32)
                else:
                    b = transform(patches(pilot[cut, :, c])[0]) ** 2; g = b / (b + S[c] ** 2)
                g[:, 0] = 1
                C.append((q * g, (g ** 2).sum(1)))
            wt = 1 / sum(e for _, e in C)
            R = np.stack([transform(q * wt[:, None], True) for q, _ in C], -1).reshape(*shape, 8, 8, 3)
            wt = wt.reshape(*shape, 1); ny, nx = shape
            acc = np.zeros((2 * ny + 6, W, 3), np.float32); den = np.zeros((2 * ny + 6, W, 1), np.float32)
            for i in range(8):
                for j in range(8):
                    acc[i:i + 2 * ny:2, j:j + 2 * nx:2] += R[:, :, i, j]
                    den[i:i + 2 * ny:2, j:j + 2 * nx:2] += wt
            return y, acc, den

        acc = np.zeros((H, W, 3), np.float32); den = np.zeros((H, W, 1), np.float32)
        for y, p, q in in_order(strip, range(0, H - 7, rows)):
            acc[y:y + len(p)] += p; den[y:y + len(q)] += q
        return acc / np.maximum(den, 1e-9)

    rows = 96
    out = go(go(None))
    return (out @ OPP)[pad:pad + h, pad:pad + w], S


def spread(x):
    return float(np.median(np.abs(x[::2, ::2])) / 0.6745) + 1e-3


def spread_near(x):
    """Like `spread`, but measured around each spot: GPT's grain is several times stronger in some areas than others."""
    h, w = x.shape
    rows, cols = max(h // TILE, 1), max(w // TILE, 1)
    a = np.abs(cv2.resize(x, (cols * TILE, rows * TILE), interpolation=cv2.INTER_NEAREST))
    m = np.median(a.reshape(rows, TILE, cols, TILE).transpose(0, 2, 1, 3).reshape(rows, cols, -1), -1) / 0.6745
    m = cv2.blur(np.maximum(m, spread(x)).astype(np.float32), (3, 3), borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def marks(left, base, need=4.6, floor=0.0, near=False):
    """0-1 map of leftovers too strong to be grain: dots, thin strokes."""
    best = np.zeros(left.shape[:2], np.float32)
    m = left @ OPP.T
    for c, extra in ((0, 1), (1, 1.15), (2, 1.15)):
        for s in (0.65, 1.1):
            b = blur(m[..., c], s)
            best = np.maximum(best, np.abs(b) / (np.maximum(spread_near(b) if near else spread(b), floor * 0.28 / s) * extra))
    # beside strong edges the leftovers are mostly the edge itself, so ask for more there
    g = blur(base @ OPP.T[:, 0], 1)
    slope = cv2.dilate(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 8, np.ones((5, 5)))
    best = best / (1 + np.maximum(slope - 1.5, 0) / 3)
    core = (best > need).astype(np.uint8)
    grow = cv2.dilate(core, np.ones((5, 5), np.uint8)) & (best > need * 0.45).astype(np.uint8)
    return np.clip(blur(cv2.dilate(np.maximum(core, grow), np.ones((3, 3), np.uint8)).astype(np.float32), 0.5), 0, 1)


def put_back(out, left, k, level):
    """Return marks to the picture, but only as far as they rise above the grain around them."""
    power = blur((left ** 2).mean(2), 0.8)
    share = np.clip(1.6 * (1 - level ** 2 / (power + 1e-3)), 0, 1)
    return out + left * (k * share)[..., None]


def clean(rgb, strength=1.0, detail=1.0, near=False):
    """`near` judges marks against the grain around them: right for stills, but it brings out the stair-steps in GIF frames."""
    src = rgb.astype(np.float32)
    out, S = degrain(src, strength)
    level = float(np.mean([s[36:].mean() for s in S]))
    # look for marks against a very plain version of the picture, so each one is seen at full strength
    plain = cv2.medianBlur(np.clip(out, 0, 255).astype(np.uint8), 7).astype(np.float32)
    k = np.maximum(marks(src - out, out, 4.6 / detail, near=near), marks(src - plain, plain, 5.5 / detail, level * 0.6))
    grain = (src - out) @ OPP.T[:, 0]
    out = put_back(out, src - out, k, level * spread_near(grain) / spread(grain) if near else level)
    out = even(out, 1.6 + 0.28 * level, protect=k, beside=near, grain=level)
    return np.clip(out, 0, 255), level, k


def luma(a):
    return a @ np.float32([0.299, 0.587, 0.114])


def even_far(a, step, width=1.0, protect=None, beside=True):
    """Replace faint unevenness (leftover noise, colour steps) by smooth shading."""
    f = 4 if min(a.shape[:2]) >= 64 else 1
    h, w = a.shape[:2]
    small = cv2.resize(a, (max(w // f, 1), max(h // f, 1)), interpolation=cv2.INTER_AREA)
    reach = 4.5 * width * 4 / f
    s = small
    for _ in range(2):
        s = cv2.bilateralFilter(s, int(min(reach * 2, 24)) * 2 + 1, 5 * step, reach)
    # a run of several steps in a row is banding, one lone step is drawn shading
    g = luma(small)
    tilt = lambda q: cv2.magnitude(cv2.Sobel(blur(g, q), cv2.CV_32F, 1, 0), cv2.Sobel(blur(g, q), cv2.CV_32F, 0, 1))
    n, m = 5 * width * 4 / f, 8 * width * 4 / f
    t = blur(tilt(n), 2)
    stairs = np.clip((blur(tilt(m), 2) / (t + 0.02) - 0.78) / 0.1, 0, 1) * (t > 0.6)
    # never near a real edge: a wide average there would drag its colour in
    k = np.ones((int(2.8 * reach) * 2 + 1,) * 2, np.uint8)
    stairs = stairs * np.clip((60 - (cv2.dilate(small, k) - cv2.erode(small, k)).max(2)) / 10, 0, 1)
    if beside:   # colour steps are small; a bigger jump is the edge of something drawn, even between two dark colours
        jump = (cv2.dilate(small, np.ones((3, 3))) - cv2.erode(small, np.ones((3, 3)))).max(2)
        stairs = stairs * np.clip((JUMP - cv2.dilate(jump, k)) / 4, 0, 1)
    stairs = cv2.erode(stairs.astype(np.float32), np.ones((5, 5)))
    if stairs.max() > 0:
        wide = blur(small, 1.4 * reach)
        s = s + (wide - s) * stairs[..., None]
    up = cv2.resize(s, (w, h), interpolation=cv2.INTER_CUBIC)
    lim = step * (1 + 1.6 * cv2.resize(stairs, (w, h), interpolation=cv2.INTER_LINEAR))
    left = a - up
    keep = np.clip((np.abs(blur(left, 0.6 * width)).max(2) / lim - 1) / 0.5, 0, 1)
    # dot shading, hatching and weaves cancel out when blurred, so judge them by how strong they are
    rough = np.sqrt(blur((left ** 2).mean(2), 1.6 * width)) / (lim * 0.9)
    keep = np.maximum(keep, np.clip((rough - 1) / 0.4, 0, 1))
    keep = cv2.dilate(keep, np.ones((3, 3)))
    if protect is not None:
        keep = np.maximum(keep, protect)
    return up + left * blur(keep, 0.5 * width)[..., None], cv2.resize(stairs, (w, h), interpolation=cv2.INTER_LINEAR)


def even(a, step, width=1.0, protect=None, beside=True, grain=0.0):
    """Even out flat colour. Open areas are done on a small copy, which reaches far. Beside lines that copy mixes
    the line with its surroundings, so there it is done at full size, averaging only pixels whose colours
    differ no more than the picture's own `grain` explains (0: leave what is beside lines as it is)."""
    far, stairs = even_far(a, step, width, protect, beside)
    if not beside:
        return far
    near = a
    if grain > 0:
        d, limit = int(4 * width) * 2 + 1, FAINT * grain
        for _ in range(2):
            near = cv2.bilateralFilter(near, d, ALIKE * limit, 2.5 * width)
        left = a - near
        # where a mark was found, less is needed to keep it; not nothing, or stray grain beside lines would stay too
        need = limit * (1 - TRUSTED * protect) if protect is not None else limit
        keep = np.clip(np.abs(blur(left, 0.6 * width)).max(2) / need * 2 - 1, 0, 1)
        # weaves, brushwork and close lines are dense and stronger than grain can be
        keep = np.maximum(keep, np.clip(np.sqrt(blur((left ** 2).mean(2), 1.6 * width)) / (DENSE * grain) * 2 - 1, 0, 1))
        near = near + left * blur(cv2.dilate(keep, np.ones((3, 3))), 0.5 * width)[..., None]
    r = np.ones((int(LINE * width) * 2 + 1,) * 2, np.uint8)
    mixed = np.clip(((cv2.dilate(near, r) - cv2.erode(near, r)).max(2) - 2 * step) / (2 * step), 0, 1)
    mixed = blur(mixed, 2 * width) * (1 - stairs)
    out = far + (near - far) * mixed[..., None]
    # evening may not shift the colour of a whole area; only runs of colour steps are allowed to move
    shift = blur(out - a, 3 * width)
    over = shift - np.clip(shift, -DRIFT, DRIFT)
    return out - over * (1 - stairs)[..., None]


def resist(wall, reach):
    """How much of its neighbour's colour each pixel takes on in `flow`: one map per pass."""
    maps = []
    for turn in range(3):
        r = reach * np.sqrt(3) * 2 ** (2 - turn) / np.sqrt(4 ** 3 - 1)
        maps.append([np.exp(-np.sqrt(2) / r - w * reach / r)[..., None] for w in wall])
    return maps


def flow(a, maps):
    """Average along rows and columns, but hardly across a wall; `maps` comes from `resist`."""
    for pair in maps:
        for axis in (1, 0):
            v = (a if axis == 0 else a.transpose(1, 0, 2)).copy()
            rows, walls, t = list(v), list(pair[axis]), np.empty_like(v[0])      # lists and one spare row: these loops are long
            for there in (1, -1):
                for last, now, w in zip(rows[::there], rows[::there][1:], walls[::there]):
                    np.subtract(last, now, out=t); np.multiply(t, w, out=t); np.add(now, t, out=now)
            a = v if axis == 0 else v.transpose(1, 0, 2)
    return a


def soft_focus(a, width=1.0):
    """0-1 map of places shaded softly on purpose: photos, blurred backgrounds. They are full of slopes that are
    neither flat nor crisp. Flat drawn colour has hardly any, even when it is noisy."""
    slopes = [cv2.Sobel(a, cv2.CV_32F, *o) / 8 * width for o in ((1, 0), (0, 1))]
    d = np.maximum(*[np.abs(v).max(2) for v in slopes])
    near = cv2.dilate(d, np.ones((int(2 * width) * 2 + 1,) * 2, np.uint8))
    # a wide even gradient, such as a sunset, is no blur: there each slope is much like the average one around it
    calm = (near < 5).astype(np.float32)
    share = blur(calm, 24 * width)[..., None] + 1e-3
    odd = np.maximum(*[np.abs(v - blur(v * calm[..., None], 24 * width) / share).max(2) for v in slopes])
    share = blur(((d > 0.8) & (d < 4) & (near < 5) & (odd > 0.3 * d)).astype(np.float32), 16 * width)
    return np.clip((share - 0.1) / 0.15, 0, 1)


def slope_fit(a, wall, reach):
    """What a smooth slope through the surrounding colour gives at each pixel. A plain average bends a gradient where
    an edge cuts off one side of it; a fitted slope does not."""
    maps = resist(wall, reach)
    mean = lambda v: flow(v, maps)
    y, x = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float64)[..., None]
    mx, my, ma = mean(x), mean(y), mean(a.astype(np.float64))
    steady = (reach * STEADY) ** 2          # too little room to measure a slope: lean towards the average
    xx, yy, xy = mean(x * x) - mx * mx + steady, mean(y * y) - my * my + steady, mean(x * y) - mx * my
    room = xx * yy - xy * xy
    for i in range(a.shape[2]):             # one colour at a time: these are the largest arrays of the whole program
        c, m = a[..., i:i + 1], ma[..., i:i + 1]
        xc, yc = mean(x * c) - mx * m, mean(y * c) - my * m
        m += ((yy * xc - xy * yc) * (x - mx) + (xx * yc - xy * xc) * (y - my)) / room
    return ma.astype(np.float32)


def uncloud(a, most=None, width=1.0):
    """Remove the soft noise GPT leaves in areas of one colour. A drawn edge is crisp; noise fades in and out.
    So colour may spread across gentle changes and stops at crisp ones. Wide gradients stay, and so do small marks."""
    most = CLOUD if most is None else most
    drawn = 1 - soft_focus(a, width)[..., None]
    if most <= 0 or drawn.max() == 0:
        return a
    wall = []
    for v in (a, a.transpose(1, 0, 2)):
        jump = np.abs(np.diff(v, axis=0)).max(2) * width
        wall.append(np.maximum(jump - CRISP, 0) * WALL)
    near = resist(wall, SMALL * width)
    small = flow(a, near)
    small += flow(a - small, near)      # second go at what is left keeps fine shapes in place
    del near
    cloud = small - slope_fit(small, wall, BIG * width)
    size = np.abs(cloud).max(2, keepdims=True)
    return a - cloud * np.clip(2 - size / most, 0, 1) * drawn


def home_colour(a, width=1.0):
    """The colour of the drawn area each pixel belongs to, with its slope, judged from similar colours around it.
    Looking past lines matters: a gap between two lines can be smudged all over, but the sky beyond is not."""
    h, w = a.shape[:2]
    reach = AROUND * width
    def scatter(n):                                   # evenly scattered spots in a disc
        turn, far = np.arange(n) * 2.399963, reach * np.sqrt((np.arange(n) + 0.5) / n)
        return np.unique(np.round(np.stack([far * np.sin(turn), far * np.cos(turn)], 1)).astype(int), axis=0)

    slope = np.maximum(np.abs(cv2.Sobel(a, cv2.CV_32F, 1, 0)), np.abs(cv2.Sobel(a, cv2.CV_32F, 0, 1))).max(2) / 8 * width
    calm = 0.03 + np.exp(-(slope / CRISP) ** 2)
    pad = int(np.ceil(reach)) + 1
    A = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    C = cv2.copyMakeBorder(calm, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    planes, guide, trust = np.ascontiguousarray(A.transpose(2, 0, 1)), a, None
    del A

    def strip(y0):      # one plane per colour and no new arrays inside the loop: that is what keeps it fast
        y1 = min(y0 + 32, h)
        g = guide[y0:y1]
        g3, size = np.ascontiguousarray(g.transpose(2, 0, 1)), g.shape[:2]
        flat, down, side = (np.zeros((4,) + size, np.float32) for _ in range(3))      # sums of weight and colour: plain, by row, by column
        bent = np.zeros((3,) + size, np.float32)
        v, vv, t = np.empty((3,) + size, np.float32), np.empty((3,) + size, np.float32), np.empty(size, np.float32)
        part = np.empty((4,) + size, np.float32)
        for dy, dx in spots:
            q = np.s_[y0 + pad + dy:y1 + pad + dy, pad + dx:pad + dx + w]
            np.subtract(planes[(slice(None),) + q], g3, out=v); np.multiply(v, v, out=vv)
            np.maximum(vv[0], vv[1], out=t); np.maximum(t, vv[2], out=t)
            t *= -1 / (ALIKE_AREA * ALIKE_AREA); t += 1; np.maximum(t, 0, out=t); t *= t; t *= C[q]
            u, z = dy / reach, dx / reach
            part[0] = t; np.multiply(v, t, out=part[1:])
            flat += part
            for i, p in enumerate(part):
                cv2.scaleAdd(p, u, down[i], down[i]); cv2.scaleAdd(p, z, side[i], side[i])
            for i, f in enumerate((u * u, z * z, u * z)):
                cv2.scaleAdd(t, f, bent[i], bent[i])
        m = [flat[0], down[0], side[0], *bent, *flat[1:], *down[1:], *side[1:]]
        n = m[0] + 1e-6
        u, z = m[1] / n, m[2] / n
        uu, zz, uz = m[3] / n - u * u + STEADY ** 2, m[4] / n - z * z + STEADY ** 2, m[5] / n - u * z
        room = uu * zz - uz * uz
        out = np.empty_like(g)
        for c in range(3):
            e = m[6 + c] / n
            eu, ez = m[9 + c] / n - e * u, m[12 + c] / n - e * z
            out[..., c] = g[..., c] + e - ((zz * eu - uz * ez) * u + (uu * ez - uz * eu) * z) / room
        return out, m[0] / len(spots)

    for n in (int(SPOTS) // 3, int(SPOTS)):           # a rough look first; the full one starts from its answer
        spots = scatter(n)
        parts = list(in_order(strip, range(0, h, 32), min(8, os.cpu_count() or 4)))
        guide, trust = np.concatenate([p for p, _ in parts]), np.concatenate([t for _, t in parts])
    return guide, trust


def unsmudge(a, most=None, width=1.0):
    """Remove smudges that lean against lines or fill small gaps. Each spot that strays from its area's colour is
    judged as a whole: drawn shapes have a crisp outline, however faint they are; smudges fade out."""
    most = SMUDGE if most is None else most
    drawn = 1 - soft_focus(a, width)
    if most <= 0 or drawn.max() == 0:
        return a
    home, trust = home_colour(a, width)
    off = a - home
    size = np.abs(off).max(2)
    one, two = (np.ones((int(k * width) * 2 + 1,) * 2, np.uint8) for k in (1, 2))
    edge = (cv2.dilate(home, one) - cv2.erode(home, one)).max(2) > most       # two areas meet, or a line runs here
    line = cv2.dilate((edge | (size > 2 * most)).astype(np.uint8), one) > 0
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (int(width) * 2 + 1,) * 2)
    side = off.sum(2) > 0
    slope = cv2.magnitude(cv2.Sobel(size, cv2.CV_32F, 1, 0), cv2.Sobel(size, cv2.CV_32F, 0, 1)) / 8 * width
    keep = np.zeros_like(size)
    for half in (side, ~side):
        mask = (size > 1.5) & half & ~line
        n, spot = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        # judge the outline only where it is clear of lines: next to one, everything looks crisp
        rim = mask & (cv2.dilate(((size <= 1.5) | ~half).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        own = np.where(half, size, 0).astype(np.float32)
        # the jump from one pixel to the next: over a wider window any small smudge would look crisp
        step = np.maximum(cv2.dilate(own, cross) - own, own - cv2.erode(own, cross))
        total = lambda where, what: np.bincount(spot[where], what[where], minlength=n)
        count = total(rim, np.ones_like(size))
        tall = np.sqrt(total(mask, size ** 2) / np.maximum(total(mask, np.ones_like(size)), 1)) * 1.3
        crisp = np.where(count >= 4 * width, total(rim, step) / np.maximum(count, 1) / np.maximum(tall, 1e-3), 0)
        keep_spot = np.clip((crisp - OUTLINE) / 0.15 + 0.5, 0, 1)
        # a flat shape shut in by lines shows no outline of its own; if it is wide, it is a drawn area, not a smudge
        deep = np.zeros(n)
        np.maximum.at(deep, spot[mask], cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)[mask])
        level = total(mask, slope) / np.maximum(total(mask, np.ones_like(size)), 1) / np.maximum(tall, 1e-3)
        roomy = np.clip((deep / width - ROOMY) / 3 + 0.5, 0, 1) * np.clip((LEVEL - level) / 0.03 + 0.5, 0, 1)
        keep_spot = np.maximum(keep_spot, np.where(tall > 3, roomy, 0))
        keep[mask] = keep_spot[spot[mask]]
    keep = blur(cv2.dilate(keep.astype(np.float32), one), 0.5 * width)
    # beside a strong edge a faint tint is a smudge; beside a faint line it may be the soft rim of the line itself
    beside = (cv2.dilate(a, two) - cv2.erode(a, two)).max(2)
    limit = np.where(line, np.clip(beside * RIM, 0.5, most), most)
    out = (1 - keep) * np.clip(2 - size / limit, 0, 1) * np.clip(trust / 0.02, 0, 1) * drawn
    return along(a - off * out[..., None], line & (drawn > 0.5), width).astype(np.float32)


def along(a, where, width=1.0):
    """Even out colour along lines, thin ones too. The rim of a line looks the same all along it; a smudge on it
    comes and goes. Only small differences are averaged, so ends, crossings and drawn shading stay."""
    a = a.astype(np.float32)
    T, sure, _ = direction(luma(a), FINE * width, 2 * width)
    ys, xs = np.nonzero(where & (sure > 0.6))
    if FOLLOW <= 0 or not len(xs):
        return a
    here, step = a[ys, xs], 2.0 * width
    tot, wt = here.copy(), np.ones((len(xs), 1), np.float32)
    for side in (-1, 1):
        d = T[ys, xs] * side
        x, y = xs.astype(np.float32), ys.astype(np.float32)
        open_ = np.ones((len(xs), 1), np.float32)
        for i in range(1, int(FOLLOW / 2.0) + 1):
            mid = sample(T, x + d[:, 0] * step / 2, y + d[:, 1] * step / 2)
            mid *= np.where((mid * d).sum(1) < 0, -1, 1)[:, None]
            d = (mid / (np.sqrt((mid ** 2).sum(1))[:, None] + 1e-6)).astype(np.float32)
            x, y = x + d[:, 0] * step, y + d[:, 1] * step
            now = sample(a, x, y, cv2.INTER_CUBIC)
            like = np.maximum(1 - (np.abs(now - here).max(1, keepdims=True) / STRAY) ** 2, 0) ** 2
            open_ = open_ * np.minimum(0.5 + like, 1)      # once the path has left the line it doesn't count
            k = like * open_ * float(np.exp(-0.5 * (i * 4.0 / FOLLOW) ** 2))
            tot += now * k; wt += k
    out = a.copy()
    out[ys, xs] = here + (tot / wt - here) * np.clip((sure[ys, xs] - 0.6) / 0.2, 0, 1)[:, None]
    return out


def sample(im, x, y, how=cv2.INTER_LINEAR):
    """Read the picture at a list of points."""
    n = len(x); c = 1024; r = -(-n // c)
    X = np.zeros(r * c, np.float32); Y = X.copy(); X[:n] = x; Y[:n] = y
    if r < 30000:
        out = cv2.remap(im, X.reshape(r, c), Y.reshape(r, c), how, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(r * c, -1)[:n]


def direction(g, fine, wide):
    q = blur(g, fine)
    gx, gy = cv2.Sobel(q, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(q, cv2.CV_32F, 0, 1) / 8
    a, b, c = blur(gx * gx, wide), blur(gx * gy, wide), blur(gy * gy, wide)
    root = np.sqrt((a - c) ** 2 + 4 * b * b)
    ang = 0.5 * np.arctan2(2 * b, a - c) + np.pi / 2
    return np.dstack([np.cos(ang), np.sin(ang)]).astype(np.float32), root / (a + c + 0.05), np.sqrt(gx * gx + gy * gy)


