"""Keep printed dot patterns (halftone, screentone) that grain cleaning takes for grain where they are faint.

    dots_back(original, cleaned, hair)

Such a pattern repeats evenly in two directions at right angles. Grain doesn't repeat; lines, knitting and hair hardly
ever do so in both directions at one spot. Image generators leave a faint even grid of their own, but cleaning removes
that, so only a pattern still clear in parts of the cleaned picture counts. Pictures without one come back unchanged.
"""
import numpy as np

LUM = np.float32([.299, .587, .114])
N, HOP = 32, 8              # size of the squares looked at, and how far apart they are
CLEAR, SHARE = 3.0, 0.2     # a dot pattern is at least this strong (0-255) and holds this share of a square's fine detail
COMMON = 0.01               # share of the squares that must show the pattern: other pictures reach 0.003, the ink drawing 0.044
STAND = 5.0                 # where it is put back, how many times stronger than the grain around it
w = np.hanning(N + 1)[:N]
WINDOW = np.sqrt(np.outer(w, w)).astype(np.float32)
FY, FX = np.abs(np.fft.fftfreq(N))[:, None], np.fft.rfftfreq(N)[None]
FINE = np.hypot(FY, FX) > 0.2
DOTS = (np.hypot(FY, FX) > 0.2) & (FY < 0.47) & (FX < 0.47)     # coarser dots are too big to be taken for grain


def around(p, op):
    """`op` (add, maximum) over each frequency and its eight neighbours."""
    q = op(op(np.roll(p, 1, -2), np.roll(p, -1, -2)), p)
    z = np.zeros_like(q[..., :1])
    return op(op(np.concatenate([z, q[..., :-1]], -1), np.concatenate([q[..., 1:], z], -1)), q)


def spectrum(squares):
    return np.fft.rfft2((squares - squares.mean((-2, -1), keepdims=True)) * WINDOW).astype(np.complex64)


def squares(a, hop):
    return np.lib.stride_tricks.sliding_window_view(a, (N, N))[::hop, ::hop]


def find_dots(g):
    """The frequencies of the picture's dot pattern, or None."""
    seen, count = np.zeros(FINE.shape), 0
    y, x = np.indices(FINE.shape)
    y = (y + N // 2) % N - N // 2
    turned = np.where(y > 0, -x, x) % N, np.abs(y)      # each frequency turned by a right angle
    for row in squares(g, 2 * HOP):
        e = np.abs(spectrum(row)) ** 2
        clear = DOTS & (e > (CLEAR * WINDOW.sum() / 2) ** 2) & (e >= around(e, np.maximum))
        clear &= around(e, np.add) > SHARE * (e * FINE).sum((1, 2))[:, None, None]
        seen += (clear & around(clear, np.maximum)[:, turned[0], turned[1]]).sum(0)     # both directions in the same square
        count += len(row)
    both = around(seen, np.add) / max(count, 1)
    if both.max() < COMMON:
        return None
    return around(both > max(COMMON, both.max() / 4), np.maximum) & DOTS


def dots_back(original, cleaned, hair=None):
    """`cleaned` with the dots it lost, except in `hair` (0-1), whose strands were evened on purpose."""
    if min(cleaned.shape[:2]) < 2 * N:
        return cleaned
    where = find_dots(cleaned.astype(np.float32) @ LUM)
    if where is None:
        return cleaned
    h, w = cleaned.shape[:2]
    lost = np.pad((original.astype(np.float32) - cleaned) @ LUM, ((N, N + -h % HOP), (N, N + -w % HOP)), "reflect")
    back = np.zeros(lost.shape, np.float32)
    for i, row in enumerate(squares(lost, HOP)):
        f = spectrum(row); e = np.abs(f) ** 2
        grain = np.median(e[:, FINE], 1)[:, None, None] / np.log(2)
        f *= where & (around(e * where, np.maximum) > STAND * grain)
        for j, s in enumerate(np.fft.irfft2(f, s=(N, N)) * WINDOW):
            back[i * HOP:i * HOP + N, j * HOP:j * HOP + N] += s
    back = back[N:N + h, N:N + w] / (N / HOP / 2) ** 2
    if hair is not None:
        back *= 1 - np.minimum(hair, 1)
    return np.clip(cleaned + back[..., None], 0, 255).astype(np.float32)
