"""Used only by the web page: makes the tool fit for a browser, where Python has no threads.

The two slowest steps are cut into bands of rows. Each helper (a copy of this program in a worker of its own) does one
band, and gets as many rows above and below it as the step looks at, so the result is the same as in one piece.
"""
import sys
import cv2
import numpy as np
import picture_core as core
import along
import denoise

core.in_order = lambda job, items, n=4: map(job, items)
core.transform = core.transform_small
average, home_colour = along.average, core.home_colour
helpers = None       # set by worker.js: how many are ready, and how to send them work


def band(name, arrays, top, rows, options):
    """What a helper does: run one step on its rows, and return those without the extra ones around them."""
    if name == "average":
        out = (average(arrays[0], arrays[1], need=arrays[2] > 0, **options),)
    else:
        out = home_colour(arrays[0], **options)
    return [np.ascontiguousarray(v[top:top + rows]) for v in out]


def in_bands(name, arrays, reach, options):
    from pyodide.ffi import run_sync, to_js
    h = len(arrays[0])
    edges = np.linspace(0, h, helpers.count() + 2).astype(int)
    jobs = []
    for y0, y1 in zip(edges, edges[1:]):
        m0, m1 = max(0, y0 - reach), min(h, y1 + reach)
        parts = [v[m0:m1] for v in arrays]
        if name == "average":                # the extra rows are only looked at
            parts[2] = parts[2].copy(); parts[2][:y0 - m0] = 0; parts[2][y1 - m0:] = 0
        jobs.append((parts, int(y0 - m0), int(y1 - y0)))
    sent = [helpers.send(i, to_js([name, [pack(v) for v in parts], top, rows, list(options.items())]))
            for i, (parts, top, rows) in enumerate(jobs[1:])]
    done = [band(name, *jobs[0], options)] + [[unpack(v) for v in run_sync(p)] for p in sent]
    return [np.concatenate(v) for v in zip(*done)]


def pack(v):
    from pyodide.ffi import to_js
    v = np.ascontiguousarray(v)
    return to_js([to_js(v.reshape(-1).view(np.uint8)), v.dtype.str, list(v.shape)])


def unpack(v):
    data, kind, shape = v
    return np.frombuffer(data.to_py(), kind).reshape(list(shape))


def serve(message):
    name, arrays, top, rows, options = message
    from pyodide.ffi import to_js
    return to_js([pack(v) for v in band(name, [unpack(v) for v in arrays], top, rows, {k: v for k, v in options})])


def ready():
    from pyodide.ffi import can_run_sync, run_sync
    if helpers is None or not can_run_sync():
        return False
    run_sync(helpers.pause())                # lets in the messages of helpers that have just finished loading
    return helpers.count() > 0


def average_here(a, T, size, stop=None, step=1.5, need=None):
    options = dict(size=size, stop=stop, step=step)
    steps = int(2.2 * size / step)
    if steps < 8 or not ready():             # short walks are quicker done than sent
        return average(a, T, need=need, **options)
    need = np.ones(a.shape[:2], np.uint8) if need is None else need.astype(np.uint8)
    return in_bands("average", [a, T, need], int(steps * step) + 3, options)[0]


def home_colour_here(a, width=1.0):
    if not ready():
        return home_colour(a, width)
    return tuple(in_bands("home_colour", [a], int(core.AROUND * width) + 4, dict(width=width)))


along.average, core.home_colour = average_here, home_colour_here


def run(options):
    sys.argv = ["denoise.py", "/tmp/in", "-o", "/tmp/out.png", "--overwrite", *options]
    try:
        denoise.main()
    except SystemExit as stop:
        return str(stop.code)
    return ""
