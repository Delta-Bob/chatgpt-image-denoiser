// Runs the same Python files as the command line tool, inside the browser. Pictures never leave the computer.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const FILES = ["picture_core", "along", "bumps", "freckles", "print_dots", "denoise"];

const ready = (async () => {
  const py = await loadPyodide();
  const [sources] = await Promise.all([
    Promise.all(FILES.map(async (name) => {
      const answer = await fetch(new URL(`${name}.py`, import.meta.url));
      if (!answer.ok) throw new Error(`could not load ${name}.py`);
      return answer.text();
    })),
    py.loadPackage(["numpy", "opencv-python", "pillow"]),
  ]);
  FILES.forEach((name, i) => py.FS.writeFile(`/home/pyodide/${name}.py`, sources[i]));
  py.runPython(`
import sys
sys.path.insert(0, "/home/pyodide")
import picture_core
# browsers give Python no threads, so the jobs run one after another
picture_core.in_order = lambda job, items, n=4: map(job, items)
import denoise

def run(options):
    sys.argv = ["denoise.py", "/tmp/in", "-o", "/tmp/out.png", "--overwrite", *options]
    try:
        denoise.main()
    except SystemExit as stop:
        return str(stop.code)
    return ""
`);
  return py;
})();
ready.then(() => postMessage({ type: "ready" }), (e) => postMessage({ type: "failed", message: String(e.message || e) }));

onmessage = async ({ data }) => {
  try {
    const py = await ready;
    py.FS.writeFile("/tmp/in", new Uint8Array(data.bytes));
    const run = py.globals.get("run"), options = py.toPy(data.options);
    const problem = run(options);
    run.destroy(); options.destroy();
    if (problem) return postMessage({ type: "error", message: problem });
    const out = py.FS.readFile("/tmp/out.png");
    py.FS.unlink("/tmp/out.png");
    postMessage({ type: "done", bytes: out.buffer }, [out.buffer]);
  } catch (e) {
    postMessage({ type: "error", message: /memory/i.test(e) ? "The browser ran out of memory. Try a smaller picture." : "This picture could not be cleaned.", detail: String(e) });
  }
};
