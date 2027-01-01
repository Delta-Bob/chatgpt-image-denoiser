// Runs the same Python files as the command line tool, inside the browser. Pictures never leave the computer.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const FILES = ["picture_core", "along", "bumps", "freckles", "print_dots", "denoise", "browser"];
const HELPER = self.name === "helper";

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
  return { py, tool: py.pyimport("browser") };
})();

// Helpers share the slowest steps. Python can only wait for them in browsers with "Suspending"; phones have too little memory.
const helpers = [];
function addHelpers() {
  const phone = /Mobi|Android|iPhone|iPad/.test(navigator.userAgent);
  const many = phone || !("Suspending" in WebAssembly) ? 0 : Math.min(3, navigator.hardwareConcurrency - 1);
  for (let i = 0; i < many; i++) {
    const worker = new Worker(import.meta.url, { type: "module", name: "helper" });
    worker.onmessage = ({ data }) => { if (data.type === "ready") helpers.push(worker); };
  }
}
const bytesIn = (arrays) => arrays.map(([bytes]) => bytes.buffer);
const team = {
  count: () => helpers.length,
  pause: () => new Promise((done) => setTimeout(done)),
  send: (i, job) => new Promise((done, failed) => {
    helpers[i].onmessage = ({ data }) => data.type === "done" ? done(data.result) : failed(new Error(data.message));
    helpers[i].onerror = () => failed(new Error("a helper stopped"));
    helpers[i].postMessage(job, bytesIn(job[1]));
  }),
};

ready.then(({ tool }) => {
  if (!HELPER) { tool.helpers = team; addHelpers(); }
  postMessage({ type: "ready" });
}, (e) => postMessage({ type: "failed", message: String(e.message || e) }));

async function help(job) {
  const { tool } = await ready;
  const result = tool.serve(job);
  postMessage({ type: "done", result }, bytesIn(result));
}

async function clean({ bytes, options }) {
  const { py, tool } = await ready;
  py.FS.writeFile("/tmp/in", new Uint8Array(bytes));
  const list = py.toPy(options);
  const problem = await ("Suspending" in WebAssembly ? tool.run.callPromising(list) : tool.run(list));
  list.destroy();
  if (problem) return postMessage({ type: "error", message: problem });
  const out = py.FS.readFile("/tmp/out.png");
  py.FS.unlink("/tmp/out.png");
  postMessage({ type: "done", bytes: out.buffer }, [out.buffer]);
}

onmessage = async ({ data }) => {
  try {
    await (HELPER ? help(data) : clean(data));
  } catch (e) {
    postMessage({ type: "error", message: /memory/i.test(e) ? "The browser ran out of memory. Try a smaller picture." : "This picture could not be cleaned.", detail: String(e) });
  }
};
