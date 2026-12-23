// Runs the package with Pyodide off the main thread, so the controls stay responsive.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
importScripts(PYODIDE + "pyodide.js");

let call = null;

// call(fn, kwargs) runs one function of the package's `views` module and returns its dictionary as JSON.
const GLUE = `
import importlib, json
_views = importlib.import_module(MODULE)

def call(fn, kwargs_json):
    if fn not in _views.VIEWS:
        raise ValueError("unknown view " + repr(fn))
    return json.dumps(getattr(_views, fn)(**json.loads(kwargs_json)), ensure_ascii=False, allow_nan=False)
`;

const lastLine = (err) => String(err && err.message ? err.message : err).trim().split("\n").filter(Boolean).pop();

async function init({ wheel, packages, module }) {
  const say = (text) => postMessage({ type: "progress", text });
  say("Starting Python");
  const py = await loadPyodide({ indexURL: PYODIDE });
  say("Loading " + packages.join(", "));
  await py.loadPackage(["micropip", ...packages]);
  say("Installing the package");
  const micropip = py.pyimport("micropip");
  await micropip.install.callKwargs(new URL(wheel, self.location.href).href, { deps: false });
  py.globals.set("MODULE", module);
  await py.runPythonAsync(GLUE);
  call = py.globals.get("call");
  postMessage({ type: "ready" });
}

onmessage = async (e) => {
  const m = e.data;
  if (m.type === "init") {
    try { await init(m); } catch (err) { postMessage({ type: "failed", message: lastLine(err) }); }
    return;
  }
  try {
    postMessage({ type: "view", key: m.key, json: call(m.fn, m.kwargs) });
  } catch (err) {
    postMessage({ type: "error", key: m.key, message: lastLine(err) });
  }
};
