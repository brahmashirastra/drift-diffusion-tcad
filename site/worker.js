// Runs the package with Pyodide off the main thread, so the sliders stay smooth.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
importScripts(PYODIDE + "pyodide.js");

let py = null;
let render = null;

const GLUE = `
import importlib, io, json, warnings
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt

_mod = importlib.import_module(MODULE)
_pkg = MODULE.split(".")[0]

def render(fn, kwargs_json, dpi):
    kwargs = json.loads(kwargs_json)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig = getattr(_mod, fn)(**kwargs)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close("all")
    notes = []
    for w in caught:
        text = str(w.message)
        if _pkg in str(w.filename) and text not in notes:
            notes.append(text)
    return buf.getvalue(), json.dumps(notes)
`;

async function init({ wheel, packages, module }) {
  const say = (pct, text) => postMessage({ type: "progress", pct, text });
  say(8, "Starting Python in your browser…");
  py = await loadPyodide({ indexURL: PYODIDE });
  say(25, "Loading numpy, scipy and matplotlib (about 30 MB the first time, cached after)…");
  await py.loadPackage(["micropip", ...packages]);
  say(85, "Installing the package…");
  const micropip = py.pyimport("micropip");
  await micropip.install(new URL(wheel, self.location.href).href, { deps: false });
  py.globals.set("MODULE", module);
  await py.runPythonAsync(GLUE);
  render = py.globals.get("render");
  say(100, "Ready");
  postMessage({ type: "ready" });
}

function draw({ id, fn, kwargs, dpi }) {
  try {
    const out = render(fn, JSON.stringify(kwargs), dpi);
    const png = out.get(0).toJs();
    const notes = JSON.parse(out.get(1));
    out.destroy();
    postMessage({ type: "figure", id, png, notes }, [png.buffer]);
  } catch (err) {
    const msg = String(err && err.message ? err.message : err);
    const last = msg.trim().split("\n").filter(Boolean).pop() || msg;
    postMessage({ type: "error", id, message: last });
  }
}

onmessage = async (e) => {
  const m = e.data;
  if (m.type === "init") {
    try { await init(m); } catch (err) { postMessage({ type: "failed", message: String(err) }); }
  } else if (m.type === "draw") {
    draw(m);
  }
};
