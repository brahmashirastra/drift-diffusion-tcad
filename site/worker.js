// Runs the package with Pyodide off the main thread, so the controls stay responsive.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
importScripts(PYODIDE + "pyodide.js");

let py = null;
let render = null;

// render() calls one public plot function and returns the PNG plus a JSON record: the package warnings
// ("notes"), the key numbers the function attached as fig.readout, and the refusal text if it refused.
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
    for text in getattr(fig, "notes", []):
        if str(text) not in notes:
            notes.append(str(text))
    readout = [[str(a), str(b)] for a, b in getattr(fig, "readout", [])][:4]
    refusal = getattr(fig, "refusal", None)
    record = {"notes": notes, "readout": readout, "refusal": None if refusal is None else str(refusal)}
    return buf.getvalue(), json.dumps(record)
`;

async function init({ wheel, packages, module, size }) {
  const say = (pct, text) => postMessage({ type: "progress", pct, text });
  say(8, "Starting Pyodide…");
  py = await loadPyodide({ indexURL: PYODIDE });
  say(25, "Loading " + packages.join(", ") + " (" + size + " on the first visit, cached afterwards)…");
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

function draw({ id, fn, kwargs, dpi, key }) {
  const t0 = performance.now();
  try {
    const out = render(fn, JSON.stringify(kwargs), dpi);
    const png = out.get(0).toJs();
    const record = JSON.parse(out.get(1));
    out.destroy();
    postMessage({ type: "figure", id, key, png, ms: performance.now() - t0, ...record }, [png.buffer]);
  } catch (err) {
    const msg = String(err && err.message ? err.message : err);
    const last = msg.trim().split("\n").filter(Boolean).pop() || msg;
    postMessage({ type: "error", id, key, message: last });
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
