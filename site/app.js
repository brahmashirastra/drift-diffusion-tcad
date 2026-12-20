// Builds the page from panels.json. Each panel calls one public plot function of the package through worker.js.
// Controls: slider plus typed number (synced both ways, clamped), throttled redraw while dragging, per-panel reset,
// link (state in the URL hash, e.g. #growth&temp_c=950&ambient=wet) and PNG download, key numbers as readout chips.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const DPI_FULL = 200;       // after a change is committed (release, typed value, select)
  const DPI_PREVIEW = 110;    // while a slider is dragged
  const IDLE_MS = 150;        // at most one preview request per interval
  const panels = new Map();   // id -> panel record
  let worker = null;
  let ready = false;
  let busy = false;           // one request in flight
  const queue = [];           // panel ids waiting to be drawn; one entry per panel, newest state wins

  // ---------------------------------------------------------------- small helpers
  function el(tag, attrs, kids) {
    const n = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === "text") n.textContent = attrs[k];
      else n.setAttribute(k, attrs[k]);
    }
    for (const k of kids || []) if (k) n.appendChild(k);
    return n;
  }
  const decimals = (step) => (String(step).split(".")[1] || "").length;
  function expText(v) {                       // 1e15, 3.7e-9
    const [m, e] = Number(v).toExponential(2).split("e");
    return m.replace(/\.?0+$/, "") + "e" + Number(e);
  }
  function fmt(c, v) {
    if (c.kind === "log") return expText(v);
    if (c.kind === "int") return String(Math.round(v));
    const d = c.digits != null ? c.digits : decimals(c.step);
    return Number(v).toFixed(d);
  }
  function parseNum(text) {
    const t = String(text).trim().replace(",", ".").replace(/\s+/g, "");
    const pow = /^10\^(-?\d+(\.\d+)?)$/.exec(t);
    return pow ? Math.pow(10, Number(pow[1])) : (t === "" ? NaN : Number(t));
  }
  const clamp = (c, v) => Math.min(c.max, Math.max(c.min, v));
  const same = (a, b) => String(a) === String(b);

  // ---------------------------------------------------------------- controls
  function makeControl(p, c) {
    const id = p.id + "-" + c.name;
    const ctl = { c, options: c.options || null };
    const topRow = el("div", { class: "top-row" });
    ctl.node = el("div", { class: "ctl" }, [topRow]);
    topRow.appendChild(el("label", { for: id, text: c.label }));

    if (c.kind === "select") {
      const sel = el("select", { id });
      ctl.fill = (opts, current) => {
        ctl.options = opts;
        sel.replaceChildren(...opts.map((o, i) => el("option", { value: String(i), text: c.unit ? o + " " + c.unit : String(o) })));
        const i = opts.findIndex((o) => same(o, current));
        sel.value = String(i >= 0 ? i : 0);
        return opts[i >= 0 ? i : 0];
      };
      ctl.fill(ctl.options, c.value);
      ctl.coerce = (raw) => ctl.options.find((o) => same(o, raw));
      ctl.show = (v) => { const i = ctl.options.findIndex((o) => same(o, v)); if (i >= 0) sel.value = String(i); };
      sel.addEventListener("change", () => {
        p.state[c.name] = ctl.options[Number(sel.value)];
        applyDeps(p);
        touch(p, true);
      });
      ctl.node.appendChild(sel);
      return ctl;
    }

    const log = c.kind === "log";
    const toPos = (v) => (log ? Math.log10(v) : v);
    const fromPos = (s) => {
      const v = log ? Math.pow(10, Number(s)) : Number(s);
      return c.kind === "int" ? Math.round(v) : Number(v.toPrecision(6));
    };
    const slider = el("input", { id, type: "range", min: toPos(c.min), max: toPos(c.max), step: c.step, value: toPos(c.value) });
    const num = el("input", { id: id + "-num", type: "text", inputmode: "decimal", autocomplete: "off", spellcheck: "false", "aria-label": c.label + " value" });
    num.value = fmt(c, c.value);
    topRow.appendChild(el("span", { class: "val" }, [num, c.unit ? el("span", { class: "unit", text: c.unit }) : null]));
    ctl.coerce = (raw) => {
      const v = typeof raw === "number" ? raw : parseNum(raw);
      if (!Number.isFinite(v)) return undefined;
      const k = clamp(c, v);
      return c.kind === "int" ? Math.round(k) : k;
    };
    ctl.show = (v) => { slider.value = toPos(v); num.value = fmt(c, v); num.classList.remove("clamped"); };
    slider.addEventListener("input", () => {
      const v = fromPos(slider.value);
      p.state[c.name] = v;
      num.value = fmt(c, v);
      num.classList.remove("clamped");
      touch(p, false);
    });
    slider.addEventListener("change", () => touch(p, true));
    const commit = (v) => {
      const k = ctl.coerce(v);
      if (k === undefined) { ctl.show(p.state[c.name]); return; }
      const out = typeof v === "number" ? v : parseNum(v);
      p.state[c.name] = k;
      ctl.show(k);
      if (k !== out) num.classList.add("clamped");
      touch(p, true);
    };
    num.addEventListener("change", () => commit(num.value));
    num.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
      e.preventDefault();
      const dir = e.key === "ArrowUp" ? 1 : -1;
      const cur = p.state[c.name];
      commit(log ? cur * Math.pow(10, dir * c.step) : cur + dir * c.step);
    });
    ctl.node.appendChild(slider);
    return ctl;
  }

  // A control may list its options by the value of another control (options_by) or show only for some values of
  // another control (show_when); both are evaluated here, on the page, from panels.json.
  function applyDeps(p) {
    for (const c of p.spec.controls) {
      const ctl = p.ctl[c.name];
      if (c.options_by) {
        const opts = c.options_by.map[String(p.state[c.options_by.control])];
        if (opts && JSON.stringify(opts) !== JSON.stringify(ctl.options)) {
          const cur = p.state[c.name];
          const near = typeof opts[0] === "number" && typeof cur === "number"
            ? opts.reduce((a, b) => (Math.abs(b - cur) < Math.abs(a - cur) ? b : a)) : opts[0];
          p.state[c.name] = ctl.fill(opts, opts.some((o) => same(o, cur)) ? cur : near);
        }
      }
      if (c.show_when) ctl.node.hidden = !c.show_when.in.some((o) => same(o, p.state[c.show_when.control]));
    }
  }

  // values: {control name: raw value}; controls others depend on are set first so their lists exist.
  function applyValues(p, values) {
    const masters = new Set();
    for (const c of p.spec.controls) {
      if (c.options_by) masters.add(c.options_by.control);
      if (c.show_when) masters.add(c.show_when.control);
    }
    const pass = (wantMaster) => {
      for (const c of p.spec.controls) {
        if (!(c.name in values) || masters.has(c.name) !== wantMaster) continue;
        const ctl = p.ctl[c.name];
        const v = ctl.coerce(values[c.name]);
        if (v === undefined) continue;
        p.state[c.name] = v;
        ctl.show(v);
      }
    };
    pass(true);
    applyDeps(p);
    pass(false);
    applyDeps(p);
  }

  // ---------------------------------------------------------------- build
  function build(cfg) {
    document.title = cfg.title;
    const meta = document.querySelector("meta[name=description]");
    if (meta) meta.setAttribute("content", cfg.lede);
    $("kicker").textContent = cfg.kicker;
    $("title").textContent = cfg.title;
    $("lede").textContent = cfg.lede;
    for (const l of cfg.links) $("links").appendChild(el("a", { href: l.href, text: l.label }));
    const toc = $("toc");
    let n = 0;
    for (const g of cfg.groups) {
      const sec = el("section", { class: "group" }, [el("h2", { text: g.title }), g.text ? el("p", { text: g.text }) : null]);
      const links = el("span", { class: "toc-links" });
      const row = el("div", { class: "row" }, [el("span", { class: "grp", text: g.title }), links]);
      for (const spec of g.panels) {
        n += 1;
        const p = { spec, id: spec.id, state: {}, defaults: {}, ctl: {}, seen: false, want: DPI_FULL, timer: null, last: 0, drawnKey: null, url: null };
        links.appendChild(el("a", { href: "#" + spec.id }, [el("span", { class: "n", text: n + "." }), document.createTextNode(spec.title)]));
        const ctls = el("div", { class: "controls" });
        for (const c of spec.controls) {
          p.state[c.name] = c.value;
          p.defaults[c.name] = c.value;
          p.ctl[c.name] = makeControl(p, c);
          ctls.appendChild(p.ctl[c.name].node);
        }
        applyDeps(p);
        p.img = el("img", { alt: spec.title });
        p.img.addEventListener("load", () => p.fig.classList.add("has-img"));
        p.wait = el("div", { class: "skeleton", text: "Waiting for Python…" });
        p.fig = el("figure", { class: "fig" }, [p.img, p.wait]);
        p.chips = el("ul", { class: "chips", "aria-label": "Key numbers" });
        p.notes = el("ul", { class: "notes" });
        p.refusal = el("p", { class: "refusal", role: "status" });
        p.err = el("p", { class: "err" });
        p.status = el("span", { class: "status", role: "status" });
        p.btnPng = el("button", { class: "btn", type: "button", text: "PNG", title: "Download the current figure", disabled: "" });
        const btnReset = el("button", { class: "btn", type: "button", text: "Reset", title: "Back to the starting values" });
        const btnLink = el("button", { class: "btn", type: "button", text: "Copy link", title: "Copy a link that restores these values" });
        btnReset.addEventListener("click", () => { applyValues(p, p.defaults); touch(p, true); });
        btnLink.addEventListener("click", () => copyLink(p));
        p.btnPng.addEventListener("click", () => download(p));
        const head = el("div", { class: "head" }, [
          el("h3", {}, [el("span", { class: "num", text: n + "." }), document.createTextNode(spec.title)]),
          el("div", { class: "tools" }, [btnReset, btnLink, p.btnPng, p.status]),
        ]);
        p.node = el("article", { class: "panel", id: spec.id }, [
          head, el("p", { class: "cap", text: spec.caption }), ctls,
          el("div", { class: "out" }, [p.fig, p.chips, p.refusal, p.notes, p.err]),
        ]);
        sec.appendChild(p.node);
        panels.set(p.id, p);
      }
      toc.appendChild(row);
      $("main").appendChild(sec);
    }
    for (const item of cfg.footer) {
      const kids = [el("b", { text: item.label }), document.createTextNode(item.text)];
      (item.links || []).forEach((l, i) => {
        kids.push(document.createTextNode(i ? ", " : " "));
        kids.push(el("a", { href: l.href, text: l.label }));
      });
      $("foot").appendChild(el("p", {}, kids));
    }
  }

  // ---------------------------------------------------------------- requests: one in flight, newest state wins
  function touch(p, committed) {
    if (!p.seen) return;                      // drawn once the panel scrolls into view
    if (committed) {
      clearTimeout(p.timer);
      p.timer = null;
      enqueue(p, DPI_FULL);
    } else if (!p.timer) {
      const wait = Math.max(0, IDLE_MS - (performance.now() - p.last));
      p.timer = setTimeout(() => { p.timer = null; enqueue(p, DPI_PREVIEW); }, wait);
    }
  }
  function enqueue(p, dpi) {
    p.want = dpi;
    p.last = performance.now();
    if (!ready) return;                       // requested when Python is ready
    p.fig.classList.add("busy");
    if (!queue.includes(p.id)) queue.push(p.id);
    pump();
  }
  function pump() {
    if (busy || !ready) return;
    const id = queue.shift();
    if (id === undefined) return;
    const p = panels.get(id);
    const kwargs = Object.assign({}, p.state);
    const key = JSON.stringify([kwargs, p.want]);
    if (key === p.drawnKey) { p.fig.classList.remove("busy"); pump(); return; }
    busy = true;
    if (!p.img.getAttribute("src")) p.wait.textContent = "Drawing…";
    worker.postMessage({ type: "draw", id, fn: p.spec.fn, kwargs, dpi: p.want, key });
  }
  function onWorker(e) {
    const m = e.data;
    if (m.type === "progress") {
      $("bar").style.width = m.pct + "%";
      $("loader-text").textContent = m.text;
    } else if (m.type === "ready") {
      ready = true;
      $("loader").classList.add("done");
      for (const p of panels.values()) if (p.seen) enqueue(p, p.want);
    } else if (m.type === "failed") {
      $("loader").classList.add("failed");
      $("loader-text").textContent = "Pyodide could not start in this browser: " + m.message;
    } else if (m.type === "figure" || m.type === "error") {
      busy = false;
      const p = panels.get(m.id);
      if (m.type === "figure") show(p, m);
      else { p.err.textContent = "Python raised: " + m.message; p.status.textContent = ""; }
      if (!queue.includes(p.id)) p.fig.classList.remove("busy");
      pump();
    }
  }
  function show(p, m) {
    const url = URL.createObjectURL(new Blob([m.png], { type: "image/png" }));
    if (p.url) URL.revokeObjectURL(p.url);
    p.url = url;
    p.img.src = url;
    p.drawnKey = m.key;
    p.btnPng.disabled = false;
    p.err.textContent = "";
    p.status.textContent = (m.ms / 1000).toFixed(1) + " s";
    p.chips.replaceChildren(...m.readout.map(([k, v]) => el("li", {}, [el("span", { class: "k", text: k }), el("span", { class: "v", text: v })])));
    p.notes.replaceChildren(...m.notes.map((t) => el("li", { text: t })));
    p.refusal.replaceChildren(...(m.refusal ? [el("b", { text: "Refused by the package. " }), document.createTextNode(m.refusal)] : []));
  }

  // ---------------------------------------------------------------- per-panel tools
  // Numbers in a link: very large or small magnitudes as 1e14, others as typed.
  function linkValue(v) {
    if (typeof v !== "number" || !isFinite(v)) return String(v);
    const a = Math.abs(v);
    return (a !== 0 && (a >= 1e5 || a < 1e-3)) ? v.toExponential().replace("e+", "e") : String(v);
  }

  function stateHash(p) {
    const parts = [p.id];
    for (const c of p.spec.controls) {
      if (!same(p.state[c.name], p.defaults[c.name])) parts.push(encodeURIComponent(c.name) + "=" + encodeURIComponent(linkValue(p.state[c.name])));
    }
    return "#" + parts.join("&");
  }
  function flash(p, text) {
    p.status.textContent = text;
    clearTimeout(p.flashTimer);
    p.flashTimer = setTimeout(() => { p.status.textContent = ""; }, 1800);
  }
  function copyLink(p) {
    const hash = stateHash(p);
    history.replaceState(null, "", hash);
    const url = location.href.split("#")[0] + hash;
    const done = () => flash(p, "Copied");
    const fallback = () => {
      const t = el("textarea", { "aria-hidden": "true" });
      t.value = url;
      t.style.cssText = "position:fixed;opacity:0;top:0;left:0";
      document.body.appendChild(t);
      t.select();
      try { document.execCommand("copy"); done(); } catch (err) { flash(p, "Link in address bar"); }
      t.remove();
    };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(url).then(done, fallback);
    else fallback();
  }
  function download(p) {
    if (!p.url) return;
    const a = el("a", { href: p.url, download: p.id + ".png" });
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // ---------------------------------------------------------------- state from the URL hash
  function applyHash(initial) {
    const parts = location.hash.slice(1).split("&");
    const p = panels.get(decodeURIComponent(parts[0] || ""));
    if (!p) return;
    const values = {};
    for (const kv of parts.slice(1)) {
      const i = kv.indexOf("=");
      if (i > 0) values[decodeURIComponent(kv.slice(0, i))] = decodeURIComponent(kv.slice(i + 1));
    }
    const restore = Object.keys(values).length > 0;
    if (restore) applyValues(p, values);
    if (restore || initial) p.node.scrollIntoView({ block: "start" });
    p.seen = true;
    if (restore || !p.drawnKey) touch(p, true);
  }

  fetch("panels.json")
    .then((r) => r.json())
    .then((cfg) => {
      build(cfg);
      const io = new IntersectionObserver((entries) => {
        for (const en of entries) {
          if (!en.isIntersecting) continue;
          const p = panels.get(en.target.id);
          if (!p.seen) { p.seen = true; touch(p, true); }
          io.unobserve(en.target);
        }
      }, { rootMargin: "300px 0px" });
      for (const p of panels.values()) io.observe(p.node);
      applyHash(true);
      window.addEventListener("hashchange", () => applyHash(false));
      $("loader-text").textContent = "Starting Pyodide…";
      worker = new Worker("worker.js");
      worker.onmessage = onWorker;
      worker.postMessage({ type: "init", wheel: cfg.wheel, packages: cfg.packages, module: cfg.module, size: cfg.download });
    })
    .catch((err) => { $("loader-text").textContent = "Could not read the page settings: " + err; });
})();
