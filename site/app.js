// Builds the page from panels.json and asks the worker to redraw a figure when a control changes.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const DPI = 200;
  const panels = new Map();   // id -> {spec, state, el, seen}
  let worker = null;
  let ready = false;
  let busy = false;
  const queue = [];           // panel ids waiting to be drawn, newest request wins

  const SUP = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  function sci(x) {
    if (x === 0) return "0";
    const e = Math.floor(Math.log10(Math.abs(x)) + 1e-9);
    const m = x / Math.pow(10, e);
    const ms = Math.abs(m - 1) < 0.005 ? "" : m.toFixed(m < 9.95 ? 1 : 0).replace(/\.0$/, "") + " × ";
    return ms + "10" + String(e).split("").map((c) => SUP[c] || c).join("");
  }
  function fmt(c, v) {
    if (c.kind === "select") return String(v);
    if (c.kind === "log") return sci(v) + (c.unit ? " " + c.unit : "");
    const d = c.digits != null ? c.digits : (String(c.step).split(".")[1] || "").length;
    return Number(v).toFixed(d) + (c.unit ? " " + c.unit : "");
  }
  function el(tag, attrs, kids) {
    const n = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === "text") n.textContent = attrs[k];
      else n.setAttribute(k, attrs[k]);
    }
    for (const k of kids || []) if (k) n.appendChild(k);
    return n;
  }

  function control(p, c) {
    const out = el("output", { text: fmt(c, c.value) });
    const lab = el("label", { for: p.id + "-" + c.name }, [el("span", { text: c.label }), c.kind === "select" ? null : out]);
    let input;
    if (c.kind === "select") {
      input = el("select", { id: p.id + "-" + c.name });
      for (const o of c.options) {
        const opt = el("option", { value: o, text: o });
        if (o === c.value) opt.selected = true;
        input.appendChild(opt);
      }
      input.addEventListener("change", () => { p.state[c.name] = input.value; request(p.id); });
    } else {
      const log = c.kind === "log";
      const toPos = (v) => (log ? Math.log10(v) : v);
      const fromPos = (s) => {
        const v = log ? Math.pow(10, Number(s)) : Number(s);
        return c.kind === "int" ? Math.round(v) : Number(v.toPrecision(6));
      };
      input = el("input", {
        id: p.id + "-" + c.name, type: "range",
        min: toPos(c.min), max: toPos(c.max), step: c.step, value: toPos(c.value),
      });
      input.addEventListener("input", () => { out.textContent = fmt(c, fromPos(input.value)); });
      input.addEventListener("change", () => { p.state[c.name] = fromPos(input.value); request(p.id); });
    }
    return el("div", { class: "ctl" }, [lab, input]);
  }

  function build(cfg) {
    document.title = cfg.title;
    $("kicker").textContent = cfg.kicker;
    $("title").textContent = cfg.title;
    $("lede").textContent = cfg.lede;
    const links = $("links");
    for (const l of cfg.links) links.appendChild(el("a", { href: l.href, text: l.label }));
    let n = 0;
    for (const g of cfg.groups) {
      const sec = el("section", { class: "group" }, [el("h2", { text: g.title }), g.text ? el("p", { text: g.text }) : null]);
      for (const spec of g.panels) {
        n += 1;
        const p = { spec, id: spec.id, state: {}, seen: false };
        const h = el("h3", {}, [el("span", { class: "num", text: n + "." }), document.createTextNode(spec.title)]);
        const ctls = el("div", { class: "controls" });
        for (const c of spec.controls) { p.state[c.name] = c.value; ctls.appendChild(control(p, c)); }
        p.img = el("img", { alt: spec.title });
        p.wait = el("div", { class: "wait", text: "Waiting for Python…" });
        p.fig = el("figure", { class: "fig" }, [p.img, p.wait]);
        p.notes = el("ul", { class: "notes" });
        p.err = el("p", { class: "err" });
        const right = el("div", {}, [p.fig, p.notes, p.err]);
        p.node = el("article", { class: "panel", id: spec.id }, [h, el("p", { class: "cap", text: spec.caption }), ctls, right]);
        sec.appendChild(p.node);
        panels.set(p.id, p);
      }
      $("main").appendChild(sec);
    }
    const foot = $("foot");
    for (const t of cfg.footer) foot.appendChild(el("p", { text: t }));
  }

  function request(id) {
    const p = panels.get(id);
    if (!p.seen || !ready) return;
    p.fig.classList.add("busy");
    const i = queue.indexOf(id);
    if (i >= 0) queue.splice(i, 1);
    queue.push(id);
    pump();
  }
  function pump() {
    if (busy || !queue.length) return;
    busy = true;
    const p = panels.get(queue.shift());
    p.wait.textContent = "Drawing…";
    worker.postMessage({ type: "draw", id: p.id, fn: p.spec.fn, kwargs: p.state, dpi: DPI });
  }
  function onWorker(e) {
    const m = e.data;
    if (m.type === "progress") {
      $("bar").style.width = m.pct + "%";
      $("loader-text").textContent = m.text;
    } else if (m.type === "ready") {
      ready = true;
      $("loader").classList.add("done");
      for (const p of panels.values()) if (p.seen) request(p.id);
    } else if (m.type === "failed") {
      $("loader").classList.add("failed");
      $("loader-text").textContent = "Python could not start in this browser: " + m.message;
    } else if (m.type === "figure" || m.type === "error") {
      busy = false;
      const p = panels.get(m.id);
      if (m.type === "figure") {
        const url = URL.createObjectURL(new Blob([m.png], { type: "image/png" }));
        if (p.url) URL.revokeObjectURL(p.url);
        p.url = url;
        p.img.src = url;
        p.err.textContent = "";
        p.notes.replaceChildren(...m.notes.map((t) => el("li", { text: t })));
      } else {
        p.err.textContent = m.message;
      }
      if (!queue.includes(p.id)) p.fig.classList.remove("busy");
      pump();
    }
  }

  fetch("panels.json")
    .then((r) => r.json())
    .then((cfg) => {
      build(cfg);
      const io = new IntersectionObserver((entries) => {
        for (const en of entries) {
          if (!en.isIntersecting) continue;
          const p = panels.get(en.target.id);
          if (!p.seen) { p.seen = true; request(p.id); }
          io.unobserve(en.target);
        }
      }, { rootMargin: "300px 0px" });
      for (const p of panels.values()) io.observe(p.node);
      worker = new Worker("worker.js");
      worker.onmessage = onWorker;
      worker.postMessage({ type: "init", wheel: cfg.wheel, packages: cfg.packages, module: cfg.module });
    })
    .catch((err) => { $("loader-text").textContent = "Could not load the page settings: " + err; });
})();
