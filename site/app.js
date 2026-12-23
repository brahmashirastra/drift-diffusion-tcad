// Draws the views of one package. panels.json (written by scripts/make_site.py) lists the tabs and their controls;
// defaults.json holds every tab at its starting values, computed by the same Python when the site was built, so the
// page is complete before Pyodide has loaded. After that worker.js runs the package itself for every change.
// index.html, app.js, style.css and worker.js are byte-identical in the three repositories of the suite.
"use strict";

const $ = (id) => document.getElementById(id);
const main = $("main");
let config = null, tab = null, values = {}, shown = null, worker = null, ready = false, inflight = null, wanted = null;
const cache = new Map();

// ---------------------------------------------------------------------------------------------------------- text
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const rich = (s) => esc(s).replace(/\*([^*]+)\*/g, "<i>$1</i>").replace(/_\{([^}]+)\}/g, "<sub>$1</sub>");
const plain = (s) => String(s).replace(/\*([^*]+)\*/g, "$1").replace(/_\{([^}]+)\}/g, "$1");
const richSvg = (s) => esc(s).replace(/\*([^*]+)\*/g, '<tspan font-style="italic">$1</tspan>')
  .replace(/_\{([^}]+)\}([^<]?)/g, '<tspan dy="4" font-size="10">$1</tspan><tspan dy="-4">$2</tspan>');
const superscript = (n) => String(n).replace(/[-0-9]/g, (c) => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]);
const group = (v) => String(v).replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f");
function short(v) {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) {
    const [m, e] = v.toExponential(2).split("e");
    return m.replace("-", "−") + " × 10" + superscript(Number(e));
  }
  return String(Number(v.toPrecision(4))).replace("-", "−");
}

// --------------------------------------------------------------------------------------------------------- plots
// The palette, dash order and map of the README figures (paperstyle.py; tests/test_site.py compares the two).
const BLUE = "#0072b2", MAGENTA = "#d81b60", GREEN = "#009e73", VIOLET = "#785ef0", SKY = "#56b4e9", GREY = "#555555";
const RAMP = ["#f2f8fc", SKY, BLUE, VIOLET, MAGENTA];
const STYLE = {
  model: { c: BLUE, w: 2.4 }, suprem: { c: "#000000", w: 1.3, d: "6 3" }, faint: { c: "#b2b2b2", w: 1.4 },
  reference: { c: GREY, w: 1.4, d: "2 3" }, measured: { c: "#000000", w: 1.5 }, measured_other: { c: GREY, w: 1.1 },
  c1: { c: MAGENTA, w: 2, d: "8 3" }, c2: { c: GREEN, w: 2, d: "8 3 2 3" }, c3: { c: VIOLET, w: 2, d: "2 3" },
  c4: { c: SKY, w: 2, d: "10 2 2 2 2 2" }, c5: { c: GREY, w: 2, d: "2 2" },
};
const styleOf = (s) => s.color ? { ...STYLE[s.role], c: s.color } : STYLE[s.role];
const OPEN = { measured: 4.6, measured_other: 3.5 };
const f1 = (v) => v.toFixed(1);

function linearTicks(lo, hi, n) {
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => k >= raw * 0.999);
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) out.push(Number(v.toPrecision(10)));
  const top = Math.max(Math.abs(lo), Math.abs(hi)), e = Math.floor(Math.log10(top));
  const power = top >= 1e5 || top < 1e-2 ? e : 0;
  const digits = Math.max(0, -Math.floor(Math.log10(step / 10 ** power) + 1e-9) + (/^25/.test(String(Math.round(step / mag * 10))) ? 1 : 0));
  return { major: out.map((v) => ({ v, t: group((v / 10 ** power).toFixed(digits)).replace("-", "−").replace(/^−(0(\.0+)?)$/, "$1") })), minor: [], power };
}
function logTicks(lo, hi, room) {
  const a = Math.log10(lo), b = Math.log10(hi), major = [], minor = [], every = Math.max(1, Math.ceil((b - a) / room));
  const exp = hi >= 1e5 || lo < 1e-3, narrow = b - a < 1.6;
  for (let d = Math.floor(a); d <= Math.ceil(b); d++) {
    for (let m = 1; m < 10; m++) {
      const v = m * 10 ** d;
      if (v < lo * 0.9999 || v > hi * 1.0001) continue;
      const named = m === 1 ? (d - Math.ceil(a - 1e-9)) % every === 0 : narrow && (m === 2 || m === 5);
      if (named) major.push({ v, t: exp ? (m === 1 ? "" : m + " × ") + "10" + superscript(d) : group(Number(v.toPrecision(3))) });
      else if (every === 1 || m === 1) minor.push(v);
    }
  }
  return { major, minor, power: 0 };
}

// Left and right margins; stacked plots share the wider ones so that their x axes line up.
function margins(plot, width) {
  const h = heightOf(plot, width > 560), Y = plot.y;
  const yt = Y.scale === "log" ? logTicks(Y.min, Y.max, h / 42) : linearTicks(Y.min, Y.max, Math.max(3, Math.round(h / 60)));
  return [Math.max(50, Math.round(Math.max(...yt.major.map((k) => k.t.length)) * 7.6 + 34)), plot.series.some((s) => s.tag) ? 48 : 22];
}
const heightOf = (plot, big) => plot.size === "main" ? (big ? 440 : 330) : plot.size === "half" ? 300 : big ? 210 : 200;

function drawPlot(plot, index, width, [L, R]) {
  const big = width > 560, w = Math.max(280, Math.round(width));
  const h = heightOf(plot, big);
  const X = plot.x, Y = plot.y, T = 10, B = 46;
  const yt = Y.scale === "log" ? logTicks(Y.min, Y.max, h / 42) : linearTicks(Y.min, Y.max, Math.max(3, Math.round(h / 60)));
  const xt = X.scale === "log" ? logTicks(X.min, X.max, (w - L - R) / 48) : linearTicks(X.min, X.max, Math.max(3, Math.round((w - L - R) / 90)));
  const lx = X.scale === "log" ? Math.log10 : (v) => v, ly = Y.scale === "log" ? Math.log10 : (v) => v;
  const fx = (v) => L + (lx(v) - lx(X.min)) / (lx(X.max) - lx(X.min)) * (w - L - R);
  const up = (v) => (ly(v) - ly(Y.min)) / (ly(Y.max) - ly(Y.min));
  const fy = (v) => T + (Y.reverse ? up(v) : 1 - up(v)) * (h - T - B);
  const okX = (v) => v !== null && (X.scale !== "log" || v > 0), okY = (v) => v !== null && (Y.scale !== "log" || v > 0);
  const far = (v) => Math.max(-4000, Math.min(4000, v));          // SVG coordinates stay small when a value is far off
  const g = [], id = "clip" + index;
  for (const b of plot.bands) {
    const a = fx(b.from), z = fx(b.to), i = plot.bands.indexOf(b);
    if (z - a < 0.5) continue;
    g.push(`<rect x="${f1(a)}" y="${T}" width="${f1(z - a)}" height="${h - T - B}" fill="${i % 2 ? "#fff" : "#f2f2f2"}"/>`);
    if (b.label && z - a > plain(b.label).length * 7) g.push(`<text x="${f1((a + z) / 2)}" y="${T + 16}" text-anchor="middle" style="font-size:12px;fill:#555555">${richSvg(b.label)}</text>`);
  }
  let grid = "", minor = "";
  for (const k of xt.major) grid += `M${f1(fx(k.v))} ${T}V${h - B}`;
  for (const k of yt.major) grid += `M${L} ${f1(fy(k.v))}H${w - R}`;
  for (const v of xt.minor) minor += `M${f1(fx(v))} ${h - B}v-5M${f1(fx(v))} ${T}v5`;
  for (const v of yt.minor) minor += `M${L} ${f1(fy(v))}h5M${w - R} ${f1(fy(v))}h-5`;
  g.push(`<path d="${grid}" stroke="#e8e8e8" fill="none"/>`);
  const tags = [], hover = [], dots = [];
  g.push(`<g clip-path="url(#${id})">`);
  for (const l of plot.hlines) g.push(`<path d="M${L} ${f1(fy(l.at))}H${w - R}" stroke="#222222" stroke-width="1.2"${l.label ? ' stroke-dasharray="6 3"' : ""}/>`);
  for (const l of plot.vlines) g.push(`<path d="M${f1(fx(l.at))} ${T}V${h - B}" stroke="#222222" stroke-width="1.2" stroke-dasharray="6 3"/>`);
  for (const s of plot.series) {
    const st = styleOf(s);
    if (s.kind === "image") { g.push(picture(s, fx, fy)); continue; }
    if (s.kind === "bars") {
      s.y.forEach((v, i) => { if (v) g.push(`<rect x="${f1(fx(s.x[i]))}" y="${f1(fy(v))}" width="${f1(Math.max(0.5, fx(s.x[i + 1]) - fx(s.x[i]) - 1))}" height="${f1(fy(Y.min) - fy(v))}" fill="${st.c}"/>`); });
      continue;
    }
    if (s.kind === "line") {
      let d = "", pen = false, last = null;
      s.x.forEach((x, i) => {
        if (!okX(x) || s.y[i] === null) { pen = false; return; }
        const y = okY(s.y[i]) ? fy(s.y[i]) : h + 50;
        const px = fx(x);
        d += (pen ? "L" : "M") + f1(far(px)) + " " + f1(far(y));
        pen = true;
        if (px <= w - R + 0.5 && y >= T - 1 && y <= h - B + 1) { last = [px, y]; hover.push([px, y, x, s.y[i], s.label || s.tag]); }
      });
      g.push(`<path d="${d}" stroke="${st.c}" stroke-width="${st.w}"${st.d ? ` stroke-dasharray="${st.d}"` : ""} fill="none" stroke-linejoin="round"/>`);
      if (s.tag && last) tags.push({ y: last[1], t: s.tag, on: s.role === "model" });
      continue;
    }
    const r = OPEN[s.role] || 4.2;
    s.x.forEach((x, i) => {
      if (!okX(x) || !okY(s.y[i])) return;
      const px = fx(x), py = fy(s.y[i]);
      if (px < L - 6 || px > w - R + 6 || py < T - 6 || py > h - B + 6) return;
      dots.push(`<circle cx="${f1(px)}" cy="${f1(py)}" r="${r}" ${OPEN[s.role] ? `fill="#fff" stroke="${st.c}" stroke-width="${st.w}"` : `fill="${st.c}"`}/>`);
      hover.push([px, py, x, s.y[i], s.label || (s.role.startsWith("measured") ? "Measured" : "")]);
    });
  }
  const marker = [], lead = styleOf(plot.series.find((s) => s.role === "model" && s.kind === "line") || { role: "model" }).c;
  if (plot.mark) {
    const mx = fx(plot.mark.x), my = fy(plot.mark.y), right = mx > w - R - 150;
    if (isFinite(mx) && isFinite(my)) {
      marker.push(`<path d="M${f1(mx)} ${h - B}V${f1(my)}H${L}" stroke="${lead}" fill="none"/><circle cx="${f1(mx)}" cy="${f1(my)}" r="4.6" fill="${lead}"/>`);
      if (plot.mark.text) marker.push(`<text x="${f1(mx + (right ? -9 : 9))}" y="${f1(my - 10)}" text-anchor="${right ? "end" : "start"}" style="fill:${lead};font-weight:600">${richSvg(plot.mark.text)}</text>`);
    }
  }
  g.push("</g>");
  for (const l of [...plot.vlines.map((v) => ({ ...v, v: 1 })), ...plot.hlines]) {
    if (!l.label) continue;
    g.push(l.v ? `<text x="${f1(fx(l.at) + 5)}" y="${T + 16}" class="in">${richSvg(l.label)}</text>`
      : `<text x="${w - R - 6}" y="${f1(fy(l.at) + (plot.mark && fy(l.at) + 18 < h - B ? 15 : -6))}" text-anchor="end" class="in">${richSvg(l.label)}</text>`);
  }
  g.push(`<path d="${minor}" stroke="#222222" stroke-width=".8" fill="none"/>${dots.join("")}${marker.join("")}<rect x="${L}" y="${T}" width="${w - L - R}" height="${h - T - B}" fill="none" stroke="#222222"/>`);
  for (const k of xt.major) g.push(`<text x="${f1(fx(k.v))}" y="${h - B + 19}" text-anchor="middle">${k.t}</text>`);
  for (const k of yt.major) g.push(`<text x="${L - 8}" y="${f1(fy(k.v) + 4.5)}" text-anchor="end">${k.t}</text>`);
  tags.sort((a, b) => a.y - b.y);
  for (let i = 1; i < tags.length; i++) tags[i].y = Math.max(tags[i].y, tags[i - 1].y + 13);
  const over = tags.length ? tags[tags.length - 1].y - (h - B) : 0;
  for (const k of tags) g.push(`<text x="${w - R + 6}" y="${f1(k.y + 4.5 - Math.max(0, over))}" style="${k.on ? "fill:#222222;font-weight:600" : "fill:#555555"}">${richSvg(k.t)}</text>`);
  const label = (a, t) => richSvg(a.label) + (t.power ? ` <tspan>(× 10${superscript(t.power)})</tspan>` : "");
  g.push(`<text x="${f1(L + (w - L - R) / 2)}" y="${h - 6}" text-anchor="middle" style="font-size:14px">${label(X, xt)}</text>`);
  g.push(`<text transform="translate(14 ${f1(T + (h - T - B) / 2)}) rotate(-90)" text-anchor="middle" style="font-size:14px">${label(Y, yt)}</text>`);
  const svg = `<svg class="axes" role="img" aria-label="${esc(plain(plot.title))}" viewBox="0 0 ${w} ${h}"><defs><clipPath id="${id}"><rect x="${L}" y="${T}" width="${w - L - R}" height="${h - T - B}"/></clipPath></defs>${g.join("")}<g class="probe"></g></svg>`;
  return { svg, hover, w, h };
}

function picture(s, fx, fy) {                                     // values 0 to 1 along RAMP, a third of full strength, white at 0
  const c = document.createElement("canvas"), rows = s.z.length, cols = s.z[0].length;
  c.width = cols; c.height = rows;
  const ctx = c.getContext("2d"), px = ctx.createImageData(cols, rows);
  s.z.forEach((row, j) => row.forEach((v, i) => {
    const k = 4 * (j * cols + i);
    const at = v * (RAMP.length - 1), n = Math.min(Math.floor(at), RAMP.length - 2), part = (c, m) => parseInt(c.slice(1 + 2 * m, 3 + 2 * m), 16);
    for (let m = 0; m < 3; m++) px.data[k + m] = 255 - 0.35 * (255 - part(RAMP[n], m) - (at - n) * (part(RAMP[n + 1], m) - part(RAMP[n], m)));
    px.data[k + 3] = 255;
  }));
  ctx.putImageData(px, 0, 0);
  const x = fx(s.x[0]), y = fy(s.y[0]);
  return `<image href="${c.toDataURL()}" x="${f1(x)}" y="${f1(y)}" width="${f1(fx(s.x[1]) - x)}" height="${f1(fy(s.y[1]) - y)}" preserveAspectRatio="none"/>`;
}

function legend(plot) {
  const items = plot.series.filter((s) => s.label && s.kind !== "image" && s.kind !== "bars").map((s) => {
    const st = styleOf(s);
    const sign = s.kind === "points"
      ? `<svg width="14" height="12" aria-hidden="true"><circle cx="7" cy="6" r="4.2" ${OPEN[s.role] ? `fill="#fff" stroke="${st.c}" stroke-width="1.5"` : `fill="${st.c}"`}/></svg>`
      : `<svg width="30" height="10" aria-hidden="true"><path d="M0 5H30" stroke="${st.c}" stroke-width="${st.w}"${st.d ? ` stroke-dasharray="${st.d}"` : ""}/></svg>`;
    return `<span>${sign}${rich(s.label)}</span>`;
  });
  return items.length ? `<div class="legend">${items.join("")}</div>` : '<div class="legend"></div>';
}

function paintPlots(view, holder) {
  const boxes = [...holder.querySelectorAll("[data-plot]")], plotOf = (box) => view.plots[Number(box.dataset.plot)];
  const stacked = boxes.filter((b) => plotOf(b).size !== "half").map((b) => margins(plotOf(b), b.clientWidth));
  const shared = [0, 1].map((i) => Math.max(...stacked.map((m) => m[i])));
  boxes.forEach((box) => {
    const plot = plotOf(box);
    const d = drawPlot(plot, box.dataset.plot, box.clientWidth, plot.size === "half" ? margins(plot, box.clientWidth) : shared);
    box.innerHTML = d.svg;
    const svg = box.firstChild, probe = svg.querySelector(".probe");
    const clear = () => { probe.innerHTML = ""; };
    svg.addEventListener("pointerleave", clear);
    svg.addEventListener("pointermove", (e) => {
      const b = svg.getBoundingClientRect(), k = d.w / b.width, mx = (e.clientX - b.left) * k, my = (e.clientY - b.top) * k;
      let best = null, far = 30 * 30;
      for (const q of d.hover) { const r = (q[0] - mx) ** 2 + (q[1] - my) ** 2; if (r < far) { far = r; best = q; } }
      if (!best) return clear();
      const t = short(best[2]) + ", " + short(best[3]) + (best[4] ? "  " + plain(best[4]) : ""), tw = t.length * 6.6 + 14;
      const x = Math.min(d.w - tw - 2, Math.max(2, best[0] + 10)), y = best[1] > 40 ? best[1] - 32 : best[1] + 10;
      probe.innerHTML = `<circle cx="${f1(best[0])}" cy="${f1(best[1])}" r="6.5" fill="none" stroke="#222222" stroke-width="1.4"/><rect x="${f1(x)}" y="${f1(y)}" width="${f1(tw)}" height="22" fill="#fff" stroke="#999999"/><text x="${f1(x + 7)}" y="${f1(y + 15.5)}" style="font-size:12px" xml:space="preserve">${esc(t)}</text>`;
    });
  });
}

// ---------------------------------------------------------------------------------------------------------- view
function plotsHtml(view) {
  let html = "", open = false;
  view.plots.forEach((p, i) => {
    const half = p.size === "half";
    if (half && !open) { html += '<div class="halves">'; open = true; }
    if (!half && open) { html += "</div>"; open = false; }
    const sub = i === 0 && view.subtitle ? `<p class="subtitle">${rich(view.subtitle)}</p>` : "";
    html += `<figure class="plot ${p.size}"><h2>${rich(p.title)}</h2>${sub}${legend(p)}<div data-plot="${i}"></div>${p.note ? `<p class="note">${rich(p.note)}</p>` : ""}</figure>`;
  });
  return html + (open ? "</div>" : "");
}
function gridHtml(t, cls) {
  const cell = (v, i, tag) => `<${tag}${i ? ' class="n"' : ""}${tag === "th" ? ' scope="col"' : ""}>${rich(v)}</${tag}>`;
  return `<table class="${cls || ""}"><thead><tr>${t.head.map((v, i) => cell(v, i, "th")).join("")}</tr></thead><tbody>${
    t.body.map((r) => "<tr>" + r.map((v, i) => i ? cell(v, i, "td") : `<th scope="row">${rich(v)}</th>`).join("") + "</tr>").join("")}</tbody></table>${t.note ? `<p>${rich(t.note)}</p>` : ""}`;
}
function rowsHtml(t) {
  return `<table class="fixed"><tbody>${t.rows.map(([a, b, c]) => `<tr><th scope="row">${rich(a)}</th><td class="n">${rich(b)}</td><td class="u">${rich(c)}</td></tr>`).join("")}</tbody></table>`;
}
function valuesHtml(view) {
  const r = view.result, tables = [...(view.tables || [])];
  let html = "";
  if (r) {
    html += `<div><h2 class="rule">${rich(r.label)}</h2><div class="value${/^[A-Za-z]{3}/.test(r.value) ? " text" : ""}"><span class="mono">${rich(r.value)}</span><span>${rich(r.unit)}</span></div>`;
    if (tables.length && tables[0].title === r.label && tables[0].rows) html += rowsHtml(tables.shift());
    html += "</div>";
  }
  for (const t of tables) html += `<div><h2 class="rule">${rich(t.title)}</h2>${t.rows ? rowsHtml(t) : gridHtml(t)}</div>`;
  if (view.notes && view.notes.length) html += `<div><h2 class="rule">Warnings from the package</h2>${view.notes.map((n) => `<p>${rich(n)}</p>`).join("")}</div>`;
  const last = [...(view.validity || []), ...(view.sources || [])];
  if (last.length) html += `<div><h2 class="rule">Validity and sources</h2>${last.map((n) => `<p>${rich(n)}</p>`).join("")}<p><a href="${esc(config.provenance)}">All sources</a></p></div>`;
  return html;
}
function setsHtml(view) {
  let html = `<div><h2>${rich(view.lead.title)}</h2><p>${rich(view.lead.text)}</p></div><div id="record-controls" class="conditions-inline"></div>`;
  for (const t of view.datasets) {
    html += `<div><h3>${rich(t.title)}</h3><table class="wide"><thead><tr>${t.head.map((v, i) => `<th scope="col"${i ? ' class="n"' : ""}>${rich(v)}</th>`).join("")}</tr></thead><tbody>${
      t.body.map((r) => `<tr class="${r.key === null ? (r.cells[0] === "All" ? "all" : "") : r.key === view.selected ? "on" : ""}">` + r.cells.map((v, i) => i ? `<td class="n">${rich(v)}</td>`
        : `<th scope="row">${r.key === null ? rich(v) : `<button type="button" data-key="${esc(r.key)}" aria-pressed="${r.key === view.selected}">${rich(v)}</button>`}</th>`).join("") + "</tr>").join("")}</tbody></table></div>`;
  }
  return html + (view.caveats || []).map((c) => `<p class="caveat">${rich(c)}</p>`).join("");
}

function show(view) {
  shown = view;
  const plots = main.querySelector(".plots"), side = main.querySelector(".values"), sets = main.querySelector(".sets");
  main.classList.remove("busy");
  $("csv").disabled = Boolean(view.refusal);
  if (view.refusal) {
    plots.innerHTML = `<div class="refusal"><h2>Refused by the package</h2><p>${rich(view.refusal)}</p></div>`;
    if (side) side.innerHTML = "";
    return;
  }
  if (sets) {
    const focus = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.key : null;
    const controls = document.getElementById("record-controls");
    sets.innerHTML = setsHtml(view);
    if (controls && controls.childNodes.length) document.getElementById("record-controls").replaceWith(controls);
    else buildControls(document.getElementById("record-controls"));
    if (focus) { const b = [...sets.querySelectorAll("[data-key]")].find((n) => n.dataset.key === focus); if (b) b.focus({ preventScroll: true }); }
  }
  let html = plotsHtml(view);
  if (view.points) html += `<h3>${rich(view.points.title)}</h3><div class="scroll" tabindex="0" role="region" aria-label="${esc(plain(view.points.title))}">${gridHtml(view.points, "wide points")}</div>`;
  if (!side && view.sources) html += `<p class="note">${view.sources.map(rich).join(" ")} <a href="${esc(config.provenance)}">All sources</a></p>`;
  if (!side && view.notes) html += view.notes.map((n) => `<p class="note">${rich(n)}</p>`).join("");
  plots.innerHTML = html;
  if (side) side.innerHTML = valuesHtml(view);
  paintPlots(view, plots);
}

// ------------------------------------------------------------------------------------------------------ controls
const visible = (c) => !c.when || c.when.in.includes(values[c.when.control]);
const defaults = (t) => ({ ...(t.start || {}), ...Object.fromEntries(t.controls.map((c) => [c.name, c.value])) });

function buildControls(holder) {
  let html = "";
  for (const c of tab.controls) {
    const id = "c-" + c.name;
    if (c.group) html += `<h2 class="rule">${rich(c.group)}</h2>`;
    if (c.kind === "select") html += `<div class="field wide" data-c="${c.name}"><label for="${id}">${rich(c.label)}</label><select id="${id}">${c.options.map((o, i) => `<option value="${i}">${esc(o[1])}</option>`).join("")}</select></div>`;
    else if (c.kind === "check") html += `<div data-c="${c.name}"><label class="check"><input type="checkbox" id="${id}">${rich(c.label)}</label></div>`;
    else {
      const log = c.scale === "log", lo = log ? Math.log10(c.min) : c.min, hi = log ? Math.log10(c.max) : c.max;
      html += `<div class="field" data-c="${c.name}"><label for="${id}">${rich(c.label)}${c.unit ? ` (${rich(c.unit)})` : ""}</label><input type="text" inputmode="decimal" autocomplete="off" id="${id}">${
        c.slider === false ? "" : `<input type="range" id="${id}-r" aria-label="${esc(plain(c.label))}, slider" min="${lo}" max="${hi}" step="${log ? 0.01 : c.step}">`}</div>`;
    }
  }
  if (tab.reset) html += `<button type="button" id="reset">${esc(tab.reset.label)}</button>`;
  if (tab.layout === "bench") html += '<details class="call"><summary>Same result in Python</summary><pre id="call"></pre></details>';
  holder.innerHTML = html;
  for (const c of tab.controls) {
    const el = $("c-" + c.name), range = $("c-" + c.name + "-r");
    if (c.kind === "select") el.addEventListener("change", () => set(c, c.options[Number(el.value)][0]));
    else if (c.kind === "check") el.addEventListener("change", () => set(c, el.checked));
    else {
      el.addEventListener("change", () => {
        const v = parse(el.value);
        el.classList.toggle("bad", v === null);
        if (v !== null) set(c, Math.min(c.max, Math.max(c.min, c.integer ? Math.round(v) : v)));
      });
      if (range) range.addEventListener("input", () => {
        const v = c.scale === "log" ? 10 ** Number(range.value) : Number(range.value);
        set(c, c.integer ? Math.round(v) : Number(v.toPrecision(c.scale === "log" ? c.figures || 2 : 6)));
      });
    }
  }
  if (tab.reset) $("reset").addEventListener("click", () => {
    const kept = Object.fromEntries((tab.reset.keep || []).map((k) => [k, values[k]]));
    values = { ...defaults(tab), ...kept };
    for (const c of tab.controls) if (kept[c.name] !== undefined && c.sets) Object.assign(values, c.sets[kept[c.name]] || {});
    refresh();
  });
  syncControls();
}
function parse(text) {
  const s = String(text).trim().replace(/−/g, "-").replace(/,/g, ".").replace(/\s*[×x*]\s*10\^?/i, "e").replace(/^10\^/, "1e");
  const v = Number(s);
  return s === "" || !isFinite(v) ? null : v;
}
function typed(c, v) {
  const a = Math.abs(v);
  return a !== 0 && (a >= 1e5 || a < 1e-3) ? v.toExponential(3).replace(/\.?0+e/, "e").replace("e+", "e") : String(Number(v.toPrecision(6)));
}
function syncControls() {
  for (const c of tab.controls) {
    const el = $("c-" + c.name), range = $("c-" + c.name + "-r"), v = values[c.name];
    if (!el) continue;
    if (c.kind === "select") {
      el.value = String(c.options.findIndex((o) => o[0] === v));
      if (c.only) c.options.forEach((o, i) => { el.options[i].hidden = el.options[i].disabled = !c.only.map[values[c.only.control]].includes(o[0]); });
    }
    else if (c.kind === "check") el.checked = v;
    else {
      if (document.activeElement !== el || parse(el.value) !== v) el.value = typed(c, v);
      el.classList.remove("bad");
      if (range && document.activeElement !== range) range.value = c.scale === "log" ? Math.log10(v) : v;
    }
    main.querySelector(`[data-c="${c.name}"]`).hidden = !visible(c);
  }
  const pre = $("call");
  if (pre) pre.textContent = pythonCall();
}
function set(c, v) {
  if (values[c.name] === v) return syncControls();
  values = { ...values, [c.name]: v, ...(c.sets && c.sets[v] ? c.sets[v] : {}) };
  refresh();
}
const compact = (v) => { const a = Math.abs(v); return a !== 0 && (a >= 1e6 || a < 1e-3) ? v.toExponential().replace("e+", "e") : String(v); };
function pythonCall() {
  const lit = (v) => typeof v === "boolean" ? (v ? "True" : "False") : typeof v === "string" ? JSON.stringify(v) : compact(v);
  const hidden = tab.controls.filter((c) => !visible(c)).map((c) => c.name);
  const args = Object.keys(values).filter((k) => !hidden.includes(k)).map((k) => k + "=" + lit(values[k]));
  return `from ${config.package} import views\n\nviews.${tab.view}(${args.join(", ")})`;
}

// ------------------------------------------------------------------------------------------------- state and engine
const keyOf = (t, v) => JSON.stringify([t.view, v]);
function writeHash() {
  const d = defaults(tab), q = new URLSearchParams();
  for (const k of Object.keys(d)) if (values[k] !== d[k]) q.set(k, typeof values[k] === "number" ? compact(values[k]) : String(values[k]));
  const s = q.toString();
  history.replaceState(null, "", "#" + tab.id + (s ? "?" + s : ""));
  const link = [...$("tabs").children].find((a) => a.dataset.id === tab.id);
  if (link) link.href = location.hash;                       // coming back to a tab keeps its conditions
}
function readHash() {
  const [id, query] = location.hash.slice(1).split("?");
  const t = config.tabs.find((k) => k.id === id) || config.tabs[0], v = defaults(t), q = new URLSearchParams(query || "");
  if (t.select && q.has(t.select)) v[t.select] = q.get(t.select);
  for (const c of t.controls) {
    if (!q.has(c.name)) continue;
    const s = q.get(c.name);
    if (c.kind === "select") { const o = c.options.find((k) => String(k[0]) === s); if (o) v[c.name] = o[0]; }
    else if (c.kind === "check") v[c.name] = s === "true";
    else { const n = parse(s); if (n !== null) v[c.name] = Math.min(c.max, Math.max(c.min, n)); }
  }
  return [t, v];
}
function fitTabs() {                                         // tabs that do not fit beside the title get their own row
  const nav = $("tabs"), head = document.querySelector(".head"), current = nav.querySelector("[aria-current]");
  head.classList.remove("two");
  if (nav.scrollWidth > nav.clientWidth + 1) head.classList.add("two");
  nav.scrollLeft = current && nav.scrollWidth > nav.clientWidth + 1 ? current.offsetLeft - nav.offsetLeft - 20 : 0;
}
function openTab(t, v) {
  tab = t; values = v; shown = null;
  document.title = t.label + " · " + config.name;
  for (const a of $("tabs").children) { if (a.dataset.id === t.id) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); }
  fitTabs();
  main.className = t.layout;
  main.innerHTML = t.layout === "record" ? '<section class="sets" aria-label="Data sets"></section><section class="plots" aria-label="Selected data set"></section>'
    : '<section class="conditions" aria-label="Conditions"></section><section class="plots" aria-label="Plots"></section><section class="values" aria-label="Values"></section>';
  if (t.layout === "bench") buildControls(main.querySelector(".conditions"));
  refresh();
}
function refresh() {
  syncControls();
  writeHash();
  const key = keyOf(tab, values);
  if (cache.has(key)) { wanted = null; show(cache.get(key)); status(); return; }
  if ((failure || !shown) && cache.has(keyOf(tab, defaults(tab)))) show(cache.get(keyOf(tab, defaults(tab))));   // something to look at meanwhile
  if (failure) { status(); return; }                                                   // no engine: the starting values stay
  main.classList.add("busy");
  wanted = { key, fn: tab.view, kwargs: JSON.stringify(values) };
  pump();
  status();
}
function pump() {
  if (!ready || inflight || !wanted) return;
  inflight = wanted; wanted = null;
  worker.postMessage({ type: "view", ...inflight });
}
let progress = "", failure = "";
function status(message) {
  const el = $("status");
  el.classList.toggle("bad", Boolean(message || failure));
  if (message || failure) el.textContent = message || failure;
  else if (!ready) el.textContent = progress ? `${progress}. ${main.classList.contains("busy") ? "The new conditions are computed when it is ready." : "The values shown were computed when this page was built."}` : "";
  else el.textContent = "";
}
function startWorker() {
  try { worker = new Worker("worker.js"); } catch (err) { failure = "Python could not start: " + err; status(); return; }
  const stopped = "Python did not load, so changed conditions cannot be computed. The starting values shown are correct. Reload the page to try again.";
  const fail = (why) => { console.warn(why); failure = stopped; refresh(); };
  worker.onerror = (e) => fail(e.message);
  worker.onmessage = ({ data: m }) => {
    if (m.type === "progress") progress = m.text;
    else if (m.type === "ready") { ready = true; pump(); }
    else if (m.type === "failed") { fail(m.message); return; }
    else {
      inflight = null;
      if (m.type === "view") {
        cache.set(m.key, JSON.parse(m.json));
        if (cache.size > 200) cache.delete(cache.keys().next().value);
        if (m.key === keyOf(tab, values)) show(cache.get(m.key));
      } else if (m.key === keyOf(tab, values)) { main.classList.remove("busy"); status("The package stopped with an error: " + m.message); pump(); return; }
      pump();
    }
    status();
  };
  progress = `Starting Python (about ${config.download} on the first visit)`;
  worker.postMessage({ type: "init", wheel: config.wheel, packages: config.packages, module: config.module });
}

// ------------------------------------------------------------------------------------------------------- actions
function csvText() {
  const q = (v) => { const s = v === null ? "" : typeof v === "number" ? compact(v) : plain(String(v)).replace(/−/g, "-").replace(/\u202f/g, ""); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
  const out = [`# ${config.package} ${config.version}, ${plain(shown.title || tab.label)}`, "# " + pythonCall().split("\n").pop(), "# " + location.href];
  if (shown.points) { out.push(shown.points.head.map(q).join(",")); for (const r of shown.points.body) out.push(r.map(q).join(",")); return out.join("\n") + "\n"; }
  out.push("plot,series,x_label,y_label,x,y");
  for (const p of shown.plots) for (const s of p.series) {
    if (s.kind === "image") continue;
    const name = s.label || s.tag || (s.role.startsWith("measured") ? "measured" : s.role);
    s.y.forEach((y, i) => out.push([p.title, name, p.x.label, p.y.label, s.kind === "bars" ? (s.x[i] + s.x[i + 1]) / 2 : s.x[i], y].map(q).join(",")));
  }
  return out.join("\n") + "\n";
}
function download() {
  if (!shown || shown.refusal) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\ufeff" + csvText()], { type: "text/csv" }));
  a.download = `${config.package}_${tab.id}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
async function copy(text, button) {
  const before = button.textContent;
  try { await navigator.clipboard.writeText(text); button.textContent = "Copied"; }
  catch { window.prompt("Copy this text", text); }
  setTimeout(() => { button.textContent = before; }, 1400);
}
function cite() {
  const d = $("dialog");
  d.innerHTML = `<h2 id="dialog-title">Cite this software</h2><p>${esc(config.cite.text)}</p><pre>${esc(config.cite.bibtex)}</pre><p>Please also cite the measurements and models named under “Validity and sources”.</p><div class="actions"><button type="button" id="copy-bib">Copy BibTeX</button><button type="button" id="close">Close</button></div>`;
  d.showModal();
  $("copy-bib").addEventListener("click", (e) => copy(config.cite.bibtex, e.currentTarget));
  $("close").addEventListener("click", () => d.close());
}

async function start() {
  try {
    const get = async (f) => { const r = await fetch(f); if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`); return r.json(); };
    let first;
    [config, first] = await Promise.all([get("panels.json"), get("defaults.json")]);
    for (const t of config.tabs) if (first[t.id]) cache.set(keyOf(t, defaults(t)), first[t.id]);
  } catch (err) { failure = "The page settings did not load: " + err.message; status(); return; }
  $("name").textContent = config.name;
  $("package").textContent = `${config.package} ${config.version}`;
  $("tabs").innerHTML = config.tabs.map((t) => `<a href="#${t.id}" data-id="${t.id}">${esc(t.label)}</a>`).join("");
  $("foot").innerHTML = config.links.map((l) => `<a href="${esc(l.href)}">${esc(l.label)}</a>`).join("") + `<span>${esc(config.runtime)}</span>`;
  $("csv").addEventListener("click", download);
  $("link").addEventListener("click", (e) => copy(location.href, e.currentTarget));
  $("cite").addEventListener("click", cite);
  main.addEventListener("click", (e) => {
    const b = e.target.closest("[data-key]");
    if (b) { values = { ...values, [tab.select]: b.dataset.key }; refresh(); }
  });
  window.addEventListener("hashchange", () => openTab(...readHash()));
  let width = window.innerWidth;
  window.addEventListener("resize", () => { if (window.innerWidth !== width) { width = window.innerWidth; fitTabs(); if (shown && !shown.refusal) paintPlots(shown, main); } });
  openTab(...readHash());
  if (document.fonts) document.fonts.ready.then(() => { fitTabs(); if (shown && !shown.refusal) paintPlots(shown, main); });
  startWorker();
}
start();
