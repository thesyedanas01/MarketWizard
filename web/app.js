"use strict";
const M = 1380, NAMES = ["NQ", "ES", "YM"], DECIMALS = [2, 2, 0];
const VIEWS = {  // candle minutes, quarter length, parent length, minutes on screen, true opens shown
  daily: { tf: 15, quarter: 360, parent: 1380, span: 1900, opens: ["week", "day"] },
  "90m": { tf: 5, quarter: 90, parent: 360, span: 560, opens: ["day", "90m"] },
  micro: { tf: 1, quarter: 22.5, parent: 90, span: 170, opens: ["90m", "micro"] },
};
const COLOR = { up: "#26a69a", down: "#ef5350", grid: "#2a2a27", quarter: "#45453f", parent: "#77776e",
  text: "#efefef", muted: "#a3a39c", ssmt: "#9085e9", open: "#3987e5", stop: "#d95926", surface: "#1a1a19" };
const AXIS = 66, FOOT = 18, HEAD = 34;
const $ = id => document.getElementById(id);
const panels = [...document.querySelectorAll(".panel")];

let sessions = [], session = "", view = "90m", now = 0, bars = [], state = null, reviews = {};
let selected = null, playing = false, generation = 0, right = null, span = VIEWS[view].span, hover = null;

const clock = m => {
  const t = (m + 1080 + 14400) % 1440;
  return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
};
// The previous session is drawn right before this one, so its minutes are -1380 to -1.
const clockOf = m => clock(m < 0 ? m + M : m);
const price = (x, a) => x.toLocaleString("en-US", { minimumFractionDigits: DECIMALS[a], maximumFractionDigits: DECIMALS[a] });
const percent = x => `${Math.round(x * 100)}%`;
const PARENT = { daily: "weekly", "90m": "daily", micro: "90m" };
const visible = s => s.cycle === view && (s.htf >= 0 || $("ignored").checked);
const signed = x => `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(2)}R`;
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};

async function api(path, options) {
  const r = await fetch(path, options);
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${r.status})`);
  }
  return r.json();
}

// ------------------------------------------------------------ moving through time
let queue = Promise.resolve();
function run(task) {  // one request at a time, so minutes always arrive in order
  queue = queue.then(task).catch(e => { stop(); $("status").textContent = e.message; });
  return queue;
}

async function advance(to, pause) {
  const mine = generation;
  const after = bars.length ? bars[bars.length - 1][0] + 1 : -M;
  const q = new URLSearchParams({ session, after, now: to });
  if (pause) q.set("pause", view);
  const next = await api(`/api/step?${q}`);
  if (mine !== generation) return;
  const known = new Set((state?.setups ?? []).map(s => s.id));
  bars.push(...next.bars);
  state = next;
  now = next.now;
  const fresh = next.setups.filter(s => s.cycle === view && s.htf >= 0 && s.minute === now && !known.has(s.id));
  if (fresh.length) {
    selected = fresh[0].id;
    if (pause) stop();
  }
  if (now >= M) stop();
  $("status").textContent = "";
  render();
}

function jump(to) {  // going back forgets everything after the chosen minute
  stop();
  return run(async () => {
    if (to < now || !bars.length) {
      generation++;
      bars = []; state = null; selected = null;
      $("status").textContent = "Preparing the day…";
    }
    right = null;
    await advance(Math.max(1, Math.min(to, M)));
  });
}

async function open(day, at) {
  if (!sessions.includes(day)) {
    $("status").textContent = "No trading that day, or it is outside 2020–2023 (later years are locked).";
    return;
  }
  stop();
  session = day;
  $("date").value = day;
  now = M + 1;
  await run(async () => {
    reviews = Object.fromEntries((await api(`/api/reviews?session=${day}`)).map(r => [r.id, r]));
  });
  await jump(at);
}

function stop() {
  playing = false;
  $("play").textContent = "▶ Play";
}

async function play() {
  if (playing) return stop();
  if (now >= M) return;
  playing = true;
  $("play").textContent = "❚❚ Pause";
  while (playing) {
    const speed = +$("speed").value, wait = speed === 1 ? 1000 : 200;
    const began = performance.now();
    await run(() => playing ? advance(Math.min(M, now + Math.max(1, speed * wait / 1000)), $("pause").checked) : null);
    await new Promise(r => setTimeout(r, Math.max(0, wait - (performance.now() - began))));
  }
}

function candle() {
  stop();
  const tf = VIEWS[view].tf;
  return run(() => now < M ? advance(Math.min(M, (Math.floor(now / tf) + 1) * tf)) : null);
}

async function toSetup() {
  stop();
  await run(async () => {
    const { minute } = await api(`/api/next?${new URLSearchParams({ session, now, cycle: view })}`);
    if (minute === null) {
      $("status").textContent = "No more tCISD setups on this cycle today.";
      setTimeout(() => { $("status").textContent = ""; }, 2500);
      return;
    }
    right = null;
    await advance(minute, true);
  });
}

// ------------------------------------------------------------ charts
function candlesOf(a, tf) {
  const out = [];
  for (const b of bars) {
    const k = Math.floor(b[0] / tf), i = 1 + a * 4, last = out[out.length - 1];
    if (last && last.k === k) {
      last.h = Math.max(last.h, b[i + 1]); last.l = Math.min(last.l, b[i + 2]); last.c = b[i + 3];
    } else out.push({ k, m: k * tf, o: b[i], h: b[i + 1], l: b[i + 2], c: b[i + 3] });
  }
  return out;
}

function extreme(a, from, to, side) {  // [minute, price] of the low or high in [from, to)
  let best = null;
  const i = 1 + a * 4 + (side === "low" ? 2 : 1);
  for (let n = Math.max(0, from + M); n < Math.min(bars.length, to + M); n++) {
    const p = bars[n][i];
    if (!best || (side === "low" ? p < best[1] : p > best[1])) best = [bars[n][0], p];
  }
  return best;
}

function niceStep(range, count) {
  const raw = range / count, base = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map(x => x * base).find(x => x >= raw);
}

let hits = [[], [], []];

function draw() {
  if (!state) return;
  panels.forEach((_, a) => drawPanel(a));
}

function drawPanel(a) {
  const canvas = panels[a].firstElementChild, ratio = devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W || !H) return;
  if (canvas.width !== Math.round(W * ratio) || canvas.height !== Math.round(H * ratio)) {
    canvas.width = Math.round(W * ratio); canvas.height = Math.round(H * ratio);
  }
  const c = canvas.getContext("2d");
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.fillStyle = COLOR.surface; c.fillRect(0, 0, W, H);
  const v = VIEWS[view], plot = W - AXIS, foot = a === 2 ? FOOT : 4, bottom = H - foot;
  const end = right ?? now + span * 0.08, begin = end - span;
  const X = m => (m - begin) / span * plot;
  const candles = candlesOf(a, v.tf).filter(x => x.m + v.tf > begin && x.m < end);
  if (!candles.length) return;

  const chosen = state.setups.find(s => s.id === selected && s.index === NAMES[a] && s.cycle === view);
  const opens = state.opens.filter(o => v.opens.includes(o.cycle) && o.minute < end && o.until > begin);
  let low = Math.min(...candles.map(x => x.l)), high = Math.max(...candles.map(x => x.h));
  const room = (high - low) * 0.6;
  if (chosen) for (const p of [chosen.stop, chosen.target])
    if (p > low - room && p < high + room) { low = Math.min(low, p); high = Math.max(high, p); }
  const pad = (high - low || 1) * 0.07;
  low -= pad; high += pad;
  const Y = p => HEAD + (high - p) / (high - low) * (bottom - HEAD);

  c.font = "11px system-ui, 'Segoe UI', sans-serif"; c.textBaseline = "middle"; c.lineWidth = 1;
  // price grid
  const gap = niceStep(high - low, Math.max(2, (bottom - HEAD) / 45));
  for (let p = Math.ceil(low / gap) * gap; p < high; p += gap) {
    const y = Math.round(Y(p)) + 0.5;
    line(c, 0, y, plot, y, COLOR.grid);
    c.fillStyle = COLOR.muted; c.textAlign = "left"; c.fillText(price(p, a), plot + 6, y);
  }

  c.save(); c.beginPath(); c.rect(0, 0, plot, H); c.clip();
  // quarters: Q1 to Q4 of the chosen cycle, with the bigger cycle's edges brighter
  for (let base = -M; base < M; base += M) for (let i = 0; i * v.quarter < M; i++) {
    const m = base + Math.ceil(i * v.quarter), next = base + Math.min(M, Math.ceil((i + 1) * v.quarter));
    if (m > end || next < begin) continue;
    const parent = (i * v.quarter) % v.parent === 0, x = Math.round(X(m)) + 0.5;
    line(c, x, 20, x, bottom, parent ? COLOR.parent : COLOR.quarter, parent ? [] : [3, 4]);
    const number = Math.round((i * v.quarter % v.parent) / v.quarter) + 1;
    const l = Math.max(X(m), 0), r = Math.min(X(next), plot);
    if (r - l > 20) { c.fillStyle = COLOR.muted; c.textAlign = "center"; c.fillText(`Q${number}`, (l + r) / 2, 26); }
    if (a === 2 && X(m) > 15 && X(m) < plot - 15) {
      c.fillStyle = COLOR.muted; c.textAlign = "center"; c.fillText(clockOf(m), X(m), H - 8);
    }
  }
  // candles
  const width = Math.max(1, Math.min(14, v.tf / span * plot * 0.7));
  for (const k of candles) {
    const x = X(k.m + v.tf / 2), up = k.c >= k.o, color = up ? COLOR.up : COLOR.down;
    const top = Y(Math.max(k.o, k.c)), tall = Math.max(1, Y(Math.min(k.o, k.c)) - top);
    line(c, x, Y(k.h), x, top, color); line(c, x, top + tall, x, Y(k.l), color);
    if (up && width > 4) { c.strokeStyle = color; c.strokeRect(x - width / 2 + 0.5, top, width - 1, tall); }
    else { c.fillStyle = color; c.fillRect(x - width / 2, top, width, tall); }
  }
  // true opens
  const used = [];
  for (const o of opens) {
    const y = Y(o.prices[a]);
    if (y < HEAD || y > bottom) continue;
    line(c, X(o.minute), y, X(Math.min(o.until, now)), y, COLOR.open, [], 1.5);
    if (o.until > now) {
      const row = used.some(u => Math.abs(u - (y - 8)) < 13) ? y + 8 : y - 8;
      used.push(row);
      label(c, `${{ day: "Day", week: "Week" }[o.cycle] ?? o.cycle} true open`, X(now) - 4, row, "right");
    }
  }
  // SSMT
  const setup = state.setups.find(s => s.id === selected && s.cycle === view);
  const cause = setup && state.ssmts.filter(s => s.cycle === view && s.onset < setup.minute
    && s.side === (setup.side === "LONG" ? "low" : "high")).at(-1);
  for (const s of state.ssmts) {
    // A failed SSMT is hidden, unless the chosen setup came from it. Then it is drawn as it stood at entry.
    const frozen = s.failed && s === cause;
    if (s.cycle !== view || (s.failed && !frozen) || s.end < begin || s.previous > end) continue;
    const from = extreme(a, s.previous, s.start, s.side);
    const to = extreme(a, s.start, frozen ? Math.min(s.end, setup.minute) : s.end, s.side);
    if (!from || !to) continue;
    const x1 = X(from[0] + 0.5), x2 = X(to[0] + 0.5), y1 = Y(from[1]), y2 = Y(to[1]), swept = s.broke[a] !== null && !(frozen && s.broke[a] >= setup.minute);
    line(c, x1, y1, x2, y2, COLOR.ssmt, swept ? [] : [5, 4], 2);
    if (x2 > 40 && s.end > now - span * 0.5) label(c, (swept ? "SSMT: swept" : "held") + (frozen ? " (failed later)" : ""), (x1 + x2) / 2, (y1 + y2) / 2 + (s.side === "low" ? 11 : -11), "center");
  }
  // the chosen setup
  if (chosen) {
    const x = X(chosen.minute), until = X(chosen.exit ? chosen.exit.minute + 1 : now + span * 0.05);
    const long = chosen.side === "LONG";
    line(c, X(chosen.mark_minute), Y(chosen.mark), x, Y(chosen.mark), COLOR.text, [2, 3], 1.5);
    label(c, "mark open", X(chosen.mark_minute), Y(chosen.mark) + (long ? 10 : -10), "left");
    for (const [name, p, color] of [["Stop", chosen.stop, COLOR.stop], ["2R target", chosen.target, COLOR.text]]) {
      const y = Math.max(HEAD + 6, Math.min(bottom - 6, Y(p))), off = y !== Y(p);
      if (!off) line(c, x, y, until, y, color, [6, 4], 1.5);
      label(c, `${name} ${price(p, a)}${off ? (p > high ? " ↑" : " ↓") : ""}`, x + 4, y + (Y(p) < Y(chosen.entry) ? -8 : 8), "left");
    }
    line(c, x, Y(chosen.entry), until, Y(chosen.entry), COLOR.muted, [2, 3]);
  }
  hits[a] = [];
  for (const s of state.setups) {
    if (s.index !== NAMES[a] || !visible(s) || s.minute < begin || s.minute > end) continue;
    const x = X(s.minute), y = Y(s.entry), d = s.side === "LONG" ? 1 : -1, r = s.id === selected ? 9 : 7;
    c.beginPath(); c.moveTo(x, y - d * r); c.lineTo(x - r, y + d * r * 0.8); c.lineTo(x + r, y + d * r * 0.8); c.closePath();
    c.fillStyle = s.htf < 0 ? COLOR.parent : COLOR.text; c.fill(); c.strokeStyle = COLOR.surface; c.lineWidth = 2; c.stroke();
    hits[a].push({ x, y, id: s.id });
  }
  c.restore();

  // last price, name and hovered candle
  const last = bars[bars.length - 1][4 + a * 4], y = Math.max(HEAD, Math.min(bottom - 8, Y(last)));
  c.fillStyle = COLOR.text; c.fillRect(plot, y - 8, AXIS, 16);
  c.fillStyle = "#111110"; c.textAlign = "left"; c.fillText(price(last, a), plot + 6, y);
  let shown = null;
  if (hover) {
    const m = begin + hover.x / plot * span;
    shown = candles.find(k => k.k === Math.floor(m / v.tf));
    if (hover.x < plot) line(c, hover.x, 20, hover.x, bottom, COLOR.muted, [2, 3]);
    if (hover.panel === a && hover.y > HEAD && hover.y < bottom && hover.x < plot) {
      line(c, 0, hover.y, plot, hover.y, COLOR.muted, [2, 3]);
      c.fillStyle = "#45453f"; c.fillRect(plot, hover.y - 8, AXIS, 16);
      c.fillStyle = COLOR.text;
      c.fillText(price(high - (hover.y - HEAD) / (bottom - HEAD) * (high - low), a), plot + 6, hover.y);
    }
  }
  c.textAlign = "left"; c.fillStyle = COLOR.text; c.font = "600 13px system-ui, 'Segoe UI', sans-serif";
  c.fillText(NAMES[a], 8, 10);
  c.font = "11px system-ui, 'Segoe UI', sans-serif"; c.fillStyle = COLOR.muted;
  if (shown) c.fillText(`${clockOf(shown.m)}   O ${price(shown.o, a)}   H ${price(shown.h, a)}   L ${price(shown.l, a)}   C ${price(shown.c, a)}`, 34, 10);
}

function line(c, x1, y1, x2, y2, color, dash = [], width = 1) {
  c.strokeStyle = color; c.lineWidth = width; c.setLineDash(dash);
  c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
  c.setLineDash([]);
}

function label(c, text, x, y, align) {
  c.font = "11px system-ui, 'Segoe UI', sans-serif"; c.textAlign = align;
  c.strokeStyle = COLOR.surface; c.lineWidth = 4; c.lineJoin = "round"; c.strokeText(text, x, y);
  c.fillStyle = COLOR.text; c.fillText(text, x, y);
}

// ------------------------------------------------------------ side panel
const outcome = s => s.filled === false ? "opened past the stop, no trade"
  : !s.exit ? "open"
  : `${{ target: "✓ target", stop: "✕ stopped", time: "⏱ time limit" }[s.exit.result]} ${signed(s.exit.r)}`;

function render() {
  const date = new Date(`${session}T12:00Z`).toLocaleDateString("en-GB",
    { weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  $("clock").textContent = `${clock(now)} NY · ${date} session`;
  document.querySelectorAll("#views button").forEach(b => b.setAttribute("aria-pressed", b.dataset.view === view));

  $("directions").replaceChildren(...["weekly", "daily", "90m"].map(n => {
    const d = state.directions[n];
    const e = el("span", `${n === "90m" ? n : n[0].toUpperCase() + n.slice(1)} ${{ "1": "▲ bullish", "0": "– none", "-1": "▼ bearish" }[d]}`);
    if (n === PARENT[view]) e.className = "parent";
    return e;
  }));

  const box = $("answer");
  box.replaceChildren();
  const rows = state.answer?.rows;
  if (!rows) box.append(el("p", now >= M ? "The session is over." : "No trades in the last 5 minutes, so no answer."));
  else {
    const best = rows[0], a = NAMES.indexOf(best.index);
    box.append(el("div", `${best.side} ${best.index} at ${price(best.entry, a)}`, "lean"),
      el("div", state.answer.trade ? "PAPER TRADE ONLY" : "NO TRADE", "verdict"),
      el("p", `Stop ${price(best.stop, a)} · target ${price(best.target, a)} (2R)`),
      el("p", `Confidence: ${percent(best.hit)} target first, ${percent(best.stopped)} stopped first`),
      el("p", `Expected after costs: ${signed(best.expected)}`),
      el("p", "No edge is proven yet. Do not trade real money on this.", "muted"));
    const table = el("table"), head = el("tr");
    for (const h of ["Trade", "Target", "Stopped", "Expected"]) head.append(el("th", h));
    table.append(head);
    for (const r of rows) {
      const tr = el("tr", undefined, r.htf < 0 ? "ignored" : "");
      for (const t of [`${r.index} ${r.side.toLowerCase()}${r.source === "any time" ? "" : ` (${r.source})`}`,
        percent(r.hit), percent(r.stopped), r.htf < 0 ? "ignored" : signed(r.expected)]) tr.append(el("td", t));
      table.append(tr);
    }
    box.append(table);
  }

  const mine = state.setups.filter(visible).reverse();
  const hidden = state.setups.filter(s => s.cycle === view && s.htf < 0).length;
  $("ignoredcount").textContent = `Show ${hidden} ignored (against the ${PARENT[view]} SSMT)`;
  $("count").textContent = `on this cycle: ${mine.length}`;
  const list = $("setups"), scroll = list.scrollTop;
  list.replaceChildren(...mine.map(s => {
    const b = el("button");
    const seen = { take: " · take", skip: " · skip", wrong: " · not a tCISD" }[reviews[s.id]?.verdict] ?? "";
    b.append(el("span", `${s.side === "LONG" ? "▲" : "▼"} ${clock(s.minute)} ${s.index} ${s.side.toLowerCase()}${seen}`),
      el("span", outcome(s), "muted"));
    b.setAttribute("aria-pressed", s.id === selected);
    b.onclick = () => choose(s.id);
    return b;
  }));
  list.scrollTop = scroll;
  if (!mine.length) list.append(el("p", "None yet.", "muted"));

  const s = mine.find(x => x.id === selected);
  $("review").hidden = !s;
  if (s) {
    const a = NAMES.indexOf(s.index);
    $("reviewing").textContent = `${clock(s.minute)} ${s.index} ${s.side.toLowerCase()} at ${price(s.entry, a)}. `
      + `Model: ${percent(s.hit)} target, ${signed(s.expected)} expected. ${s.htf ? `It is ${s.htf > 0 ? "with" : "against"} the ${PARENT[view]} SSMT.` : `There is no standing ${PARENT[view]} SSMT.`}`;
    document.querySelectorAll("[data-verdict]").forEach(b =>
      b.setAttribute("aria-pressed", reviews[s.id]?.verdict === b.dataset.verdict));
    if ($("note").dataset.id !== s.id) { $("note").dataset.id = s.id; $("note").value = reviews[s.id]?.note ?? ""; }
  }
  draw();
}

function choose(id) {
  selected = id;
  const s = state.setups.find(x => x.id === id);
  const end = right ?? now + span * 0.08;
  if (s.minute < end - span * 0.95 || s.minute > end) right = Math.min(now + span * 0.08, s.minute + span * 0.4);
  render();
}

async function save(id, verdict, note) {
  try {
    await api("/api/reviews", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session, id, verdict, note }) });
    reviews[id] = { id, verdict, note };
    return true;
  } catch (e) {
    $("status").textContent = `Not saved: ${e.message}`;
    return false;
  }
}

// ------------------------------------------------------------ controls
$("play").onclick = play;
$("step").onclick = candle;
$("skip").onclick = toSetup;
$("ignored").onchange = () => { if (state) render(); };
$("random").onclick = () => open(sessions[Math.floor(Math.random() * sessions.length)], 930);
const shift = by => { const d = sessions[sessions.indexOf(session) + by]; if (d) open(d, 930); };
$("prev").onclick = () => shift(-1);
$("nextday").onclick = () => shift(1);
$("date").onchange = e => { if (e.target.value) open(e.target.value, 930); };
$("go").onclick = () => {
  const [h, m] = $("time").value.split(":").map(Number);
  const to = (h * 60 + m - 1080 + 1440) % 1440;
  if (Number.isNaN(to) || to >= M) { $("status").textContent = "The market is closed from 17:00 to 18:00."; return; }
  jump(to);
};
document.querySelectorAll("#views button").forEach(b => b.onclick = () => {
  view = b.dataset.view; span = VIEWS[view].span; right = null;
  selected = state?.setups.filter(visible).at(-1)?.id ?? null;
  if (state) render();
});
document.querySelectorAll("[data-verdict]").forEach(b => b.onclick = async () => {
  if (await save(selected, b.dataset.verdict, $("note").value)) render();
});
$("missed").onclick = async () => {
  if (await save(`missed-${now}-${view}`, "missed", $("missednote").value)) {
    $("missednote").value = "";
    $("missed").textContent = `Saved at ${clock(now)}`;
    setTimeout(() => { $("missed").textContent = "Save a missed setup at this minute"; }, 2000);
  }
};
document.onkeydown = e => {
  if (e.target.closest("input, select, button, summary")) return;
  if (e.key === " ") { e.preventDefault(); play(); }
  if (e.key === "ArrowRight") { e.preventDefault(); candle(); }
};

panels.forEach((panel, a) => {
  const canvas = panel.firstElementChild;
  let drag = null;
  canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); drag = { x: e.offsetX, y: e.offsetY, end: right ?? now + span * 0.08, moved: false }; };
  canvas.onpointermove = e => {
    hover = { panel: a, x: e.offsetX, y: e.offsetY };
    if (drag && (drag.moved || Math.abs(e.offsetX - drag.x) > 4)) {
      drag.moved = true;
      right = drag.end - (e.offsetX - drag.x) / (canvas.clientWidth - AXIS) * span;
      right = Math.max(-M + span * 0.5, Math.min(now + span * 0.5, right));
    }
    draw();
  };
  canvas.onpointerup = e => {
    if (drag && !drag.moved) {
      const hit = hits[a].find(h => Math.hypot(h.x - e.offsetX, h.y - e.offsetY) < 14);
      if (hit) choose(hit.id);
      else if (e.offsetX < 34 && e.offsetY < 20) {
        const big = panel.classList.contains("big");
        panels.forEach(p => p.classList.remove("big"));
        panel.classList.toggle("big", !big);
      }
    }
    drag = null;
  };
  canvas.onpointercancel = () => { drag = null; };
  canvas.onpointerleave = () => { hover = null; draw(); };
  canvas.ondblclick = () => { right = null; span = VIEWS[view].span; draw(); };
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    const plot = canvas.clientWidth - AXIS, end = right ?? now + span * 0.08;
    const at = end - span + e.offsetX / plot * span;
    const next = Math.max(VIEWS[view].tf * 15, Math.min(2 * M, span * (e.deltaY > 0 ? 1.15 : 1 / 1.15)));
    if (right !== null) right = at + (end - at) * next / span;
    span = next;
    draw();
  }, { passive: false });
  new ResizeObserver(draw).observe(panel);
});

(async () => {
  try {
    sessions = await api("/api/sessions");
    $("date").min = sessions[0]; $("date").max = sessions[sessions.length - 1];
    const wanted = new URLSearchParams(location.search).get("day");
    await open(sessions.includes(wanted) ? wanted : sessions[Math.floor(Math.random() * sessions.length)], 930);
  } catch (e) { $("status").textContent = `Could not reach the server: ${e.message}`; }
})();
