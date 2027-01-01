// H3Depth workspace: the interface of the H3Depth node. In ComfyUI's App Mode it fills the page (player and timeline,
// settings in panels beside them); on the node in the graph, and on narrow screens, the same parts stack in one column.
// It only shows and sets the node's normal widgets, so workflows, undo and the API keep working. With several videos,
// Run queues one job per video: each has its own live preview, progress and history entry.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TYPE = "H3DepthApp";
const VIDEO = /\.(mp4|mov|mkv|webm|avi|m4v|mpg|mpeg|ts|wmv|flv|m2ts)$/i;
const PICTURE = /\.(png|apng|jpe?g|jpe|jfif|webp|avif|bmp|dib|tiff?|gif|tga|jp2|j2k|jpx|jxl|psd|dds|qoi|pcx|p[pgbn]m|sgi|dpx|hei[cf]|hif|exr|hdr|pfm|rgbe)$/i;
const takes = (f) => VIDEO.test(f) || PICTURE.test(f);
const SAVE = { comfy: "ComfyUI output", video: "next to the video", other: "another folder" };
const NICE = { "24 (as trained)": "24 fps", source: "Same as video", follow: "Follows the shot", "per shot": "One value per shot",
  "never jumps": "Never jumps at cuts", low: "Low", medium: "Medium", high: "High", "very high": "Very high" };
const panels = new Set();
const runs = new Map();                      // path -> {state, stage, done, total, left_s, ...}: survives a panel rebuild
let jobs = 0;                                // counts the runs
let batch = 0;                               // counts the batches: what was queued until everything was done
const late = new Set();                      // videos that got ready while their workflow wasn't open
const active = (r) => r?.state === "queued" || r?.state === "running";
let info = null;                             // which optional model files are there
let files = [];                              // missing model files, and those being downloaded
let current = null;                          // the video being queued right now

document.head.append(Object.assign(document.createElement("link"), {
  rel: "stylesheet", href: new URL("./h3depth.css", import.meta.url).href }));

// ------------------------------------------------------------------------------------------------ small helpers
function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "class") e.className = v;
    else if (k in e && k !== "list" && k !== "role") e[k] = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat().filter((k) => k != null && k !== false));
  return e;
}
const ICONS = {
  image: "M4 4h16v16H4zM4 16l5-5 4 4 3-3 4 4M15 8.5h.01",
  film: "M4 4h16v16H4zM8 4v16M16 4v16M4 9h4M4 15h4M16 9h4M16 15h4",
  folder: "M3 6h6l2 2h10v11H3z",
  x: "M6 6l12 12M18 6L6 18",
  up: "M12 19V5M6 11l6-6 6 6",
  chevron: "M9 6l6 6-6 6",
  plus: "M12 5v14M5 12h14",
  minus: "M5 12h14",
  play: "M8 5l11 7-11 7z",
  stop: "M7 7h10v10H7z",
  pause: "M8 5v14M16 5v14",
  sound: "M4 9v6h4l5 4V5L8 9zM16.5 9a4 4 0 0 1 0 6",
  mute: "M4 9v6h4l5 4V5L8 9zM17 10l4 4M21 10l-4 4",
  check: "M5 12.5l4.5 4.5L19 7.5",
  screen: "M3 5h18v12H3zM12 17v4M8 21h8M8 14l3-6M13 14l3-6",
  full: "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
  lock: "M6 11h12v9H6zM9 11V8a3 3 0 0 1 6 0v3",
  unlock: "M6 11h12v9H6zM9 11V8a3 3 0 0 1 5.8-1",
};
function icon(name) {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "0 0 24 24");
  s.setAttribute("aria-hidden", "true");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", ICONS[name]);
  s.append(p);
  return s;
}
const base = (p) => p.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || p;
const parent = (p) => p.replace(/[\\/][^\\/]*$/, "");
const LICENCE = "https://huggingface.co/Rowan3D/H3Depth/blob/main/LICENSE";
const gb = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(b / 1e6))} MB`);
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const kind = (l) => (!l.length || !l.some((v) => v.still) ? "video" : l.every((v) => v.still) ? "picture" : "file");   // what a list holds
function clock(s) {
  s = Math.max(0, Math.round(s));
  const m = Math.floor(s / 60), r = String(s % 60).padStart(2, "0");
  return m >= 60 ? `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}:${r}` : `${m}:${r}`;
}
const tenths = (s) => {                      // 65.25 -> "1:05.25", 65 -> "1:05"
  s = Math.max(0, Math.round(s * 100) / 100);
  const m = Math.floor(s / 60), r = (s % 60).toFixed(2).replace(/\.?0+$/, "").split(".");
  return `${m >= 60 ? `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}` : m}:${r[0].padStart(2, "0")}${r[1] ? `.${r[1]}` : ""}`;
};
function seconds(t) {                        // "1:05.5" / "65.5" -> 65.5; null when it is not a time
  const p = String(t).trim().split(":");
  if (!p.length || p.length > 3 || p.some((x) => !/^\d+(\.\d*)?$|^\.\d+$/.test(x.trim()))) return null;
  return p.reduce((a, x) => a * 60 + parseFloat(x), 0);
}
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const at32 = (x) => {                        // the nearest multiple of 32, rounded as Python does (half to even)
  const r = x / 32, f = Math.floor(r);
  return Math.max(32, 32 * (r - f === 0.5 ? f + (f % 2) : Math.round(r)));
};
const sameFile = (a, b) => a.replace(/\//g, "\\").toLowerCase() === b.replace(/\//g, "\\").toLowerCase();
const RESULT = [[/_compare\.\w+$/, "Side by side"], [/_3D\w*\.\w+$/, "3D"], [/_depth\.\w+$/, "Depth"]];
const resultName = (f) => RESULT.find(([r]) => r.test(f))?.[1] || "Depth";
const eyesOf = (f) => ({ RLF: "cross-eyed", LRF: "parallel" })[/(?:^|[^a-z0-9])(RLF|LRF)(?![a-z0-9])/i.exec(f)?.[1].toUpperCase()] || null;
const title = (f) => f.replace(/\.\w+$/, "").replace(/_H3depth_\d+_3D_(RLF|LRF).*$/i, "") || f;       // the name of the video it was made from
function saved3(l) {
  const p = l.filter((x) => PICTURE.test(x.name)).length, v = l.length - p;
  return [v || !p ? plural(v, "3D video") : "", p ? plural(p, v ? "picture" : "3D picture") : ""].filter(Boolean).join(", ");
}
const EYES = { "cross-eyed": "Cross-eyed", parallel: "Parallel" };
const calm = (s) => (s < 60 ? Math.max(5, Math.round(s / 5) * 5) : s < 600 ? Math.round(s / 10) * 10 : Math.round(s / 60) * 60);   // an estimate, not a stopwatch
function span(s) {                           // a length in words: no guessing whether 5:12 is minutes or hours
  s = Math.max(0, Math.round(s));
  const m = Math.floor(s / 60), H = Math.floor(m / 60), d = Math.floor(H / 24), two = (a, b) => [a, b].filter(Boolean).join(" ");
  return d ? two(plural(d, "day"), H % 24 && `${H % 24} h`) : H ? two(`${H} h`, m % 60 && `${m % 60} min`) : m ? two(`${m} min`, m < 10 && s % 60 && `${s % 60} s`) : `${s} s`;
}
const lasted = (s) => (s < 86400 ? clock(s) : span(s));
function until(s) {                          // when that is, with the day unless it is today
  const d = new Date(Date.now() + s * 1000), day = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate());
  const n = Math.round((day(d) - day(new Date())) / 864e5), t = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return n < 1 ? t : n === 1 ? `tomorrow, ${t}` : `${d.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" })}, ${t}`;
}
const took = (s) => (s < 9.95 ? `${s.toFixed(1)} s` : s < 60 ? `${Math.round(s)} s` : clock(s));
function live(r) {                           // a run right now: the server's last word plus the time since
  const dt = r.state === "running" ? (performance.now() - r.at) / 1000 : 0, el = (r.elapsed_s || 0) + dt;
  const left = r.left_s == null ? null : Math.max(1, r.left_s - dt);
  const share = left == null ? 0 : Math.min(0.99, el / (el + left));
  if (share > (r.best || 0) || r.best - share > 0.08) r.best = share;                                  // no small steps back
  return { el, left, share: r.best || 0 };
}
const about = (s) => (s < 50 ? "less than a minute left" : `${s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`} left`);
async function call(path, body, method) {
  const r = await api.fetchApi(`/h3depth/${path}`, body === undefined ? {} :
    { method: method || "POST", ...(method ? { body } : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }) });
  const j = await r.json().catch(() => ({ error: `ComfyUI answered ${r.status}` }));
  if (!r.ok || j.error) throw new Error(j.error || `ComfyUI answered ${r.status}`);
  return j;
}
function recent(add) {
  let l = [];
  try { l = JSON.parse(localStorage.getItem("h3depth.recent") || "[]"); } catch { /* start again */ }
  if (add) {
    l = [add, ...l.filter((p) => p !== add)].slice(0, 10);
    try { localStorage.setItem("h3depth.recent", JSON.stringify(l)); } catch { /* private window */ }
  }
  return l;
}

// ------------------------------------------------------------------------------------------------ folder browser
const WINDOW = "Pick the folder in the window that just opened. It may be behind this one.";
async function allow(ask) {                  // opens the system's folder window -> the folder picked there, or null
  const { folder } = await call("allow", ask);
  if (folder) for (const p of [...panels]) if (p.videos.some((v) => v.blocked)) await p.reopen();
  return folder;
}
// mode "videos": resolves to a list of files / folders to add; mode "folder": to one folder
function browse(mode, start, heading) {
  return new Promise((resolve) => {
    let at = null, load = 0;
    const picked = new Set();
    const path = h("input", { type: "text", spellcheck: false, "aria-label": "Folder path",
      onkeydown: (e) => { if (e.key === "Enter") { e.preventDefault(); go(path.value); } } });
    const places = h("nav", { "aria-label": "Places" });
    const more = h("button", { type: "button", class: "h3d-main", title: "H3Depth only reads and saves in folders you allow", onclick: async () => {
      more.disabled = true;
      note.textContent = WINDOW;
      try { const f = await allow({ start: at?.path || "" }); note.textContent = ""; if (f) await go(f); } catch (e) { note.textContent = e.message; }
      more.disabled = false;
    } }, "Allow a folder");
    const list = h("div", { class: "h3d-files" });
    const note = h("p", { class: "h3d-hint" });
    const up = h("button", { type: "button", class: "h3d-icon", title: "Up one folder", onclick: () => go(at.parent) }, icon("up"));
    const whole = h("button", { type: "button", onclick: () => close([at.path]) });
    const some = h("button", { type: "button", onclick: () => close([...picked]) });
    const dlg = h("dialog", { class: "h3d h3d-dialog", oncancel: () => close(null), onkeydown: (e) => e.stopPropagation() },
      h("header", {}, h("h2", {}, heading || (mode === "folder" ? "Choose where to save" : "Add videos or pictures")),
        h("button", { type: "button", class: "h3d-icon", title: "Close", onclick: () => close(null) }, icon("x"))),
      h("div", { class: "h3d-path" }, up, path),
      h("div", { class: "h3d-browse" }, places, list),
      h("footer", {}, note, whole, mode === "folder" ? null : some));
    function close(v) {
      if (v && at) recent(at.path);
      dlg.remove();
      resolve(v);
    }
    function buttons() {
      const only = at ? at.videos.filter((v) => !v.still) : [], n = at ? only.length || at.videos.length : 0;     // a folder's videos, else its pictures
      if (mode === "folder") {
        whole.className = "h3d-main";
        whole.textContent = heading ? "Show this folder" : "Save here";
        whole.disabled = !at;
        return;
      }
      whole.textContent = n ? `Add this folder (${n})` : "Add this folder";
      whole.disabled = !n;
      some.textContent = picked.size ? `Add ${plural(picked.size, kind(at.videos.filter((v) => picked.has(v.path))))}` : "Add selected";
      some.disabled = !picked.size;
      some.classList.toggle("h3d-main", !!picked.size);
      whole.classList.toggle("h3d-main", !!n && !picked.size);
    }
    async function go(p) {
      const id = ++load;
      note.textContent = "";
      try {
        const r = await call(`browse?path=${encodeURIComponent(p || "")}`);
        if (id !== load) return;
        at = r;
      } catch (e) {
        if (id === load) note.textContent = e.message;
        return;
      }
      picked.clear();
      path.value = at.path;
      up.disabled = !at.parent;
      places.replaceChildren(more, ...at.places.map((q) => h("div", { class: "h3d-place" }, h("button", { type: "button", title: q.path,
        "aria-current": q.path === at.path ? "true" : null, onclick: () => go(q.path) }, q.name),
      q.mine ? h("button", { type: "button", class: "h3d-icon", title: `Don't allow ${q.path} any more`, onclick: async () => {
        try { await call("forget", { path: q.path }); for (const p of [...panels]) if (p.videos.length) await p.reopen(); await go(""); } catch (e) { note.textContent = e.message; }
      } }, icon("x")) : null)));
      list.replaceChildren(
        ...at.folders.map((f) => h("button", { type: "button", class: "h3d-file", onclick: () => go(f.path) },
          icon("folder"), h("span", {}, f.name), icon("chevron"))),
        ...at.videos.map((v) => mode === "folder" ? h("div", { class: "h3d-file h3d-dim" }, icon(v.still ? "image" : "film"), h("span", {}, v.name)) :
          h("label", { class: "h3d-file" }, h("input", { type: "checkbox",
            onchange: (e) => { e.target.checked ? picked.add(v.path) : picked.delete(v.path); buttons(); } }),
          h("span", {}, v.name), h("small", {}, `${(v.size / 1048576).toFixed(v.size < 1e7 ? 1 : 0)} MB`))));
      if (!list.childElementCount) list.append(h("p", { class: "h3d-hint" }, "No folders, videos or pictures here."));
      list.scrollTop = 0;
      buttons();
    }
    document.body.append(dlg);
    dlg.showModal();
    buttons();
    go(start || recent()[0]).then(() => at || go(""));
  });
}

// ------------------------------------------------------------------------------------------------ dropped files
function readDrop(dt) {                      // must run inside the drop event: the browser empties it afterwards
  return [...dt.items].filter((i) => i.kind === "file").map((i) => ({ entry: i.webkitGetAsEntry?.(), file: i.getAsFile() }))
    .filter((d) => d.entry?.isDirectory || (d.file && takes(d.file.name)));
}
async function children(dir) {
  const rd = dir.createReader(), out = [];
  for (;;) {
    const part = await new Promise((ok, no) => rd.readEntries(ok, no));
    if (!part.length) break;
    out.push(...part.filter((e) => e.isFile && takes(e.name)));
  }
  if (out.some((e) => VIDEO.test(e.name))) out.splice(0, Infinity, ...out.filter((e) => VIDEO.test(e.name)));      // as on the server
  return Promise.all(out.map((e) => new Promise((ok, no) => e.file(ok, no))));
}

// ------------------------------------------------------------------------------------------------ the workspace
class Host extends HTMLElement {             // ComfyUI moves this about (graph, App Mode, builder); the workspace follows
  connectedCallback() { queueMicrotask(() => this.panel?.place()); }
  disconnectedCallback() { queueMicrotask(() => this.panel?.place()); }
}
if (!customElements.get("h3depth-host")) customElements.define("h3depth-host", Host);

const BUDGET = 1280 * 736 * 124;             // the largest job known to fit a 16 GB card, in pixels x frames

class Panel {
  constructor(node) {
    this.node = node;
    this.videos = [];
    this.errors = [];
    this.missing = null;                     // dropped files that were not found on disk
    this.busy = "";
    this.syncs = [];
    this.ticket = 0;
    this.sel = null;                         // the video in the player
    this.tab = "source";                     // what the player shows: source, live, saved, or the number of a result
    this.saved = null;                       // the video picked in the Saved tab
    this.follow = true;                      // go along with the batch until the user picks something
    this.rows = new Map();
    this.el = document.createElement("h3depth-host");
    this.el.panel = this;
    this.ui = h("div", { class: "h3d h3d-ui", onkeydown: (e) => this.key(e) });
    this.build();
    this.el.append(this.ui);
    panels.add(this);
  }

  // ---- where it is shown
  place() {
    const list = this.el.closest("[data-testid='linear-widgets']");
    const column = list && document.querySelector("[data-testid='linear-workspace-column']");
    const centre = column?.querySelector("[data-testid='linear-center-panel']");
    const side = centre && this.el.closest("[data-testid='linear-right-panel'], [data-testid='linear-left-panel']");
    if (side && centre.parentElement) {
      const group = centre.parentElement;
      if (!this.page) this.page = h("div", { class: "h3d-page" });
      if (this.page.parentElement !== group) {
        group.style.position = "relative";
        group.append(this.page);
        this.page.append(this.ui);
        this.watch?.disconnect();
        this.watch = new ResizeObserver(() => this.fit());
        for (const e of [group, centre, side]) this.watch.observe(e);
      }
      this.parts = [group, centre, side];
      this.fit();
    } else {
      this.watch?.disconnect();
      if (this.ui.parentElement !== this.el) this.el.append(this.ui);
      this.page?.remove();
      this.parts = null;
    }
    const full = !!this.parts;
    if (full !== this.full) {
      this.full = full;
      this.ui.classList.toggle("h3d-full", full);
      this.render();
    }
  }
  fit() {                                    // over the middle and ComfyUI's own app column, beside any open sidebar
    if (!this.parts) return;
    const [g, a, b] = this.parts.map((e) => e.getBoundingClientRect()), left = Math.min(a.left, b.left);
    this.page.style.left = `${left - g.left}px`;
    this.page.style.width = `${Math.max(a.right, b.right) - left}px`;
  }
  get shown() { return this.ui.isConnected; }

  // ---- the node's widgets
  w(name) { return this.node.widgets.find((x) => x.name === name); }
  get(name) { return this.w(name)?.value; }
  set(name, v) { this.setAll({ [name]: v }); }
  setAll(values) {
    let changed = false;
    for (const [name, v] of Object.entries(values)) {
      const w = this.w(name);
      if (!w || w.value === v) continue;
      w.value = v;
      w.callback?.(v, app.canvas, this.node);
      changed = true;
    }
    if (changed) {
      app.graph?.setDirtyCanvas?.(true, true);
      app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.();
    }
    this.sync();
  }

  // ---- controls
  segment(name, choices, label) {
    const box = h("div", { class: "h3d-seg", role: "radiogroup", "aria-label": label });
    let shown = null;
    this.syncs.push(() => {
      const v = this.get(name), all = choices.some((c) => c[0] === v) ? choices : [...choices, [v, String(v)]];
      const sign = JSON.stringify(all);
      if (sign !== shown) {
        shown = sign;
        box.replaceChildren(...all.map(([value, text]) => h("button", { type: "button", role: "radio",
          onclick: () => this.set(name, value) }, text)));
      }
      [...box.children].forEach((b, i) => {
        b.setAttribute("aria-checked", String(all[i][0] === v));
        b.tabIndex = all[i][0] === v ? 0 : -1;
      });
    });
    box.addEventListener("keydown", (e) => {
      const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!d) return;
      e.preventDefault();
      const b = [...box.children], t = b[(b.indexOf(document.activeElement) + d + b.length) % b.length];
      t.click();
      t.focus();
    });
    return box;
  }
  toggle(name, title, hint) {
    const i = h("input", { type: "checkbox", role: "switch", onchange: () => this.set(name, i.checked) });
    const small = h("small", {}, hint || "");
    this.syncs.push(() => { i.checked = !!this.get(name); });
    const row = h("label", { class: "h3d-toggle" }, h("span", {}, title, small), i);
    row.hint = small;
    row.input = i;
    return row;
  }
  // a number with - and + that always land on the next valid value (Up / Down keys too; typed values snap to the nearest)
  stepper({ get, set, step = 1, min = 0, max = 1e9, label }) {
    const round = (v) => +clamp(min + Math.round((v - min) / step) * step, min, max).toFixed(4);
    const show = () => { i.value = String(get()); };
    const go = (d) => {
      const v = +get(), on = Math.abs(round(v) - v) < 1e-6;           // from a value off the grid: to the next one that way
      const next = on ? v + d * step : min + (d > 0 ? Math.ceil((v - min) / step) : Math.floor((v - min) / step)) * step;
      set(round(next));
      show();
    };
    const i = h("input", { type: "text", inputMode: "decimal", "aria-label": label, spellcheck: false, onchange: () => {
      const v = parseFloat(i.value.replace(",", "."));
      if (Number.isFinite(v)) set(round(v));
      show();
    }, onkeydown: (e) => {
      const d = { ArrowUp: 1, ArrowDown: -1 }[e.key];
      if (d) { e.preventDefault(); go(d); }
      if (e.key === "Enter") i.blur();
    } });
    const hold = (d) => (e) => {             // held down it keeps going
      if (e.button) return;
      e.preventDefault();
      go(d);
      let t = setTimeout(function again() { go(d); t = setTimeout(again, 70); }, 420);
      const stop = () => { clearTimeout(t); removeEventListener("pointerup", stop); removeEventListener("pointercancel", stop); };
      addEventListener("pointerup", stop);
      addEventListener("pointercancel", stop);
    };
    const btn = (d, name, text) => h("button", { type: "button", tabIndex: -1, "aria-label": `${text} ${label}`, onpointerdown: hold(d) }, icon(name));
    const box = h("div", { class: "h3d-step" }, btn(-1, "minus", "Lower"), i, btn(1, "plus", "Raise"));
    this.syncs.push(() => { if (document.activeElement !== i) show(); });
    box.input = i;
    return box;
  }
  number(name, title, hint, step) {
    const o = this.w(name).options, isInt = o.precision === 0;
    const s = step || o.step2 || (o.step ? o.step / 10 : isInt ? 1 : 0.1);
    return h("div", { class: "h3d-field" }, h("span", {}, title, hint && h("small", {}, hint)),
      this.stepper({ get: () => this.get(name), set: (v) => this.set(name, v), step: s, min: o.min ?? 0, max: o.max ?? 1e9, label: title }));
  }
  choice(name, title, hint) {
    const w = this.w(name), c = h("select", { "aria-label": title, onchange: () => this.set(name, c.value) });
    this.syncs.push(() => {
      const v = this.get(name), l = typeof w.options.values === "function" ? w.options.values() : [...w.options.values];
      if (v !== undefined && !l.includes(v)) l.push(v);
      c.replaceChildren(...l.map((x) => h("option", { value: x, selected: x === v },
        NICE[x] || (/^\d+ latents \((.*)\)$/.exec(x)?.[1]) || base(String(x)))));
      c.title = String(v);
    });
    return h("label", { class: "h3d-field" }, h("span", {}, title, hint && h("small", {}, hint)), c);
  }
  slider(name, title, fmt, ends) {
    const o = this.w(name).options, out = h("output", {});
    const r = h("input", { type: "range", "aria-label": title, oninput: () => { out.textContent = fmt(+r.value); },
      onchange: () => this.set(name, +r.value) });
    r.min = o.min; r.max = name === "strength" ? 15 : o.max; r.step = o.step2 || (o.step ? o.step / 10 : 0.01);
    this.syncs.push(() => {
      const v = this.get(name);
      r.max = Math.max(+r.max, v);
      r.value = v;
      out.textContent = fmt(v);
    });
    const name1 = h("span", {}, title), ends1 = ends && ends.map((e) => h("span", {}, e));
    const box = h("div", { class: "h3d-slider" }, h("div", {}, name1, out), r, ends && h("div", { class: "h3d-ends" }, ends1));
    box.say = (t, e) => { name1.textContent = t; r.setAttribute("aria-label", t); e?.forEach((x, i) => { ends1[i].textContent = x; }); };
    return box;
  }
  text(name, title, placeholder) {
    const i = h("input", { type: "text", spellcheck: false, placeholder: placeholder || "", "aria-label": title,
      onchange: () => this.set(name, i.value.trim() || (name === "output_folder" ? "H3_depth" : "")) });
    this.syncs.push(() => { if (document.activeElement !== i) i.value = this.get(name) ?? ""; });
    return i;
  }

  // ---- the resolution: the node keeps a longest side (the video's own shape) or, unlocked, an exact width and height
  // a picture is worked on as the shortest clip there is, whatever "Frames at once" says
  frames1() { return this.current?.still ? 22 : this.get("window_frames"); }
  shape() { const v = this.current || this.videos.find((x) => x.width); return v?.width ? [v.width, v.height] : [16, 9]; }
  get cap() { return this.get("max_side") ? Math.max(256, this.get("max_side")) : Infinity; }     // the size limit
  sizeOf(w, h) {
    const W = this.get("width"), H = this.get("height"), c = this.cap;
    if (W && H) { const s = Math.min(1, c / Math.max(W, H)); return s < 1 ? [at32(W * s), at32(H * s)] : [W, H]; }
    const s = Math.min(this.get("long_side"), c) / Math.max(w, h);
    return [at32(w * s), at32(h * s)];
  }
  size3(w, h) {                              // of one eye in the 3D video
    const L = Math.min(this.get("stereo_long_side") || Infinity, this.cap), s = Math.min(1, L / Math.max(w, h)), even = (x) => 2 * Math.round(x / 2);
    return s < 1 ? [even(w * s), even(h * s)] : [w - (w % 2), h - (h % 2)];
  }
  setSide(k, v) {                            // k: 0 width, 1 height
    const [w, h] = this.shape(), now = this.sizeOf(w, h), o = this.w("long_side").options;
    if (this.get("width") && this.get("height")) return this.set(k ? "height" : "width", Math.min(v, this.cap));
    let long = at32(v * Math.max(w, h) / (k ? h : w));
    for (let n = 0; n < 4 && v !== now[k]; n++) {                      // rounding must not swallow a step
      const got = at32((k ? h : w) * long / Math.max(w, h));
      if (v > now[k] ? got > now[k] : got < now[k]) break;
      long += v > now[k] ? 32 : -32;
    }
    this.set("long_side", clamp(long, o.min, Math.min(o.max, this.cap)));
  }

  build() {
    const card = (title, ...kids) => h("section", { class: "h3d-card" }, h("h3", {}, title), ...kids);
    const max = this.w("long_side").options.max;

    // resolution
    const side = (k, label) => this.stepper({ get: () => this.sizeOf(...this.shape())[k], set: (v) => this.setSide(k, v), step: 32,
      min: 32, max, label });
    this.lock = h("button", { type: "button", class: "h3d-icon", onclick: () => {
      const free = this.get("width") && this.get("height"), [w, h] = this.sizeOf(...this.shape());
      this.setAll(free ? { width: 0, height: 0, long_side: clamp(Math.max(w, h), this.w("long_side").options.min, max) } : { width: w, height: h });
    } });
    const presets = h("div", { class: "h3d-chips" }, [512, 768, 1024, 1280].map((L) => h("button", { type: "button",
      onclick: () => this.setAll({ width: 0, height: 0, long_side: L }) }, String(L))),
      h("button", { type: "button", title: "The video's own size", onclick: () => this.setAll({ width: 0, height: 0,
        long_side: clamp(at32(Math.max(...this.shape())), this.w("long_side").options.min, max) }) }, "Same as video"));
    this.presets = presets;
    this.sizeNote = h("small", { class: "h3d-hint" });
    this.x2 = this.toggle("depth_2x", "2x resolution", "");
    this.memory = h("div", { class: "h3d-memory" });
    const resolution = card("Resolution",
      h("div", { class: "h3d-size" }, h("label", {}, "Width", side(0, "width")), this.lock, h("label", {}, "Height", side(1, "height"))),
      presets, this.sizeNote, h("div", { class: "h3d-limit" }, h("span", {}, "Size limit", h("small", {}, "Longest side of the video, for depth and 3D")),
        this.segment("max_side", [[0, "Off"], [1280, "1280"], [1920, "1920"], [2560, "2560"], [3840, "3840"]], "Size limit"),
        this.limitNote = h("small", { class: "h3d-hint" })), this.x2, this.memory);

    // motion, long videos
    this.motion = h("small", { class: "h3d-hint" });
    this.sensitivity = this.number("auto_sensitivity", "Sensitivity", "Higher = sharper, slower", 0.25);
    const motion = card("Fast motion", this.segment("motion_detail", [["auto", "Auto"], ["normal", "Normal"], ["high", "High"],
      ["max", "Max"]], "Fast motion detail"), this.motion, this.sensitivity);
    this.framesHint = h("small", {});
    const frames = this.number("window_frames", "Frames at once", "", 17);
    frames.firstChild.append(this.framesHint);
    const long = card("Long videos", frames, this.choice("context", "Overlap", "Shared by two parts. More = steadier"),
      this.number("handover", "Blend at joins", "Frames, for a softer change"), this.number("seed", "Seed", "Another number, a slightly different result"));

    // saving
    const files = card("Files to save", h("div", { class: "h3d-pairs" },
      this.toggle("save_compare", "Side by side", "With the video, .mp4"), this.toggle("save_depth", "16-bit depth", "Lossless, .mkv"),
      this.toggle("save_preview", "Depth video", "8-bit, .mp4"), this.toggle("save_png", "PNG frames", "16-bit")),
      h("p", { class: "h3d-hint" }, "Pictures are saved as .png. The model is made for video, so their quality varies."),
      this.choice("frame_rate", "Frame rate", "24 fps is quicker for 50 or 60 fps videos"),
      h("div", { class: "h3d-pairs" }, this.toggle("audio", "Keep the sound"), this.toggle("invert", "Invert depth", "Near = dark")));
    this.dest = h("small", { class: "h3d-hint h3d-dest" });
    this.outFolder = h("label", { class: "h3d-field" }, h("span", {}, "Folder"), this.text("output_folder", "Folder inside ComfyUI's output"));
    this.custom = h("div", { class: "h3d-path" }, this.text("custom_folder", "Folder to save in", "D:\\Depth"),
      h("button", { type: "button", onclick: async () => {
        const r = await browse("folder", this.get("custom_folder") || this.videos[0]?.folder);
        if (r) this.set("custom_folder", r[0]);
      } }, "Browse"));
    this.letOut = h("button", { type: "button", class: "h3d-main", hidden: true, onclick: async () => {
      const dir = this.get("custom_folder"), got = await this.letIn({ start: dir });
      this.asked = null;
      if (got && !(await call(`allowed?path=${encodeURIComponent(dir)}`).catch(() => ({}))).ok) this.set("custom_folder", got);
      this.sync();
    } }, "Allow this folder");
    const where = card("Save in", this.segment("save_to", [[SAVE.comfy, "ComfyUI"], [SAVE.video, "Next to video"],
      [SAVE.other, "Other folder"]], "Save in"), this.outFolder, this.custom, this.dest, this.letOut);

    // 3D
    this.stereoHint = h("small", { class: "h3d-hint" });
    this.stereo = h("div", { class: "h3d-sub" },
      this.segment("stereo_layout", [["cross-eyed", "Cross-eyed"], ["parallel", "Parallel"]], "3D layout"),
      this.toggle("auto_strength", "Auto strength", "Wide shots less, close-ups more"),
      this.strength = this.slider("strength", "Strength", (v) => (+v).toFixed(1) + (this.get("auto_strength") ? "" : "%")),
      this.limits = h("div", { class: "h3d-size h3d-two" }, h("label", {}, "Wide shots", this.stepper({ get: () => this.get("strength_min"),
        set: (v) => this.set("strength_min", v), step: 0.5, max: 30, label: "strength of wide shots" })),
      h("label", {}, "Close-ups", this.stepper({ get: () => this.get("strength_max"), set: (v) => this.set("strength_max", v), step: 0.5,
        max: 30, label: "strength of close-ups" }))),
      this.toggle("auto_convergence", "Auto convergence", "Finds the subject, puts it on the screen"),
      this.converge = this.slider("convergence", "What sits on the screen", (v) => (+v).toFixed(2), ["Far things", "Near things"]),
      this.guard = this.toggle("edge_guard", "Protect the sides", "Nothing cut off there comes out"),
      this.autoMode = this.choice("auto_mode", "Over time", "How the 3D changes in a shot"),
      this.autoCalm = this.choice("auto_stability", "Steadiness", "Higher = calmer, slower to react"));
    const three = this.number("stereo_long_side", "3D video size", "", 32);
    three.firstChild.append(this.hint3 = h("small", {}));
    this.edges = card("Edges and size", this.number("smoothing", "Depth smoothing", "Softens rough edges in the 3D. 0 = off"),
      this.number("edge_fix", "Edge fix", "Keeps an object's soft outline with it. 0 = off"),
      this.number("grow_near", "Grow near objects", "Widens things in front by this many pixels"), three,
      this.number("inpaint_size", "Inpaint size", "Detail when filling gaps. Higher = slower"),
      this.number("crf", "Quality (CRF)", "Lower = better, bigger files"));
    const stereo = card("3D video", this.segment("stereo", [["off", "Off"], ["stretched", "Stretched"], ["inpainted", "Inpainted"]], "3D video"),
      this.stereoHint, this.stereo);
    this.marks = h("div", { class: "h3d-pairs" }, this.toggle("show_strength", "Strength"), this.toggle("show_convergence", "Convergence"),
      this.toggle("show_focus", "Focus area", "Tinted red"));
    this.marksHint = h("small", { class: "h3d-hint" });
    const debug = card("Debug, drawn on the videos", this.marks, this.toggle("debug_overlay", "Frames per latent", "With a timeline of the parts"),
      this.marksHint);
    const models = card("Model files", this.choice("unet_name", "MiniMax H3"), this.choice("lora_name", "Depth LoRA"),
      this.choice("depth_head", "Depth head"), this.choice("vae_name", "Video VAE"), this.choice("inpaint_model", "3D inpaint"),
      this.toggle("fast_decoder", "Fast decoder", "Runs the video VAE in INT8"));

    // a tab holds two columns of panels, one when there is little room
    models.classList.add("h3d-stack");
    const groups = { Depth: [[resolution, motion, long], [files, where]], "3D": [[stereo], [this.edges, debug]], Models: [[models]], Progress: this.buildProgress(card), Saved: [[this.buildSaved()]] };
    const tabs = h("div", { class: "h3d-tabs", role: "tablist" }, Object.keys(groups).map((g) => h("button", { type: "button", role: "tab",
      onclick: () => pick(g) }, g)));
    this.progressTab = tabs.children[Object.keys(groups).indexOf("Progress")];
    const box = Object.fromEntries(Object.entries(groups).map(([g, c]) => [g, h("div", { class: "h3d-group" }, c.map((k) => h("div", { class: "h3d-col" }, k)))]));
    const pick = (g) => {
      for (const [k, e] of Object.entries(box)) e.classList.toggle("h3d-on", k === g);
      for (const b of tabs.children) b.setAttribute("aria-selected", String(b === tabs.children[Object.keys(box).indexOf(g)]));
      this.group = g;
      this.drawProgress();
      if (g === "Saved") this.findSaved();
      if (g === "Progress") watch();
    };
    this.pickTab = pick;
    pick("Depth");
    const settings = h("aside", { class: "h3d-settings" }, tabs, Object.values(box));

    // the player
    this.video = h("video", { playsInline: true, preload: "auto",
      onerror: () => this.fallback(), onloadedmetadata: () => {
        if (!this.video.videoWidth) return this.fallback();            // sound only: the picture's format is unknown to the browser
        this.stageNote(""); this.video.currentTime = this.range()[0]; this.tick(); },
      ontimeupdate: () => this.loop(), onplay: () => this.playing(), onpause: () => this.playing(), onclick: () => this.play() });
    this.buildPlayer();
    for (const v of [this.video, this.result]) for (const e of ["loadeddata", "play", "pause", "seeked", "emptied"]) v.addEventListener(e, () => this.tellMonitor());
    this.live = h("img", { alt: "Live preview" });
    this.note = h("p", { class: "h3d-stage-note", role: "status", hidden: true });
    this.views = h("div", { class: "h3d-views", role: "tablist" });
    this.empty = h("div", { class: "h3d-empty" });
    this.screen = h("div", { class: "h3d-screen" }, this.video, this.player, this.live, this.empty, this.note);
    this.buildTimeline();

    // the videos and the run bar
    this.messages = h("div", { class: "h3d-messages" });
    this.need = h("div", { class: "h3d-need" });
    this.listHead = h("header", {});
    this.list = h("ul", { class: "h3d-list" });
    this.bar = h("div", { class: "h3d-bar" });
    this.ui.append(this.bar, h("div", { class: "h3d-main-area" },
      h("div", { class: "h3d-stage" }, this.need, this.views, this.screen, this.timeline, this.messages,
        h("div", { class: "h3d-videos" }, this.listHead, this.list)), settings));
  }

  // ---- the player and its timeline
  get current() { return this.videos.find((v) => v.path === this.sel); }
  range(v = this.current) {                  // [start, end] in seconds
    const d = v?.duration || 0, r = v?.range || this.common();
    if (!r || v?.still) return [0, d];
    const e = clamp(r[1] ?? d, 0, d || Infinity), s = clamp(r[0], 0, Math.max(0, e - 0.1));
    return [s, e];
  }
  common() {                                 // times set on the node itself (older workflows, the API)
    const s = seconds(this.get("start_time")) || 0, e = seconds(this.get("end_time"));
    return s || e ? [s, e || null] : null;
  }
  whole(v = this.current) { const [s, e] = this.range(v); return !v || (s < 0.005 && e > (v.duration || 0) - 0.005); }
  setRange(s, e, done) {
    const v = this.current, d = v?.duration;
    if (!d) return;
    const gap = Math.min(0.25, d);
    s = clamp(s, 0, d - gap);
    e = clamp(e, s + gap, d);
    v.range = [Math.round(s * 100) / 100, e > d - 0.005 ? null : Math.round(e * 100) / 100];
    if (done) this.commit();
    this.tick();
  }
  buildTimeline() {
    const time = (k, label) => {
      const i = h("input", { type: "text", spellcheck: false, "aria-label": label, onchange: () => {
        const r = this.range(), t = seconds(i.value);
        if (t != null) { r[k] = t; this.setRange(k ? Math.min(r[0], t - 0.25) : t, k ? t : Math.max(r[1], t + 0.25), true); this.seek(t); }
        this.tick(true);
      }, onkeydown: (e) => { if (e.key === "Enter") i.blur(); } });
      return i;
    };
    const handle = (k, label) => {
      const b = h("button", { type: "button", class: `h3d-handle h3d-handle-${k ? "end" : "start"}`, role: "slider", "aria-label": label,
        onkeydown: (e) => {
          const d = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: -1, ArrowUp: 1 }[e.key];
          if (!d) return;
          e.preventDefault();
          e.stopPropagation();
          const r = this.range();
          r[k] += d * (e.shiftKey ? 1 : 1 / (this.current?.fps || 24));
          this.setRange(k ? r[0] : Math.min(r[0], r[1] - 0.25), k ? Math.max(r[1], r[0] + 0.25) : r[1], true);
          this.seek(this.range()[k]);
        }, onpointerdown: (e) => {
          e.preventDefault();
          e.stopPropagation();
          b.focus();
          this.drag(e, (t) => {
            const r = this.range();
            this.setRange(k ? r[0] : Math.min(t, r[1] - 0.25), k ? Math.max(t, r[0] + 0.25) : r[1]);
            this.seek(this.range()[k]);
          }, () => this.commit());
        } });
      return b;
    };
    this.playBtn = h("button", { type: "button", class: "h3d-icon h3d-play", onclick: () => this.play() });
    const sound = this.soundOf(this.video);
    this.clock = h("output", {});
    this.film = h("div", { class: "h3d-film" });
    this.before = h("i", { class: "h3d-shade" });
    this.after = h("i", { class: "h3d-shade" });
    this.pick1 = h("i", { class: "h3d-picked" });
    this.head1 = h("i", { class: "h3d-head1" });
    this.handles = [handle(0, "Start of the part to use"), handle(1, "End of the part to use")];
    this.track = h("div", { class: "h3d-track", onpointerdown: (e) => { if (!e.button) this.drag(e, (t) => this.seek(t)); } },
      this.film, this.before, this.after, this.pick1, this.head1, ...this.handles);
    this.times = [time(0, "Start time"), time(1, "End time")];
    this.wholeBox = h("input", { type: "checkbox", role: "switch", onchange: () => {
      const v = this.current;
      if (!v) return;
      if (this.wholeBox.checked) { v.lastRange = this.range(); v.range = [0, null]; } else {
        const d = v.duration || 0, r = v.lastRange;                    // back to the last cut, or a first one to adjust
        v.range = r && !(r[0] < 0.005 && r[1] > d - 0.005) ? r : [Math.round(d * 25) / 100, Math.round(d * 75) / 100];
      }
      this.commit();
      this.tick(true);
      this.seek(this.range()[0]);
    } });
    this.partNote = h("span", { class: "h3d-hint" });
    this.toAll = h("button", { type: "button", class: "h3d-quiet", title: "Use the same start and end for every video", onclick: () => {
      const r = this.whole() ? [0, null] : this.current.range || this.common();
      for (const v of this.videos) if (!v.still) v.range = [r[0] < (v.duration || Infinity) - 0.25 ? r[0] : 0, r[1] && r[1] < v.duration ? r[1] : null];
      this.commit();
    } }, "Use on all videos");
    const mark = (k, text) => h("button", { type: "button", title: `Set the ${k ? "end" : "start"} to where the player is`, onclick: () => {
      const t = this.video.currentTime, r = this.range();
      this.setRange(k ? Math.min(r[0], t - 0.25) : t, k ? t : Math.max(r[1], t + 0.25), true);
      this.tick(true);
    } }, text);
    this.timeline = h("div", { class: "h3d-timeline" }, h("div", { class: "h3d-line" }, this.playBtn, sound, this.clock, h("span", { class: "h3d-gap" }),
      this.partNote, h("label", { class: "h3d-toggle h3d-whole" }, h("span", {}, "Whole video"), this.wholeBox)), this.track,
      h("div", { class: "h3d-line h3d-cut" }, h("div", { class: "h3d-line" }, h("label", {}, "Start", this.times[0]), mark(0, "Start here")), this.toAll,
        h("div", { class: "h3d-line" }, mark(1, "End here"), h("label", {}, "End", this.times[1]))));
  }
  soundOf(v) {                               // sound on / off and the volume, which both players share
    let was = null;
    const btn = h("button", { type: "button", class: "h3d-icon", onclick: () => {
      if (v.muted || !v.volume) { v.muted = false; if (!v.volume) this.loud(0.5); } else v.muted = true;
    } });
    const bar = h("input", { type: "range", min: 0, max: 1, step: 0.01, class: "h3d-volume", "aria-label": "Volume", oninput: () => { v.muted = false; this.loud(+bar.value); } });
    const show = () => {
      const off = v.muted || !v.volume;
      bar.value = off ? 0 : v.volume;
      bar.title = `Volume ${Math.round(bar.value * 100)}%`;
      if (off !== was) { was = off; btn.replaceChildren(icon(off ? "mute" : "sound")); btn.title = off ? "Sound on" : "Sound off"; }
    };
    v.addEventListener("volumechange", show);
    try { v.volume = clamp(parseFloat(localStorage.getItem("h3depth.volume") ?? 1) || 0, 0, 1); } catch { /* private window */ }
    show();
    return h("div", { class: "h3d-sound" }, btn, bar);
  }
  loud(x) {
    for (const v of [this.video, this.result]) v.volume = x;
    try { localStorage.setItem("h3depth.volume", x); } catch { /* private window */ }
  }
  drag(e, move, end) {
    const box = this.track.getBoundingClientRect(), d = this.current?.duration || 0;
    const at = (ev) => move(clamp((ev.clientX - box.left) / box.width, 0, 1) * d);
    if (this.tab !== "source") this.show("source");
    this.video.pause();
    const stop = () => { removeEventListener("pointermove", at); removeEventListener("pointerup", stop); removeEventListener("pointercancel", stop); end?.(); };
    addEventListener("pointermove", at);
    addEventListener("pointerup", stop);
    addEventListener("pointercancel", stop);
    at(e);
  }
  seek(t) {
    if (this.video.readyState) this.video.currentTime = clamp(t, 0, Math.max(0, (this.video.duration || 0) - 0.01));
    this.wanted = t;
    this.tick();
  }
  play() {
    if (this.tab !== "source") this.show("source");
    if (this.current?.still) return;
    if (!this.video.paused) return this.video.pause();
    const [s, e] = this.range(), t = this.video.currentTime;
    if (t < s - 0.05 || t >= e - 0.08) this.video.currentTime = s;
    this.video.play().catch(() => {});
  }
  loop() {                                   // playing stays inside the chosen part
    const [s, e] = this.range();
    if (!this.video.paused && this.video.currentTime >= e - 0.02) this.video.currentTime = s;
    this.tick();
  }
  playing() {
    const p = !this.video.paused;
    this.playBtn.replaceChildren(icon(p ? "pause" : "play"));
    this.playBtn.title = p ? "Pause" : "Play";
    cancelAnimationFrame(this.raf);
    if (p) {
      const step = () => { this.loop(); this.raf = requestAnimationFrame(step); };
      step();
    }
  }
  tick(force) {                              // positions and times on the timeline
    const v = this.current, d = v?.duration || 0, [s, e] = this.range(), pc = (t) => `${d ? clamp((100 * t) / d, 0, 100) : 0}%`;
    const t = this.video.readyState ? this.video.currentTime : s;
    this.before.style.width = pc(s);
    this.after.style.width = `calc(100% - ${pc(e)})`;
    this.pick1.style.left = pc(s);
    this.pick1.style.right = `calc(100% - ${pc(e)})`;
    this.handles[0].style.left = pc(s);
    this.handles[1].style.left = pc(e);
    this.head1.style.left = pc(t);
    this.clock.textContent = `${clock(Math.floor(t))} / ${clock(d)}`;
    [s, e].forEach((x, k) => {
      const i = this.times[k], b = this.handles[k];
      if (force || document.activeElement !== i) i.value = tenths(x);
      b.setAttribute("aria-valuemin", "0"); b.setAttribute("aria-valuemax", String(d)); b.setAttribute("aria-valuenow", String(x));
      b.setAttribute("aria-valuetext", tenths(x));
    });
    const whole = this.whole(), fps = this.get("frame_rate") === "source" ? v?.fps || 24 : 24;
    this.wholeBox.checked = whole;
    this.timeline.classList.toggle("h3d-is-whole", whole);
    this.partNote.textContent = d ? `${whole ? "" : `Using ${tenths(e - s)} of ${tenths(d)}, `}${Math.round((e - s) * fps)} frames` : "";
  }
  select(path, tab = "source", mine) {
    if (mine) this.follow = false;
    if (path !== this.sel) {
      this.sel = path;
      const v = this.current;
      this.video.pause();
      this.film.replaceChildren();
      this.proxied = false;
      if (v && !v.error) {
        this.stageNote("");
        this.video.src = api.apiURL(`/h3depth/video?path=${encodeURIComponent(v.path)}`);
        if (/^(ac3|eac3|dts|truehd|mlp|mp2|wma.*)$/.test(v.sound || "")) this.fallback();   // would play without its sound
        if (v.duration) this.film.append(...Array.from({ length: 12 }, (_, i) => h("img", { alt: "", draggable: false,
          src: api.apiURL(`/h3depth/thumb?path=${encodeURIComponent(v.path)}&t=${(((i + 0.5) * v.duration) / 12).toFixed(2)}`) })));
      } else {
        this.video.removeAttribute("src");
        this.video.load();
        this.stageNote(v ? v.error : "");
      }
    }
    this.show(tab);
    this.sync();
  }
  async fallback() {                         // a format the browser can't play: watch a small copy instead
    const v = this.current;
    if (!v || !this.video.getAttribute("src")) return;
    if (v.still) return this.stageNote("Can't show this picture.");
    if (this.proxied) return this.stageNote("Can't show this video, but it may still process.");
    this.proxied = true;
    this.stageNote("Making a copy your browser can play");
    try {
      const r = await call("proxy", { path: v.path });
      if (this.sel === v.path) this.video.src = api.apiURL(`/h3depth/video?path=${encodeURIComponent(r.path)}`);
    } catch (e) { if (this.sel === v.path) this.stageNote(e.message); }
  }
  stageNote(t) { this.note.textContent = t; this.note.hidden = !t; }
  show(tab) {
    const r = runs.get(this.sel), res = r?.view || [], own = tab === "saved" && this.saved;     // a new run keeps the last results
    if ((tab === "live" && !r?.preview) || (tab === "saved" && !own)) tab = "source";
    if (typeof tab === "number" && !res[tab]) tab = "source";
    this.tab = tab;
    if (tab !== "source") this.video.pause();
    this.video.hidden = tab !== "source" || !this.sel;
    this.live.hidden = tab !== "live";
    this.player.hidden = typeof tab !== "number" && !own;
    if (tab === "live" && this.live.src !== r.preview) this.live.src = r.preview;
    if (typeof tab === "number" || own) {
      const f = own ? { filename: own.name } : res[tab], pic = PICTURE.test(f.filename), disk = own ? own.path : pic && (r.files || []).find((x) => base(x) === f.filename);
      const url = api.apiURL(disk ? `/h3depth/video?path=${encodeURIComponent(disk)}` :
        `/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder)}&type=${f.type}`);
      this.playBtn2.hidden = this.sound2.hidden = this.clock2.hidden = pic;
      this.seek2.style.visibility = pic ? "hidden" : "";                 // keeps its room
      this.pic = pic;
      if (this.result.getAttribute("src") !== url) this.result.src = url;
      this.eyesShown(f, own || r);
    } else if (this.result.getAttribute("src")) { this.result.removeAttribute("src"); this.result.load(); }
    this.empty.hidden = !!this.videos.length || !!own;
    this.timeline.hidden = !this.current?.duration || typeof tab === "number" || !!own;
    const all = [["source", this.current?.still ? "Picture" : "Video"], ...(r?.preview && r.state === "running" ? [["live", "Live depth"]] : []), ...res.map((f, i) => {
      const eyes = eyesOf(f.filename), both = eyes && res.filter((x) => eyesOf(x.filename)).length > 1;
      return [i, both ? `3D ${EYES[eyes].toLowerCase()}` : resultName(f.filename)];
    }), ...(this.saved ? [["saved", "Saved 3D"]] : [])];
    this.views.hidden = all.length < 2;
    this.views.replaceChildren(...all.map(([k, text]) => h("button", { type: "button", role: "tab", "aria-selected": String(k === tab),
      onclick: () => { this.follow = false; this.show(k); } }, text)));
    this.markSaved();
    this.tellMonitor();
  }
  best(r) {                                  // which result to open: the 3D one while the 3D monitor is on
    const three = mon.on ? (r?.view || []).findIndex((f) => eyesOf(f.filename)) : -1;
    return r?.view?.length ? Math.max(0, three) : "source";
  }
  shot() {                                   // the video in the player: its element, name, and file on disk
    if (this.tab === "saved") return { v: this.result, r: this.saved, name: this.saved.name, file: this.saved.path };
    const r = runs.get(this.sel);
    if (typeof this.tab !== "number") return { v: this.video, r, name: this.sel ? base(this.sel) : "" };
    const name = r?.view?.[this.tab]?.filename || "";
    return { v: this.result, r, name, file: (r?.files || []).find((x) => base(x) === name) };
  }
  key(e) {                                   // typing here must not reach ComfyUI's shortcuts
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    e.stopPropagation();
    if (e.key === " " && !/^(INPUT|BUTTON|SELECT|TEXTAREA|SUMMARY|VIDEO)$/.test(e.target.tagName)) {
      e.preventDefault();
      if (typeof this.tab === "number" || this.tab === "saved") this.playResult(); else this.play();
    }
  }

  // ---- the player for the results
  buildPlayer() {
    const v = this.result = h("video", { playsInline: true, loop: true, preload: "auto", onclick: () => this.playResult(), ondblclick: () => this.fullscreen(),
      onplay: () => this.resultBar(), onpause: () => this.resultBar(), ontimeupdate: () => this.resultBar(),
      onloadeddata: () => { this.resultBar(); this.paint(); }, onseeked: () => this.paint() });
    this.other = h("canvas", { class: "h3d-other", hidden: true });
    this.playBtn2 = h("button", { type: "button", class: "h3d-icon h3d-play", onclick: () => this.playResult() });
    this.sound2 = this.soundOf(v);
    this.seek2 = h("input", { type: "range", min: 0, max: 1, step: "any", value: 0, "aria-label": "Position", oninput: () => { v.currentTime = +this.seek2.value * (v.duration || 0); } });
    this.clock2 = h("output", {});
    this.eyesBox = h("div", { class: "h3d-seg", role: "group", "aria-label": "Show the 3D as" }, Object.entries(EYES).map(([k, text]) =>
      h("button", { type: "button", onclick: () => { this.eyes = k; this.show(this.tab); } }, text)));
    this.swapBtn = h("button", { type: "button", onclick: () => this.saveSwapped() });
    this.player = h("div", { class: "h3d-player", hidden: true }, h("div", { class: "h3d-picture" }, v, this.other), h("div", { class: "h3d-line" },
      this.playBtn2, this.sound2, this.clock2, this.seek2, this.eyesBox, this.swapBtn,
      h("button", { type: "button", class: "h3d-icon", title: "Full screen", onclick: () => this.fullscreen() }, icon("full"))));
    if (v.requestVideoFrameCallback) {       // every new picture, playing or not
      const next = () => { this.paint(); v.requestVideoFrameCallback(next); };
      v.requestVideoFrameCallback(next);
    }
    this.resultBar();
  }
  // The 3D monitor follows this player while it holds a 3D video, and otherwise stays on the last one. A video that isn't
  // 3D is shown flat, but only when the user picked it: not the one a run has just opened, nor one that has a 3D result.
  async tellMonitor(always) {
    if (!mon.on && !always) return;
    const { v, r, name } = this.shot(), url = v.getAttribute("src") || "", eyes = eyesOf(name);
    const running = [...runs.values()].some((x) => x.state === "running" || x.state === "queued");
    const flat = this.tab === "source" && url && !(this.follow && running) && !(r?.view || []).some((f) => eyesOf(f.filename));
    if (!url || !(eyes || flat)) return;
    const says = eyes ? `On the monitor: ${title(name)}` : `On the monitor: not a 3D ${PICTURE.test(name) ? "picture" : "video"}, so it looks flat`;
    if (mon.says !== says) { mon.says = says; this.render(); }
    try {
      await call("monitor/show", { url, eyes, t: v.currentTime || 0, playing: !v.paused, sent: Date.now() });
    } catch { /* the next second tries again */ }
  }
  begin() { if (!this.pic) this.result.play().catch(() => {}); }
  playResult() { if (this.result.paused) this.begin(); else this.result.pause(); }
  fullscreen() { if (document.fullscreenElement) document.exitFullscreen(); else this.player.requestFullscreen?.().catch(() => {}); }
  resultBar() {
    const v = this.result, p = !v.paused;
    if (this.playBtn2.now !== p) {
      this.playBtn2.now = p;
      this.playBtn2.replaceChildren(icon(p ? "pause" : "play"));
      this.playBtn2.title = p ? "Pause" : "Play";
    }
    if (v.duration) this.seek2.value = v.currentTime / v.duration;
    this.clock2.textContent = `${clock(Math.floor(v.currentTime))} / ${clock(v.duration || 0)}`;
  }
  paint() {                                  // the two halves the other way round
    const v = this.result, c = this.other, w = v.videoWidth, H = v.videoHeight;
    if (c.hidden || !w || v.readyState < 2) return;
    if (c.width !== w || c.height !== H) { c.width = w; c.height = H; }
    const g = c.getContext("2d");
    g.drawImage(v, w / 2, 0, w / 2, H, 0, 0, w / 2, H);
    g.drawImage(v, 0, 0, w / 2, H, w / 2, 0, w / 2, H);
  }
  eyesShown(f, r) {                          // which way round it is shown; the choice stays for the next videos
    const is = eyesOf(f.filename), want = is && (this.eyes || is), saving = r.swaps?.[f.filename];
    this.eyesBox.hidden = this.swapBtn.hidden = !is;
    this.other.hidden = !is || want === is;
    [...this.eyesBox.children].forEach((b, i) => {
      const on = Object.keys(EYES)[i] === want;
      b.setAttribute("aria-pressed", String(on));
    });
    if (!is) return;
    const to = is === "parallel" ? "cross-eyed" : "parallel", twin = f.filename.replace(/_(RLF|LRF)(?![a-z0-9])/i, (m) => (/r/i.test(m[1]) ? "_LRF" : "_RLF"));
    const have = (r.view || []).some((x) => x.filename === twin);
    this.swapBtn.hidden = !/_3D_(RLF|LRF)/.test(f.filename);               // another program's 3D video
    this.swapBtn.disabled = saving != null || have;
    this.swapBtn.textContent = saving != null ? `Saving ${Math.round(saving * 100)}%` : have ? `${EYES[to]} saved` : `Save as ${to}`;
    this.swapBtn.title = have ? "" : "Saves a second file next to this one, with the eyes the other way round";
    this.paint();
  }
  async saveSwapped() {
    const { r, name, file } = this.shot(), path = this.sel, own = this.tab === "saved";
    if (!file) return;
    (r.swaps ||= {})[name] = 0;
    this.show(this.tab);
    try {
      const got = await call("swap", { path: file, crf: this.get("crf") });
      if (!r.view.some((x) => x.filename === got.view.filename)) { r.view.push(got.view); r.files?.push(got.path); }
    } catch (e) { this.errors = [`Couldn't save it: ${e.message}`]; this.render(); }
    delete r.swaps[name];
    if (own ? this.saved === r : this.sel === path) this.show(this.tab);
    if (this.group === "Saved") this.findSaved();
  }

  // ---- the Saved tab: 3D videos made before
  buildSaved() {
    this.sHead = h("header", {});
    this.sNote = h("p", { class: "h3d-hint" });
    this.sGrid = h("div", { class: "h3d-saved" });
    this.sItems = [];
    return h("section", { class: "h3d-card" }, this.sHead, this.sNote, this.sGrid);
  }
  async findSaved() {
    const ticket = (this.sTicket = (this.sTicket || 0) + 1);
    let folder = "", got;
    try { folder = localStorage.getItem("h3depth.saved") || ""; } catch { /* private window */ }
    const go = (f) => { try { if (f) localStorage.setItem("h3depth.saved", f); else localStorage.removeItem("h3depth.saved"); } catch { /* private window */ } this.findSaved(); };
    try {
      got = await call("saved", { folder, save_to: this.get("save_to"), output_folder: this.get("output_folder"), custom_folder: this.get("custom_folder"),
        videos: [...new Set(this.videos.map((v) => v.folder))] });
    } catch (e) { got = { folders: folder ? [folder] : [], items: [], error: e.message }; }
    if (ticket !== this.sTicket) return;
    const { folders, items } = got, one = folders.length === 1 && folders[0];
    this.put(this.sHead, [h("h3", {}, saved3(items)),
      folder ? h("button", { type: "button", class: "h3d-quiet", onclick: () => go("") }, "Back to the save folder") : null,
      one ? h("button", { type: "button", class: "h3d-icon", title: `Open ${one}`, onclick: () => call("open", { path: one }).catch(() => {}) }, icon("folder")) : null,
      h("button", { type: "button", onclick: async () => { const p = await browse("folder", one || undefined, "Look for 3D videos and pictures in"); if (p) go(Array.isArray(p) ? p[0] : p); }, title: one || null }, "Choose folder")].filter(Boolean));
    this.sNote.textContent = got.error || [one || (folders.length ? "The folders of your files" : "Results are saved next to each file. Add one, or choose a folder."),
      got.more ? "There is more below this folder. Choose a smaller one to see everything." : ""].filter(Boolean).join("\n");
    const sign = JSON.stringify(items);
    if (sign === this.sSign) return;         // nothing new: keep the pictures and the scroll position
    this.sSign = sign;
    this.sItems = items;
    this.sGrid.replaceChildren(...items.map((x) => h("button", { type: "button", class: "h3d-pick", title: x.name, onclick: () => this.playSaved(x) },
      h("img", { src: api.apiURL(`/h3depth/thumb?eye=1&path=${encodeURIComponent(x.path)}&v=${Math.round(x.mtime)}`), alt: "", loading: "lazy", draggable: false,
        onerror: (e) => { e.target.style.visibility = "hidden"; } }),
      h("b", {}, title(x.name)), h("small", {}, `${new Date(x.mtime * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}`))));
    this.markSaved();
  }
  markSaved() {
    this.sItems?.forEach((x, i) => {
      if (this.tab === "saved" && this.saved?.path === x.path) this.sGrid.children[i].setAttribute("aria-current", "true"); else this.sGrid.children[i].removeAttribute("aria-current");
    });
  }
  playSaved(x) {
    this.follow = false;                     // a running batch doesn't take the player away
    if (this.saved?.path !== x.path) this.saved = { ...x, view: this.sItems.filter((y) => parent(y.path) === parent(x.path)).map((y) => ({ filename: y.name })) };
    this.show("saved");
    this.begin();
  }

  // ---- the Progress tab
  buildProgress(card) {
    this.pNow = h("section", { class: "h3d-card h3d-now" });
    this.pSteps = card("Steps", this.pList = h("ol", { class: "h3d-steps" }));
    this.pMore = card("Details", this.pFacts = h("dl", { class: "h3d-facts" }));
    this.meters = METERS.map((m) => {
      const value = h("output", {}), when = h("small", {}), sub = h("small", {}), svg = document.createElementNS(SVG, "svg");
      svg.setAttribute("viewBox", `0 0 ${KEEP} 40`);
      svg.setAttribute("preserveAspectRatio", "none");
      svg.setAttribute("aria-hidden", "true");
      const area = svg.appendChild(document.createElementNS(SVG, "path")), line = svg.appendChild(document.createElementNS(SVG, "path"));
      area.setAttribute("class", "h3d-area");
      const mark = h("i", { hidden: true }), plot = h("div", { class: "h3d-plot", onpointermove: (e) => {
        const b = plot.getBoundingClientRect();
        o.ago = clamp(Math.round((1 - (e.clientX - b.left) / b.width) * KEEP), 0, KEEP);
        this.drawMeters();
      }, onpointerleave: () => { o.ago = null; this.drawMeters(); } }, svg, mark);
      const el = h("div", { class: "h3d-meter" }, h("div", {}, h("span", {}, m.name), when, value), plot, m.sub && sub), o = { m, value, when, sub, area, line, mark, el, ago: null };
      return o;
    });
    this.pNoStats = h("p", { class: "h3d-hint", hidden: true }, "Can't read this computer's numbers.");
    return [[this.pNow, this.pSteps], [card("This computer", ...this.meters.map((o) => o.el), this.pNoStats), this.pMore]];
  }
  shownRun() {                               // the one being worked on, else the selected video's, else none
    const l = this.videos.map((v) => [v, runs.get(v.path)]);
    return l.find(([, r]) => r?.state === "running") || l.find(([v, r]) => v.path === this.sel && r?.steps) || [null, null];
  }
  drawProgress() {
    if (!this.pNow || !this.progressTab) return;
    const [v, r] = this.shownRun(), run = r?.state === "running", now = r && live(r);
    const label = run ? `Progress ${Math.floor(now.share * 100)}%` : "Progress";
    if (this.progressTab.textContent !== label) this.progressTab.textContent = label;
    if (this.group !== "Progress" || !this.shown) return;
    this.drawMeters();
    const all = this.videos.map((x) => runs.get(x.path)).filter((x) => x && (active(x) || x.batch === batch)), n = all.length, is = (k) => all.filter((x) => x?.state === k).length;
    const waiting = is("queued"), fact = (k, x) => (x == null || x === "" ? [] : [h("div", {}, h("dt", {}, k), h("dd", {}, x))]);
    if (!r) {
      this.put(this.pNow, [h("h3", {}, waiting ? "Waiting for ComfyUI" : "Nothing running"), h("p", { class: "h3d-hint" }, waiting ?
        `${plural(waiting, kind(this.videos))} in the queue.` : this.videos.length ? "Press Run to start." : "Add a video or picture, then press Run.")]);
      this.pSteps.hidden = this.pMore.hidden = true;
      return;
    }
    const at = r.steps?.find((x) => x.state === "running"), pct = Math.floor(now.share * 100), part = r.part ? `part ${r.part}${r.parts > 1 || r.part > 1 ? ` of ${r.parts}` : ""}` : "";
    const say = !run ? "" : r.stage === "Depth" && r.phase ? `${r.phase}, ${part}` : r.stage;
    const kids = [h("h3", { title: v.path }, v.name)];
    if (run) {
      kids.push(h("div", { class: "h3d-big" }, h("strong", {}, `${pct}%`), h("span", {}, now.left == null ? "Working out the time" : `about ${span(calm(now.left))} left`)),
        h("progress", { max: 100, value: pct, "aria-label": "This video" }), h("p", { class: "h3d-doing", role: "status" }, say));
      kids.push(h("dl", { class: "h3d-tiles" }, fact("Time so far", lasted(now.el)), fact("Ready around", now.left == null ? "" : until(now.left)),
        fact("Frames", r.total > 1 ? `${r.done} of ${r.total}` : ""), fact("Speed", r.fps && r.done ? `${r.fps < 10 ? r.fps.toFixed(1) : Math.round(r.fps)} fps` : "")));
    } else kids.push(h("p", { class: r.state === "done" ? "h3d-good" : "h3d-bad" }, r.state === "done" ? `Done in ${lasted(r.seconds)}` : r.state === "failed" ? `Failed: ${r.error}` : "Stopped"));
    if (n > 1 && (run || r.batch === batch)) {                             // the whole batch, from the length of what waits and the speed of this one
      const long = (x) => { const [a, b] = this.range(x); return x.still ? 1 : b - a; }, rate = run && now.left != null ? (now.el + now.left) / Math.max(0.1, long(v)) : null;
      const rest = this.videos.filter((x) => runs.get(x.path)?.state === "queued").reduce((t, x) => t + long(x), 0);
      const left = rate == null ? null : now.left + rest * rate;
      kids.push(h("div", { class: "h3d-batch" }, h("b", {}, `${is("done")} of ${n} ${kind(this.videos)}s done${is("failed") ? `, ${is("failed")} failed` : ""}`),
        waiting && left != null ? h("span", {}, `all ready around ${until(left)}`) : ""));
    }
    this.put(this.pNow, kids);
    this.pSteps.hidden = !r.steps;
    this.put(this.pList, (r.steps || []).map((x) => {
      const here = x === at && run, p = here && r.total > 1 ? `${Math.floor((100 * r.done) / r.total)}%` : "";
      return h("li", { class: `h3d-${here ? "here" : x.state}` }, x.state === "done" ? icon("check") : h("i"), h("span", {}, x.name),
        h("small", {}, x.state === "done" ? took(x.seconds) : here ? p : ""));
    }));
    const a = r.about, t = r.timing, u = r.used, sum = u && Object.values(u).reduce((x, y) => x + y, 0), sharp = sum ? 1 - (u[4] || 0) / sum : 0;
    this.pMore.hidden = !a;
    if (a) this.put(this.pFacts, [...fact("Depth size", `${a.size[0] * a.scale} × ${a.size[1] * a.scale}`), ...fact("3D size", a.three ? `${a.three[0]} × ${a.three[1]} per eye` : ""), ...fact("Frames at once", a.still ? "" : `${a.window}, ${a.overlap} overlap`),
      ...fact("Fast motion", a.still ? "" : a.motion === "auto" ? (sum ? `Auto, ${Math.round(sharp * 100)}% extra sharp` : "Auto") : a.motion[0].toUpperCase() + a.motion.slice(1)),
      ...fact("Last part took", r.last_s ? took(r.last_s) : ""), ...fact("Encoding", t?.encode_s ? took(t.encode_s) : ""),
      ...fact("Depth model", t?.sample_s ? took(t.sample_s) : ""), ...fact("Decoding", t?.decode_s ? took(t.decode_s) : ""),
      ...fact("Saving in", h("span", {}, a.folder.split(/(?<=[\\/])/).flatMap((x) => [x, h("wbr")]))), ...fact("Free space there", gb(a.free))]);
  }
  drawMeters() {
    const last = samples[samples.length - 1];
    this.pNoStats.hidden = !!last;
    for (const o of this.meters) {
      const m = o.m, seen = samples.filter((x) => m.share(x) != null), pts = seen.map((x) => m.share(x));
      o.el.hidden = !last || !pts.length;
      if (o.el.hidden) continue;
      const age = (i) => (last.at - seen[i].at) / 1000, X = (i) => +(KEEP - age(i)).toFixed(1), Y = (y) => (39 - 38 * clamp(y, 0, 1)).toFixed(1);
      let k = pts.length - 1;
      if (o.ago != null) while (k > 0 && Math.abs(age(k - 1) - o.ago) <= Math.abs(age(k) - o.ago)) k--;
      const ago = Math.round(age(k));
      o.value.textContent = m.text(seen[k]);
      o.when.textContent = o.ago != null && ago > 0 ? `${ago} s ago` : "";                               // beside the number: nothing moves
      o.sub.textContent = m.sub?.(seen[k]) || "";
      const d = pts.length > 1 ? pts.map((y, i) => `${i ? "L" : "M"}${X(i)} ${Y(y)}`).join("") : "";
      o.line.setAttribute("d", d);
      o.area.setAttribute("d", d && `${d}V40H${X(0)}Z`);
      o.mark.hidden = o.ago == null;
      o.mark.style.left = `${(100 * X(k)) / KEEP}%`;
    }
  }

  sync() {
    for (const f of this.syncs) f();
    const free = !!(this.get("width") && this.get("height")), [W, H] = this.sizeOf(...this.shape()), have = this.videos.some((v) => v.width);
    this.lock.replaceChildren(icon(free ? "unlock" : "lock"));
    this.lock.title = free ? "Go back to the video's own shape" : "Keeps the video's shape. Click to set width and height freely";
    this.lock.setAttribute("aria-pressed", String(!free));
    for (const b of this.presets.children) b.setAttribute("aria-pressed", String(!free && b.textContent === String(Math.min(this.get("long_side"), this.cap))));
    const shapes = new Set(this.videos.filter((v) => v.width).map((v) => (v.width / v.height).toFixed(2)));
    this.sizeNote.textContent = free ? "Every video is stretched to exactly this size." : shapes.size > 1 ?
      `Every file keeps its shape, longest side ${Math.min(this.get("long_side"), this.cap)}.` : have ? "" : "Follows the shape of the video.";
    const shape = this.shape(), big = this.videos.filter((v) => v.width && Math.max(v.width, v.height) > this.cap).length, mine = this.current?.width, three3 = this.size3(...shape);
    const cut = this.cap / Math.max(...shape), less = shape.map((x) => 2 * Math.round((x * cut) / 2));
    this.limitNote.textContent = this.cap === Infinity ? (this.get("stereo") === "off" ? "" : "3D is made at the video's full size, which is slow for 4K.") :
      mine && cut < 1 ? `${shape[0]} × ${shape[1]} becomes ${less[0]} × ${less[1]}. The original isn't changed.` :
        big ? `${plural(big, "bigger video")} will be made smaller.` : "Bigger videos are made smaller. The originals aren't changed.";
    this.hint3.textContent = `0 = same as the video${mine ? `. Now ${three3[0]} × ${three3[1]} per eye` : ""}`;
    const no2 = info && !info.x2, get2 = files.find((f) => f.for === "x2" && f.can);
    this.x2.input.disabled = !!no2 && !get2 && !this.get("depth_2x");
    this.x2.hint.textContent = no2 ? (get2 ? `Needs one more small file (${gb(get2.size)})` : "Needs h3_depth_head_2x_d10 in models/depth_heads") : `Saves the depth at ${W * 2} × ${H * 2}, one more pass`;
    // memory: nothing is changed by itself, the button does it
    const n = this.frames1(), load = (W * H * n) / BUDGET, o = this.w("window_frames").options;
    const fits = Math.max(o.min, o.min + 17 * Math.floor((BUDGET / (W * H) - o.min) / 17));
    this.memory.hidden = load <= 1.03;
    if (load > 1.03) this.memory.replaceChildren(h("span", {}, `Needs about ${load < 10 ? load.toFixed(1) : Math.round(load)}x the memory of 1280 × 736 with 124 frames, which fits 16 GB.`),
      fits < n ? h("button", { type: "button", onclick: () => this.set("window_frames", fits) }, `Use ${fits} frames`) : "");
    this.framesHint.textContent = `${(this.get("window_frames") / 24).toFixed(1)} s of video`;
    this.sensitivity.hidden = this.get("motion_detail") !== "auto";
    this.motion.textContent = { auto: "Adds detail only where things move fast.", normal: "Fastest. Sparks or rain can come out soft.",
      high: "Sharper sparks, rain and debris. About 1.9x the time.", max: "For very fast things. About 3.4x the time." }[this.get("motion_detail")];
    const st = this.get("stereo"), noInpaint = st === "inpainted" && !!info && !info.inpaint;
    this.stereo.hidden = this.edges.hidden = st === "off";
    this.stereoHint.textContent = st === "inpainted" ? (noInpaint ? (files.some((f) => f.for === "inpaint" && f.can) ? "Needs the 3D inpaint model. Download it under Model files missing." :
      "Needs Rowan's inpaint model in models/rowan_inpaint.") :
      "Fills in what the shift uncovers.") : st === "stretched" ? "Stretches the background over the gaps. Faster." : "";
    this.stereoHint.classList.toggle("h3d-bad", noInpaint);
    const as = this.get("auto_strength"), ac = this.get("auto_convergence"), am = this.get("auto_mode");
    this.strength.say(as ? "Medium shots" : "Strength");
    this.limits.hidden = !as;
    this.converge.say(ac ? "Move the subject" : "What sits on the screen", ac ? ["Out of the screen", "Into the screen"] : ["Far things", "Near things"]);
    this.guard.hidden = !ac;
    this.autoMode.hidden = !as && !ac;
    this.autoCalm.hidden = (!as && !ac) || am === "per shot";
    this.marks.hidden = st === "off";
    this.marksHint.textContent = st === "off" ? "Strength, convergence and focus area appear here with 3D on." : "Turn these off for the final video.";
    this.fetches();
    const to = this.get("save_to");
    this.outFolder.hidden = to !== SAVE.comfy;
    this.custom.hidden = to !== SAVE.other;
    const f = this.current || this.videos[0], sep = (f?.path || "\\").includes("\\") ? "\\" : "/";
    const dir = to === SAVE.video ? (f ? f.folder : "the video's folder") : to === SAVE.other ? this.get("custom_folder") :
      ["output", ...String(this.get("output_folder")).split(/[\\/]/).filter(Boolean)].join(sep);
    this.dest.textContent = !dir ? "Pick a folder." :
      `${dir.replace(/[\\/]$/, "")}${sep}${(f?.name || "video.mp4").replace(/\.[^.]*$/, "")}_H3depth_001_…`;
    const other = to === SAVE.other ? dir : "";
    if (!other) { this.asked = null; this.letOut.hidden = true; } else if (other !== this.asked) {
      this.asked = other;
      call(`allowed?path=${encodeURIComponent(other)}`).then((r) => { if (this.asked === other) this.letOut.hidden = r.ok; }).catch(() => { this.letOut.hidden = true; });
    }
    this.render();
  }

  // ---- model files that are missing: one line each, with its own download
  fetches() {
    const auto = this.get("stereo") !== "off" && (this.get("auto_strength") || this.get("auto_convergence"));
    this.needs(this.need, "Model files missing", files.filter((f) => ({ run: true, auto, x2: this.get("depth_2x"), inpaint: this.get("stereo") === "inpainted" })[f.for]));
  }
  needs(box, title, list) {
    box.hidden = !list.length;
    const sign = list.map((f) => f.key).join();
    if (box.sign !== sign) {
      box.sign = sign;
      box.lines = list.map((f) => {
        const l = { text: h("small", {}), bar: h("progress", { max: 1, value: 0, "aria-label": `${f.title} download` }) };
        l.go = h("button", { type: "button", class: "h3d-main", onclick: () => fetchFile(f.key) }, "Download");
        l.stop = h("button", { type: "button", onclick: () => fetchFile(f.key, true) }, "Stop");
        l.el = h("li", {}, h("div", { title: f.name }, h("b", {}, f.title), l.text, l.bar), l.go, l.stop,
          f.page && h("a", { href: f.page, target: "_blank", rel: "noreferrer" }, "Download page"));
        return l;
      });
      const every = list.filter((f) => f.can);
      box.all = every.length > 1 && h("button", { type: "button", onclick: () => every.forEach((f) => fetchFile(f.key)) }, "Download all");
      box.replaceChildren(h("header", {}, h("h3", {}, title), box.all || ""), h("ul", {}, box.lines.map((l) => l.el)),
        list.some((f) => /MiniMax|H3Depth/.test(f.title)) ? h("small", { class: "h3d-hint" }, "The ",
          h("a", { href: LICENCE, target: "_blank", rel: "noreferrer" }, "MiniMax H3 licence"), " applies to the MiniMax and H3Depth files.") : "");
    }
    list.forEach((f, i) => {
      const l = box.lines[i], run = f.state === "running";
      l.go.hidden = run || !f.can;
      l.go.textContent = f.have && !run ? "Continue" : "Download";
      l.stop.hidden = l.bar.hidden = !run;
      l.bar.value = f.size ? (f.have || 0) / f.size : 0;
      l.text.classList.toggle("h3d-bad", f.state === "failed");
      l.text.textContent = run ? (f.stage === "Downloading" ? `${gb(f.have)} of ${gb(f.size)}, ${gb(f.rate)}/s${f.left_s > 60 ? `, ${about(f.left_s)}` : ""}` : f.stage)
        : f.state === "failed" ? f.error : `${f.can ? `${gb(f.size)}, goes in ` : `Comes with the H3Depth package. Put ${f.name} in `}${f.folder}`;
    });
    if (box.all) box.all.hidden = list.every((f) => !f.can || f.state === "running");
  }

  // ---- videos
  line(v) {                                  // the node's own line for one video: path, or path + start + end
    if (!v.range) return v.path;
    const [s, e] = this.range(v);
    return this.whole(v) && !this.common() ? v.path : `${v.path}\t${tenths(s)}\t${e >= (v.duration || Infinity) - 0.005 ? "end" : tenths(e)}`;
  }
  text1() { return this.videos.map((v) => (v.on === false ? "# " : "") + this.line(v)).join("\n"); }   // "# " = not ticked
  async refresh() {                          // after loading a workflow or undo: read the list back from the widget
    const lines = String(this.get("source") || "").split("\n").map((s) => s.trim()).filter(Boolean);
    if (lines.join("\n") !== this.text1()) await this.load(lines, false);
    this.sync();
  }
  // the ticked videos that aren't in the queue yet; a video on its own needs no tick
  todo() { return this.videos.filter((v) => !v.error && (v.on !== false || this.videos.length === 1) && !active(runs.get(v.path))); }
  tickAll(list, on) {
    for (const v of list) {
      const r = runs.get(v.path);
      if (v.error || r?.state === "running") continue;
      if (!on) unqueue(v.path);
      v.on = on;
    }
    this.commit();
  }
  tickOne(v, on, shift) {                    // with Shift: everything from the last one ticked to this one
    const l = this.videos, i = l.indexOf(v), j = shift ? l.findIndex((x) => x.path === this.ticked) : -1;
    this.ticked = v.path;
    this.tickAll(j < 0 ? [v] : l.slice(Math.min(i, j), Math.max(i, j) + 1), on);
  }
  async load(lines, keep) {
    const id = ++this.ticket, off = lines.map((l) => l.startsWith("# ")), parts = lines.map((l, i) => (off[i] ? l.slice(2) : l).split("\t")), paths = parts.map((p) => p[0]);
    this.busy = paths.length ? "Reading the videos" : "";
    this.render();
    let r = { videos: [], errors: [] };
    if (paths.length) {
      try { r = await call("resolve", { paths }); } catch (e) {
        r = { videos: keep ? [] : paths.map((p) => ({ path: p, name: base(p), folder: parent(p) })), errors: [e.message] };
      }
    }
    if (id !== this.ticket && !keep) return;
    this.busy = "";
    for (const v of r.videos) {
      const i = parts.findIndex((q) => sameFile(q[0], v.path)), p = parts[i], key = v.path.toLowerCase();
      if (p?.length > 1) v.range = [seconds(p[1]) || 0, seconds(p[2] ?? "end")];
      if (off[i] || (!keep && late.has(key))) v.on = false;
      late.delete(key);
    }
    const old = keep ? this.videos : [], have = new Map(old.map((v) => [v.path.toLowerCase(), v]));
    const fresh = r.videos.filter((v) => !have.has(v.path.toLowerCase())), again = keep ? r.videos.map((v) => have.get(v.path.toLowerCase())).filter(Boolean) : [];
    if (keep) for (const v of fresh) if (!active(runs.get(v.path))) runs.delete(v.path);
    for (const v of again) v.on = true;      // added a second time: run it again
    this.videos = [...old, ...fresh];
    this.errors = r.errors;
    if (keep || this.text1() !== String(this.get("source") || "")) this.commit();
    if (keep && (fresh.length || again.length)) this.select((fresh[0] || again[0]).path);
    else if (!this.current) this.select(this.videos[0]?.path ?? null);
    else this.sync();
    this.tick(true);
  }
  add(paths) { return this.load(paths, true); }
  commit() { this.set("source", this.text1()); }
  remove(v) {
    const i = this.videos.indexOf(v);
    this.videos = this.videos.filter((x) => x !== v);
    runs.delete(v.path);
    this.commit();
    if (this.sel === v.path) this.select(this.videos[Math.min(i, this.videos.length - 1)]?.path ?? null);
  }
  clearDone() {
    this.videos = this.videos.filter((v) => runs.get(v.path)?.state !== "done" || v.on !== false);
    this.commit();
    if (!this.current) this.select(this.videos[0]?.path ?? null);
  }
  clear() {
    this.videos = [];
    this.errors = [];
    this.missing = null;
    this.commit();
    this.select(null);
  }
  async drop(items) {
    this.missing = null;
    this.errors = [];
    this.busy = `Finding ${items.length === 1 ? (items[0].entry?.name || items[0].file.name) : plural(items.length, "item")}`;
    this.render();
    const ask = [], direct = [];
    for (const d of items) {
      const name = d.entry?.name || d.file.name;
      if (d.file?.path && /^([a-z]:[\\/]|\/)/i.test(d.file.path)) { direct.push(d.file.path); continue; }  // desktop app
      if (d.entry?.isDirectory) {
        const kids = await children(d.entry).catch(() => []);
        if (!kids.length) { this.errors.push(`No videos or pictures in ${name}`); continue; }
        ask.push({ kind: "folder", name, files: kids, children: kids.slice(0, 8).map((f) => ({ name: f.name, size: f.size })) });
      } else ask.push({ kind: "file", name, files: [d.file], size: d.file.size, mtime: d.file.lastModified });
    }
    const early = this.errors;
    await this.found(ask, direct, early);
  }
  async found(ask, direct, early, near = []) {     // adds the dropped files that are in allowed folders; the rest stays in this.missing
    let found = ask.map(() => null);
    if (ask.length) {
      try {
        found = (await call("locate", { items: ask.map(({ files, ...a }) => a),
          recent: [...new Set([...near, ...this.videos.map((v) => v.folder), ...recent()])] })).paths;
      } catch (e) { early.push(e.message); }
    }
    const lost = ask.filter((_, i) => !found[i]);
    this.missing = lost.length ? lost : null;
    const ok = [...direct, ...found.filter(Boolean)];
    this.busy = "";
    if (ok.length) {
      await this.add(ok);
      const last = this.videos[this.videos.length - 1];
      if (last) recent(last.folder);
    }
    this.errors = [...early, ...(ok.length ? this.errors.filter((e) => !early.includes(e)) : [])];
    this.render();
  }
  async letIn(ask) {                         // the system's folder window: what is picked there may be used from now on
    this.busy = WINDOW;
    this.errors = [];
    this.render();
    let got = null;
    try { got = await allow(ask); } catch (e) { this.errors = [e.message]; }
    this.busy = "";
    this.render();
    return got;
  }
  async allowMissing() {
    const ask = this.missing, got = await this.letIn({ dropped: true });
    if (!got || this.missing !== ask) return;
    await this.found(ask, [], [], [got]);
    if (this.missing) { this.errors = [`${this.missing[0].name} isn't in ${got}`]; this.render(); }
  }
  async reopen() {                           // what is allowed has changed: read the list again
    for (const r of this.rows.values()) r.el.remove();                 // their pictures can be read now
    this.rows.clear();
    const at = this.sel;
    this.sel = null;
    await this.load(this.text1().split("\n"), false);
    if (this.videos.some((w) => w.path === at)) this.select(at);
  }
  async copyMissing() {
    const files = this.missing.flatMap((m) => m.files), paths = [], bad = [];
    this.missing = null;
    for (const [i, f] of files.entries()) {
      this.busy = `Copying ${i + 1} of ${files.length}: ${f.name}`;
      this.render();
      try { paths.push((await call(`upload?name=${encodeURIComponent(f.name)}`, f, "PUT")).path); }
      catch (e) { bad.push(`${f.name}: ${e.message}`); }
    }
    this.busy = "";
    if (paths.length) await this.add(paths);
    this.errors = [...bad, ...this.errors];
    this.render();
  }
  async pick() {
    const r = await browse("videos", this.videos[this.videos.length - 1]?.folder);
    if (r) { this.missing = null; await this.add(r); }
  }


  // ---- drawing: only what changed, so nothing being typed or clicked is lost
  put(box, kids) {
    const sign = kids.map((k) => k.outerHTML).join("");
    if (sign !== box.sign) { box.sign = sign; box.replaceChildren(...kids); }
  }
  render() {
    const n = this.videos.length, all = this.videos.map((v) => runs.get(v.path)), is = (s) => all.filter((r) => r?.state === s).length;
    const left = is("queued") + is("running"), todo = this.todo(), some = n > 1 ? plural(todo.length, kind(todo)) : "";
    // the bar along the top (in the graph and on phones ComfyUI's own Run button is used)
    this.bar.hidden = !this.full && !left && !mon.here;
    this.put(this.bar, [mon.on && mon.says && this.full ? h("small", { class: "h3d-says", role: "status" }, mon.says) : null, mon.here ? h("button", { type: "button", class: "h3d-mon", "aria-pressed": String(mon.on), disabled: !!mon.busy,
        title: mon.on ? "Stop 3D on the Owl3D Shift" : "Show the selected 3D video or picture on the Owl3D Shift",
        onclick: () => switchMonitor(this) }, icon("screen"), mon.busy || "3D monitor") : null, left ? h("button", { type: "button", class: "h3d-stop", onclick: stopAll }, left > 1 ? "Stop all" : "Stop") : null,
        left && todo.length && this.full ? h("button", { type: "button", class: "h3d-main h3d-run", disabled: !!this.busy, title: "They run after the others, with the settings as they are now",
          onclick: () => app.queuePrompt(0, 1) }, icon("plus"), `Queue ${todo.length} more`) : null,
        left ? null : h("button", { type: "button", class: "h3d-main h3d-run", disabled: !todo.length || !!this.busy, title: n && !todo.length ? "Tick one to run it" : null, onclick: () => {
          this.follow = !(mon.on && eyesOf(this.shot().name) && !this.result.paused);         // watching 3D: leave it on
          this.pickTab("Progress");
          app.queuePrompt(0, 1);
        } },
          icon("play"), some && todo.length ? `Run ${some}` : "Run")].filter(Boolean));
    // empty player: where to drop
    this.empty.classList.toggle("h3d-over", !!this.over);
    this.ui.classList.toggle("h3d-drag", !!this.over);
    if (!this.empty.childElementCount) this.empty.append(icon("film"), h("strong", {}, "Drop videos, pictures or a folder"),
      h("button", { type: "button", class: "h3d-main", onclick: () => this.pick() }, "Browse"));
    this.empty.hidden = !!n || this.tab === "saved";
    this.timeline.hidden = !this.current?.duration || typeof this.tab === "number" || this.tab === "saved";     // a result has its own controls
    this.toAll.hidden = n < 2;
    // messages
    const kids = [];
    if (this.busy) kids.push(h("p", { class: "h3d-busy", role: "status" }, h("i"), this.busy));
    if (this.missing) {
      const names = this.missing.map((m) => m.name);
      kids.push(h("div", { class: "h3d-note", role: "alert" },
        h("p", {}, `${names.length === 1 ? names[0] : plural(names.length, "item")} ${names.length === 1 ? "isn't" : "aren't"} in a folder H3Depth may use. `
          + "Allow the folder to be able to save next to it, or use a copy."),
        h("div", {}, h("button", { type: "button", class: "h3d-main", disabled: !!this.busy, onclick: () => this.allowMissing() }, "Allow the folder"),
          h("button", { type: "button", onclick: () => this.copyMissing() }, "Use a copy"),
          h("button", { type: "button", class: "h3d-quiet", onclick: () => { this.missing = null; this.render(); } }, "Skip"))));
    }
    const shut = this.videos.filter((v) => v.blocked), places = new Set(shut.map((v) => v.folder)).size;
    if (shut.length) kids.push(h("div", { class: "h3d-note", role: "alert" },
      h("p", {}, `H3Depth may not use ${shut[0].folder} yet${places > 1 ? `, and ${plural(places - 1, "more folder")}` : ""}. Allow it once, and it is remembered.`),
      h("div", {}, h("button", { type: "button", class: "h3d-main", disabled: !!this.busy, onclick: () => this.letIn({ start: shut[0].path }) }, "Allow the folder"))));
    if (this.errors.length) kids.push(h("p", { class: "h3d-bad", role: "alert" }, this.errors.slice(0, 4).join("\n")
      + (this.errors.length > 4 ? `\nand ${this.errors.length - 4} more` : "")));
    const failed = runs.get(this.sel);
    if (failed?.state === "failed") kids.push(h("p", { class: "h3d-bad", role: "alert" }, `${this.current?.name}: ${failed.error || "Failed"}`));
    this.put(this.messages, kids);
    // the list
    const total = todo.reduce((s, v) => { const [a, b] = this.range(v); return s + b - a; }, 0), can = this.videos.filter((v) => !v.error && runs.get(v.path)?.state !== "running");
    const on = can.filter((v) => v.on !== false).length, every = h("input", { type: "checkbox", class: "h3d-tick", "aria-label": "Tick all", "data-on": `${on} of ${can.length}`,
      disabled: !can.length, onchange: () => this.tickAll(can, on < can.length) });
    every.checked = !!on && on === can.length;
    every.indeterminate = !!on && on < can.length;
    const old = this.videos.filter((v) => runs.get(v.path)?.state === "done" && v.on === false).length;
    this.listHead.parentElement.hidden = !n;
    this.put(this.listHead, [n > 1 ? h("label", { class: "h3d-every", title: "Tick or untick all" }, every) : null,
      h("h3", {}, plural(n, kind(this.videos)), h("small", {}, n === 1 ? (total ? clock(total) : "") : todo.length ? `${todo.length} to run${total ? `, ${lasted(total)}` : ""}` :
        left ? "" : "Tick the ones to run")),
      h("button", { type: "button", onclick: () => this.pick() }, icon("plus"), "Add"),
      old && old < n ? h("button", { type: "button", class: "h3d-quiet", title: "Take the finished ones out of the list. The files stay.", onclick: () => this.clearDone() }, "Clear finished") : null,
      h("button", { type: "button", class: "h3d-quiet", disabled: !!left, onclick: () => this.clear() }, "Clear")].filter(Boolean));
    const keep = new Set(this.videos.map((v) => v.path));
    for (const [k, row] of this.rows) if (!keep.has(k)) { row.el.remove(); this.rows.delete(k); }
    this.videos.forEach((v, i) => {
      const old = this.rows.get(v.path), r = runs.get(v.path), key = JSON.stringify([v, n > 1, v.path === this.sel, r && [r.state, r.stage, r.seconds, r.folder,
        r.state === "running" && Math.floor(live(r).share * 100)]]);
      let el = old?.el;
      if (old?.key !== key) {
        el = this.row(v, old?.img || h("img", { src: api.apiURL(`/h3depth/thumb?path=${encodeURIComponent(v.path)}`), alt: "", loading: "lazy",
          draggable: false, onerror: (e) => { e.target.style.visibility = "hidden"; } }));
        const at = old?.el.contains(document.activeElement) && document.activeElement.classList[0];
        old?.el.replaceWith(el);
        if (at) el.querySelector(`.${at}`)?.focus({ preventScroll: true });                             // the keyboard stays where it was
        this.rows.set(v.path, { el, key, img: el.querySelector("img") });
      }
      if (this.list.children[i] !== el) this.list.insertBefore(el, this.list.children[i] || null);
    });
    this.drawProgress();
  }
  row(v, img) {
    const r = runs.get(v.path), pct = r?.state === "running" ? Math.floor(live(r).share * 100) : 0;
    const [s, e] = this.range(v);
    let line = v.duration ? (this.whole(v) ? clock(v.duration) : `${tenths(s)} to ${tenths(e)}`) : v.still && v.width ? `${v.width} × ${v.height}` : "", bad = false;
    if (v.error) { line = v.error; bad = true; }
    if (r?.state === "queued") line = "Waiting";
    if (r?.state === "running") line = `${pct}%, ${r.stage[0].toLowerCase()}${r.stage.slice(1).replace("3d", "3D")}`;
    if (r?.state === "done") line = `Done in ${lasted(r.seconds)}`;
    if (r?.state === "failed") { line = "Failed"; bad = true; }
    if (r?.state === "cancelled") line = "Stopped";
    const busy = active(r), many = this.videos.length > 1, on = v.on !== false && !v.error, tick = many && r?.state !== "running" && h("input", { type: "checkbox", class: "h3d-tick",
      disabled: !!v.error, checked: on, "aria-label": `Run ${v.name}`, title: r?.state === "queued" ? "Take it out of the queue" : on ? "Runs with the next Run. Shift-click for several" : "Tick to run it. Shift-click for several",
      onclick: (x) => this.tickOne(v, tick.checked, x.shiftKey) });
    return h("li", { class: `h3d-row${r ? ` h3d-${r.state}` : ""}${many && !on && r?.state !== "done" ? " h3d-off" : ""}`, "aria-current": v.path === this.sel ? "true" : null, title: v.path },
      h("button", { type: "button", class: "h3d-pick", onclick: (x) => {
        if (many && (x.ctrlKey || x.metaKey || x.shiftKey)) return this.tickOne(v, x.shiftKey || !on, x.shiftKey);
        this.select(v.path, r?.state === "running" ? "live" : this.best(r), true);
        if (mon.on && typeof this.tab === "number") this.begin();
      } },
        img, h("b", {}, v.name), h("small", { class: bad ? "h3d-bad" : "" }, line)),
      r?.state === "running" && h("progress", { max: 100, value: pct, "aria-label": `${v.name} progress` }),
      tick,
      h("div", { class: "h3d-tools" },
        r?.state === "running" && [...runs.values()].filter(active).length > 1 ? h("button", { type: "button", class: "h3d-icon", title: "Stop this one and go on with the next",
          onclick: () => stopOne(v.path) }, icon("stop")) : null,
        r?.state === "done" && r.folder ? h("button", { type: "button", class: "h3d-icon", title: "Open the folder with the results",
          onclick: () => call("open", { path: r.folder }).catch((x) => { this.errors = [x.message]; this.render(); }) }, icon("folder")) : null,
        busy ? null : h("button", { type: "button", class: "h3d-icon", title: "Remove from the list", onclick: () => this.remove(v) }, icon("x"))));
  }
  status(path) {                             // news about one video: follow the batch unless the user chose something
    const r = runs.get(path), src = this.result.src, watching = !this.player.hidden && !this.result.paused;
    if (this.follow && this.videos.some((v) => v.path === path)) {
      if (r.state === "running" && (this.sel !== path || (r.preview && this.tab === "source" && this.opened !== r.job))) {
        if (r.preview) this.opened = r.job;                             // the live view opens by itself once per run
        this.select(path, r.preview ? "live" : "source");
      } else if (r.state === "done" && this.sel === path) this.show(this.best(r));
    } else if (this.sel === path) {
      if (r.state === "done" && this.tab === "live") this.show(this.best(r));
      else if (r.state !== "running" || (r.preview && this.views.childElementCount < 2)) this.show(this.tab);
    }
    if (this.sel === path && this.tab === "live" && r.preview && this.live.src !== r.preview) this.live.src = r.preview;
    if (watching && !this.player.hidden && this.result.src !== src) this.begin();      // made again while it played
    if (r.state === "done" && this.group === "Saved") this.findSaved();
    this.render();
  }
}
// ------------------------------------------------------------------------------------------------ this computer
const SVG = "http://www.w3.org/2000/svg", KEEP = 120;                      // seconds shown
const samples = [];
const size = (b) => (b / 2 ** 30).toFixed(1);
const METERS = [
  { name: "GPU", share: (x) => (x.gpu == null ? null : x.gpu / 100), text: (x) => `${x.gpu}%`,
    sub: (x) => [x.gpu_name?.replace("NVIDIA GeForce ", ""), x.power != null && `${Math.round(x.power)} W${x.power_max ? ` of ${Math.round(x.power_max)}` : ""}`].filter(Boolean).join(", ") },
  { name: "GPU temperature", share: (x) => (x.temp == null ? null : x.temp / 100), text: (x) => `${x.temp} °C` },
  { name: "VRAM", share: (x) => (x.vram == null ? null : x.vram / x.vram_total), text: (x) => `${size(x.vram)} of ${size(x.vram_total)} GB` },
  { name: "RAM", share: (x) => x.ram / x.ram_total, text: (x) => `${size(x.ram)} of ${size(x.ram_total)} GB`, sub: (x) => `ComfyUI uses ${size(x.own)} GB` },
  { name: "CPU", share: (x) => (x.cpu == null ? null : x.cpu / 100), text: (x) => `${Math.round(x.cpu)}%` },
];
let asking = false, asked = 0;
// the Owl3D Shift 3D monitor: a window on it shows what is selected here (shift3d.py, shift.html)
const mon = { here: false, on: false, busy: null, asked: 0 };
async function askMonitor() {
  const was = `${mon.here}${mon.on}`;
  mon.asked = Date.now();
  try { Object.assign(mon, await call("monitor")); } catch { mon.here = mon.on = false; }
  if (was !== `${mon.here}${mon.on}`) for (const p of panels) if (p.shown) p.render();
}
async function switchMonitor(panel) {
  mon.busy = mon.on ? "Stopping 3D" : "Starting 3D";
  panel.errors = [];
  if (!mon.on && !eyesOf(panel.shot().name)) {                           // open the 3D version, or show where to pick one
    const i = (runs.get(panel.sel)?.view || []).findIndex((f) => eyesOf(f.filename));
    if (i >= 0) { panel.follow = false; panel.show(i); } else if (panel.saved) { panel.follow = false; panel.show("saved"); } else panel.pickTab("Saved");
  }
  panel.render();
  if (!mon.on) await panel.tellMonitor(true);
  try { Object.assign(mon, await call("monitor", { on: !mon.on })); } catch (e) { panel.errors = [e.message]; await askMonitor(); }
  mon.busy = null;
  panel.render();
  panel.tellMonitor();
}

async function watch() {                     // once a second, while there is something to see
  const open = [...panels].filter((p) => p.shown), busy = [...runs.values()].some((r) => r.state === "running");
  if (busy) for (const p of open) p.render();
  if (open.length && !mon.busy && !document.hidden && Date.now() - mon.asked > (mon.on ? 1500 : 5000)) askMonitor();
  if (mon.on) open[0]?.tellMonitor();
  // ComfyUI keeps the readings (stats.py) as long as somebody asks now and then, so the charts don't start again after another tab
  if (asking || document.hidden || !open.length || (Date.now() - asked < 10000 && !open.some((p) => p.group === "Progress"))) return;
  asking = true;
  asked = Date.now();
  try {
    const at = samples[samples.length - 1]?.at || 0, r = await call(`stats?since=${at}`);
    if (!r.first || r.first > at + 3000) samples.length = 0;            // a break: only what came after it
    samples.push(...r.samples);
    while (samples.length && samples[0].at < samples[samples.length - 1].at - KEEP * 1000) samples.shift();
  } catch { samples.length = 0; }
  asking = false;
  for (const p of open) if (p.group === "Progress") p.drawMeters();
}
// ------------------------------------------------------------------------------------------------ model files
async function checkFiles() {
  try { files = (await call("models")).files; } catch { files = []; }  // opened from another computer: nothing to offer
  for (const p of panels) p.sync();
}
async function fetchFile(key, stop) {
  const f = files.find((x) => x.key === key);
  if (!f || (!stop && (f.state === "running" || !f.can))) return;
  if (!stop) Object.assign(f, { state: "running", stage: "Connecting" });
  for (const p of panels) p.fetches();
  try { await call("download", { key, stop: !!stop }); } catch (e) { Object.assign(f, { state: "failed", error: e.message }); }
  for (const p of panels) p.fetches();
}
async function filesChanged() {              // a new model file: refresh the lists, and pick it where the node had nothing usable
  await app.refreshComboInNodes?.();
  try { info = await call("info"); } catch { /* keep */ }
  const mine = { unet_name: /ref2va/i, vae_name: /h3_video_vae/i, lora_name: /h3_depth_d(?:[89]|\d\d)/i, depth_head: /h3_depth_head_c_/i, inpaint_model: /\.(?:pth|safetensors)$/i };
  for (const p of panels) {
    for (const [name, like] of Object.entries(mine)) {
      const w = p.w(name), all = typeof w.options.values === "function" ? w.options.values() : w.options.values || [];
      const hit = all.find((x) => like.test(x));
      if (hit && !all.includes(w.value)) p.set(name, hit);
    }
    p.sync();
  }
  await checkFiles();
}
const redraw = () => { for (const p of panels) if (p.shown) p.render(); };

// ------------------------------------------------------------------------------------------------ running
const post = (path, body) => api.fetchApi(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const mine = (j) => Object.values(j[2] || {}).some((n) => n.class_type === TYPE);
const pathsOf = (j) => Object.values(j[2] || {}).filter((n) => n.class_type === TYPE).flatMap((n) => String(n.inputs?.source ?? "").split("\n")
  .filter((l) => l.trim() && !l.startsWith("# ")).map((l) => l.split("\t")[0]));
function unqueue(path) {                     // back to what it was before it waited
  const r = runs.get(path);
  if (r?.state !== "queued") return;
  if (r.was) runs.set(path, r.was); else runs.delete(path);
  if (r.id) post("/queue", { delete: [r.id] }).catch(() => {});
}
async function stopOne(path) {
  const q = await (await api.fetchApi("/queue")).json();
  for (const j of (q.queue_running || []).filter((x) => pathsOf(x).some((p) => sameFile(p, path)))) await post("/interrupt", { prompt_id: j[1] });
}
async function stopAll() {
  for (const [path, r] of [...runs]) if (r.state === "queued") unqueue(path);       // first, so a batch being queued stops too
  const q = await (await api.fetchApi("/queue")).json(), ids = (q.queue_pending || []).filter(mine).map((j) => j[1]);
  if (ids.length) await post("/queue", { delete: ids });
  for (const j of (q.queue_running || []).filter(mine)) await post("/interrupt", { prompt_id: j[1] });
  redraw();
}
function finished(path, ended) {             // a video that is ready isn't run again unless it is ticked again
  let there = false;
  for (const p of panels) for (const v of p.videos) if (sameFile(v.path, path)) {
    there = true;
    if (v.on !== false) { v.on = false; p.commit(); }
  }
  if (!there) late.add(path.toLowerCase());
  try { localStorage.setItem("h3depth.seen", String(Math.max(ended || 0, +localStorage.getItem("h3depth.seen") || 0))); } catch { /* private window */ }
}
async function restore() {                   // the page was opened again, or ComfyUI was gone for a moment: how far is everything?
  let got, q, seen = 0;
  try { [got, q] = await Promise.all([call("runs"), api.fetchApi("/queue").then((r) => r.json())]); } catch { return; }
  try { seen = +localStorage.getItem("h3depth.seen") || 0; } catch { /* private window */ }
  const working = (q.queue_running || []).filter(mine), waits = (q.queue_pending || []).filter(mine), now = new Set([...working, ...waits].flatMap(pathsOf).map((p) => p.toLowerCase()));
  if (now.size && ![...runs.values()].some(active)) batch++;
  for (const [path, r] of [...runs]) if (active(r) && !now.has(path.toLowerCase())) {
    if (r.state === "queued") { if (r.id) unqueue(path); } else r.state = "cancelled";                  // without an id it is just being queued
  }
  for (const { age, ...r } of got.runs) {
    const old = runs.get(r.path);
    if (r.state === "running" && !working.length) r.state = "cancelled";
    if (old && old.state === r.state && r.state !== "running" && (r.ended || 0) <= (old.ended || 0)) continue;
    if (old?.state === "queued" && r.state !== "running") continue;
    runs.set(r.path, { ...old, ...r, at: performance.now() - age * 1000, batch: r.state === "running" ? batch : old?.batch, job: old?.job || ++jobs });
    if (r.state === "done" && r.ended > seen) finished(r.path, r.ended);
  }
  for (const j of waits) for (const path of pathsOf(j)) {
    const { was, ...old } = runs.get(path) || {};
    if (!active(old)) runs.set(path, { state: "queued", id: j[1], batch, view: old.view, files: old.files, was: old.state ? old : null });
  }
  redraw();
}
let turn = Promise.resolve();
let lastId = null;                           // ComfyUI's number for the job queued last
let refused = "";                            // why ComfyUI would not start the last job, in its own words
function why(e) {
  const r = e?.response || {}, first = Object.values(r.node_errors || {}).flatMap((n) => n.errors || [])[0];
  return first ? [first.details, first.message].filter(Boolean)[0] : r.error?.message || e?.message || "";
}
function hookRun() {
  const run = app.queuePrompt.bind(app), send = api.queuePrompt.bind(api);
  api.queuePrompt = (...a) => send(...a).then((r) => { lastId = r?.prompt_id ?? null; return r; }, (e) => { refused = why(e); throw e; });
  app.queuePrompt = (number, count = 1, options) => {
    const nodes = (app.rootGraph || app.graph)?._nodes?.filter((n) => n.type === TYPE && n.mode === 0) || [];
    const panel = nodes.length === 1 ? nodes[0].h3d : null;
    if (panel && !panel.videos.length && !panel.busy) {
      panel.errors = ["Add a video, a picture or a folder first."];
      panel.render();
      return Promise.resolve(false);
    }
    if (!panel) return run(number, count, options);
    const go = async () => {                 // one job per video, in the list's order (reversed for "run first")
      let files = panel.todo(), ok = true;
      panel.errors = files.length ? [] : [[...runs.values()].some(active) ? "Everything ticked is in the queue already." : "Tick a video or picture to run it."];
      if (files.length && ![...runs.values()].some(active)) batch++;
      for (const { path } of files) {        // the last results are still there to watch
        const { was, ...old } = runs.get(path) || {};
        runs.set(path, { state: "queued", batch, view: old.view, files: old.files, was: old.state ? old : null });
      }
      redraw();
      if (!files.length) return false;
      if (number === -1) files = files.reverse();
      for (const v of files) {
        const f = v.path;
        if (runs.get(f)?.state !== "queued") continue;                  // unticked or stopped meanwhile
        lastId = null;
        current = panel.line(v);
        refused = "";
        let fine = false;
        try { fine = await run(number, count, options); } finally {
          current = null;
          const r = runs.get(f);
          if (fine && active(r)) r.id = lastId; else if (fine && lastId && r?.state !== "done" && r?.state !== "failed") post("/queue", { delete: [lastId] }).catch(() => {});
          if (!fine) { ok = false; if (runs.get(f)?.state === "queued") runs.set(f, { state: "failed", error: refused || "ComfyUI could not start it." }); }
        }
        redraw();
      }
      return ok;
    };
    return (turn = turn.catch(() => {}).then(go));
  };
}

// a video or folder dropped anywhere on the app; in the graph only on the panel, so ComfyUI's own drops still work
function target(e) {
  const shown = [...panels].filter((p) => p.shown);
  return shown.find((p) => p.ui.contains(e.target)) || shown.find((p) => p.full || p.el.closest("[data-testid='linear-widgets']"));
}
function hookDrop() {
  let off = 0;
  const over = (p) => { for (const q of panels) if (!!q.over !== (q === p)) { q.over = q === p; if (q.shown) q.render(); } };
  window.addEventListener("dragover", (e) => {
    const items = [...(e.dataTransfer?.items || [])].filter((i) => i.kind === "file");
    const p = items.some((i) => i.type === "" || /^(video|image)\//.test(i.type)) && !document.querySelector(".h3d-dialog") && target(e);
    if (!p) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    e.dataTransfer.dropEffect = "copy";
    over(p);
    clearTimeout(off);
    off = setTimeout(() => over(null), 250);
  }, true);
  window.addEventListener("drop", (e) => {
    const p = target(e), items = p && e.dataTransfer ? readDrop(e.dataTransfer) : [];
    over(null);
    if (!items.length) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    p.drop(items);
  }, true);
}

app.registerExtension({
  name: "h3depth.panel",
  async setup() {
    hookRun();
    hookDrop();
    api.addEventListener("h3depth.status", ({ detail }) => {
      const old = runs.get(detail.path);
      detail.at = performance.now();
      runs.set(detail.path, detail.state === "running" && old?.state !== "running" ? { view: old?.view, files: old?.files, id: old?.id, batch: old?.batch ?? batch, ...detail, job: ++jobs } : { ...old, ...detail });
      if (detail.state === "done") finished(detail.path, detail.ended);
      for (const p of panels) if (p.shown) p.status(detail.path);
    });
    api.addEventListener("b_preview_with_metadata", ({ detail }) => {      // the live depth, drawn after every part
      const mine1 = [...panels].filter((p) => String(detail.displayNodeId ?? detail.nodeId) === String(p.node.id));
      if (mine1.length) for (const [path, r] of runs) if (r.state === "running") {
        const old = r.preview;
        r.preview = URL.createObjectURL(detail.blob);
        for (const p of mine1) if (p.shown) p.status(path);
        if (old) setTimeout(() => URL.revokeObjectURL(old), 1000);
      }
    });
    api.addEventListener("h3depth.download", ({ detail }) => {
      const f = files.find((x) => x.key === detail.key);
      if (f) Object.assign(f, detail);
      if (detail.state === "done") filesChanged(); else for (const p of panels) p.fetches();
    });
    api.addEventListener("h3depth.swap", ({ detail }) => {
      for (const r of runs.values()) if (r.swaps && (r.files || []).includes(detail.path) && base(detail.path) in r.swaps) r.swaps[base(detail.path)] = detail.done;
      for (const p of panels) {
        if (p.saved?.path === detail.path && p.saved.swaps) p.saved.swaps[p.saved.name] = detail.done;
        if (p.shown && (typeof p.tab === "number" || p.tab === "saved")) p.show(p.tab);
      }
    });
    setInterval(watch, 1000);
    setInterval(() => { for (const p of panels) p.place(); }, 500);        // builder and sidebar changes send no event
    for (const ev of ["execution_error", "execution_interrupted"]) api.addEventListener(ev, () => {
      for (const r of runs.values()) if (r.state === "running") r.state = "cancelled";
      redraw();
    });
    api.addEventListener("reconnected", restore);
    restore();
    try { info = await call("info"); } catch { info = null; }
    for (const p of panels) p.sync();
    await checkFiles();
    window.addEventListener("focus", async () => {                         // back from the download page: put there by hand?
      const n = files.length;
      if (!files.some((f) => f.state !== "running")) return;
      await checkFiles();
      if (files.length < n) filesChanged();
    });
  },
  nodeCreated(node) {
    if (node.comfyClass === "H3LoadVideo" || node.comfyClass === "H3LoadImage") {
      const say = (severity, detail) => app.extensionManager?.toast?.add({ severity, summary: "H3Depth", detail, life: 8000 });
      const b = node.addWidget("button", "Allow a folder", null, async () => {
        say("info", WINDOW);
        try { const f = await allow({ start: String(node.widgets.find((w) => w.name === "path_override")?.value || "") }); if (f) say("success", `H3Depth may use ${f}`); }
        catch (e) { say("error", e.message); }
      }, { serialize: false });
      b.serialize = false;
      b.tooltip = "For path_override: H3Depth only reads files in ComfyUI's folders and in folders you allow";
    }
    if (node.comfyClass !== TYPE) return;
    for (const w of node.widgets) {          // shown by the panel instead
      w.hidden = true;
      w.options = Object.assign(w.options || {}, { hidden: true });
      w.computeSize = () => [0, -4];
    }
    const src = node.widgets.find((w) => w.name === "source");
    src.serializeValue = () => current ?? src.value;
    const panel = (node.h3d = new Panel(node));
    const w = node.addDOMWidget("panel", "H3DEPTH_PANEL", panel.el, { serialize: false, hideOnZoom: false,
      getValue: () => "", setValue: () => {}, getMinHeight: () => 620 });
    w.serialize = false;
    w.label = "H3Depth";
    node.setSize([Math.max(node.size[0], 460), Math.max(node.size[1], 900)]);
    const conf = node.onConfigure;
    node.onConfigure = function () { conf?.apply(this, arguments); panel.refresh(); };
    const gone = node.onRemoved;
    node.onRemoved = function () { gone?.apply(this, arguments); panels.delete(panel); panel.watch?.disconnect(); panel.page?.remove(); };
    panel.playing();
    panel.select(null);
  },
});
