/* nextcuda · Nemotron-Labs-Image: the image server's page for this one model (glue/serve image.rs serves it when the
 * engine loaded is nemotron-labs-image). What sets the model apart is shown as it works: a 30B-A3B language model
 * writes the picture's 16 x 16 patches as codes, row by row, and the L24SQ decoder makes the pixels - so the size is a
 * grid of codes (the release's four sizes, or any multiple of 16 within its 4,256-code budget), there are no steps,
 * guidance or negative prompt, only the draw's temperature and top-p, and the picture grows top to bottom while it is
 * drawn (the server decodes the rows so far every few rows: progress.preview).
 *
 * Talks only to the image server's own routes (its typed client, src/gen/routes.ts): info, progress, history, cancel
 * and OpenAI's /v1/images/generations with the engine's options (temperature, top-p, preview-every). */
import { init } from "../../vendor/snabbdom/init.js";
import { attributesModule } from "../../vendor/snabbdom/modules/attributes.js";
import { classModule } from "../../vendor/snabbdom/modules/class.js";
import { eventListenersModule } from "../../vendor/snabbdom/modules/eventlisteners.js";
import { propsModule } from "../../vendor/snabbdom/modules/props.js";
import { styleModule } from "../../vendor/snabbdom/modules/style.js";
import type { VNode } from "../../vendor/snabbdom/vnode.js";
import { jsx } from "./jsx.js";
import { routes } from "./gen/routes.js";
import type { HistoryEntry, Info, Progress } from "./gen/routes.js";

const r = routes();
const PATCH = 16;
/** the release's budget less the row markers (image/nemotronimage: MAX_CODES) */
const MAX_CODES = 4352 - 96;
/** the release's recommended sizes (README: Image resolutions) */
const SIZES: [number, number, string][] = [[1024, 1024, "square"], [1184, 880, "landscape"], [1248, 832, "wide"], [880, 1184, "portrait"]];
const EXAMPLES = [
  "A cinematic photograph of a red fox in a snowy pine forest at dawn.",
  "An infographic poster titled \"How Bees Make Honey\" with four numbered steps, flat illustration, warm yellow palette.",
  "A neon sign reading \"OPEN LATE\" in a rainy alley at night, reflections on wet cobblestones.",
  "A watercolor map of an imaginary island with a lighthouse, a harbor town and a mountain lake, labelled in hand lettering.",
];

/** a path the server made absolute kept to its path, relative to the page (it works through the front door too) */
function here(u: string): string {
  if (/^(data|blob):/.test(u)) return u;
  const p = /^https?:\/\//.test(u) ? new URL(u).pathname : u;
  return p.startsWith("/") ? p.slice(1) : p;
}

interface Made { url: string; prompt: string; seed: number; width: number; height: number; seconds?: number | null; created?: number | null }

const KEEP = "nli-form";
const saved = (() => { try { return JSON.parse(localStorage.getItem(KEEP) || "{}"); } catch { return {}; } })();
const form = {
  prompt: String(saved.prompt ?? ""),
  width: Number(saved.width) || 1024,
  height: Number(saved.height) || 1024,
  temperature: Number(saved.temperature ?? 0.9),
  topP: Number(saved.topP ?? 1),
  seed: saved.seed === null || saved.seed === undefined ? null as number | null : Number(saved.seed),
  n: Number(saved.n) || 1,
  previewEvery: Number(saved.previewEvery ?? 8),
};
const st = {
  info: null as Info | null,
  progress: null as Progress | null,
  history: [] as Made[],
  busy: false,
  error: "",
  status: "",
  started: 0,
  results: [] as Made[],
  big: null as Made | null,
};

function keep() {
  try { localStorage.setItem(KEEP, JSON.stringify(form)); } catch { /* a private window: not kept */ }
}

const patch = init([attributesModule, propsModule, classModule, styleModule, eventListenersModule]);
let tree: VNode | Element = document.getElementById("app") as Element;
let queued = false;
function render() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; tree = patch(tree, App() as VNode); });
}

const grid = () => ({ gh: Math.round(form.height / PATCH), gw: Math.round(form.width / PATCH) });
const codes = () => grid().gh * grid().gw;
const sizeOk = () => form.width % PATCH === 0 && form.height % PATCH === 0 && form.width >= 256 && form.height >= 256 && form.width <= 1536 && form.height <= 1536 && codes() <= MAX_CODES;

async function pollInfo() {
  try { st.info = await r.info(); } catch { /* the server is starting */ }
  render();
  setTimeout(pollInfo, st.info && !st.info.loading ? 20000 : 1500);
}

async function pollProgress() {
  try { st.progress = await r.progress(); } catch { /* transient */ }
  render();
  setTimeout(pollProgress, st.busy || st.progress?.busy ? 500 : 3000);
}

async function refreshHistory() {
  try {
    const h = await r.history();
    st.history = h.data.filter((e: HistoryEntry) => !e.kind && e.url).map((e: HistoryEntry) => ({
      url: here(e.url ?? ""), prompt: e.prompt, seed: e.seed ?? 0, width: e.width ?? 0, height: e.height ?? 0, seconds: e.seconds, created: e.created,
    }));
  } catch { /* transient */ }
  render();
}

async function generate() {
  if (st.busy || !form.prompt.trim() || !sizeOk() || !st.info || st.info.loading) return;
  keep();
  st.busy = true;
  st.error = "";
  st.status = "";
  st.started = performance.now();
  st.results = [];
  render();
  try {
    const options: Record<string, string> = { temperature: String(form.temperature), "top-p": String(form.topP), "preview-every": String(form.previewEvery) };
    const j: any = await r.generations({
      model: st.info.model, prompt: form.prompt.trim(), n: form.n, size: `${form.width}x${form.height}`, response_format: "url",
      ...(form.seed !== null ? { seed: form.seed } : {}), options,
    } as any);
    st.results = (j.data ?? []).filter((d: any) => d.url).map((d: any) => ({
      url: here(d.url), prompt: form.prompt.trim(), seed: d.seed ?? 0, width: d.width ?? form.width, height: d.height ?? form.height, seconds: j.nextsycl?.seconds,
    }));
    st.status = `done in ${(j.nextsycl?.seconds ?? (performance.now() - st.started) / 1000).toFixed(1)} s`;
    void refreshHistory();
  } catch (e: any) {
    st.error = e?.message || String(e);
  }
  st.busy = false;
  render();
}

async function cancel() {
  try { await r.cancel({}); } catch { /* nothing running */ }
}

const fmt = (s: number) => (s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${s.toFixed(0)} s`);

/** The grid as it is drawn: a box a row, the rows done filled, the picture so far over them once the server shows one */
function Drawing(): VNode | null {
  const p = st.progress;
  const running = st.busy || !!p?.busy;
  if (!running) return null;
  const pics = p?.pictures ?? form.n;
  const of = p?.of ?? 0;
  const per = of / Math.max(1, pics);
  const at = p?.at ?? 0;
  const pic = p?.picture ?? 1;
  const rowsDone = per ? at - (pic - 1) * per : 0;
  const { gh, gw } = grid();
  const secs = p?.seconds ?? (performance.now() - st.started) / 1000;
  const rate = at && secs ? (at * gw) / secs : 0;
  const left = rate && of ? ((of - at) * gw) / rate : 0;
  const stage = p?.loading ? "loading the model" : !at ? (p?.busy ? "reading the prompt" : "starting") : `picture ${pic} of ${pics} · row ${rowsDone} of ${gh}`;
  return (
    <section class="drawing">
      <div class="dhead">
        <b>{stage}</b>
        <span class="dim">{at ? `${rate.toFixed(0)} codes/s · ${fmt(secs)} so far${left ? ` · about ${fmt(left)} left` : ""}` : `${fmt(secs)}`}</span>
        <button class="ghost" on={{ click: cancel }}>Stop</button>
      </div>
      <div class="canvas" style={{ aspectRatio: `${form.width} / ${form.height}` }}>
        <div class="rows" style={{ gridTemplateRows: `repeat(${gh}, 1fr)` }}>
          {Array.from({ length: gh }, (_, i) => <div class={{ grow: true, done: i < rowsDone, now: i === rowsDone }} />)}
        </div>
        {p?.preview ? (
          <img class="partial" attrs={{ src: p.preview, alt: "the picture so far" }}
            style={{ height: `${(100 * (p.preview_at ? p.preview_at - (pic - 1) * per : rowsDone)) / gh}%` }} />
        ) : null}
      </div>
      <div class="bar"><div class="fill" style={{ width: `${of ? (100 * at) / of : 2}%` }} /></div>
      <p class="dim small">{`${gh} rows of ${gw} codes (${gh * gw} in all), each one of 196,560 - the picture shows as it is drawn, decoded every ${form.previewEvery || "-"} rows.`}</p>
    </section>
  );
}

function Form(): VNode {
  const { gh, gw } = grid();
  const loading = !st.info || !!st.info.loading;
  const set = (k: keyof typeof form, v: any) => { (form as any)[k] = v; keep(); render(); };
  return (
    <section class="form">
      <label class="lbl">What to draw</label>
      <textarea attrs={{ rows: 5, placeholder: "Describe the picture: the objects, their colors and number, any text in it, the light and the background." }}
        props={{ value: form.prompt }} on={{ input: (e: Event) => set("prompt", (e.target as HTMLTextAreaElement).value),
          keydown: (e: KeyboardEvent) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) void generate(); } }} />
      <div class="examples">
        {EXAMPLES.map((x) => <button class="chip" attrs={{ title: x }} on={{ click: () => set("prompt", x) }}>{x.split(/[,.]/)[0]!.slice(0, 38)}</button>)}
      </div>
      <label class="lbl">Size <span class="dim">{`· ${gw} × ${gh} patches = ${gw * gh} codes${sizeOk() ? "" : " - over the budget or not a multiple of 16"}`}</span></label>
      <div class="sizes">
        {SIZES.map(([w, h, name]) => (
          <button class={{ size: true, on: form.width === w && form.height === h }} on={{ click: () => { form.width = w; form.height = h; keep(); render(); } }}>
            <span class="shape" style={{ width: `${(36 * w) / 1248}px`, height: `${(36 * h) / 1248}px` }} />
            <span>{`${w}×${h}`}</span><small>{name}</small>
          </button>
        ))}
        <span class="custom">
          <input attrs={{ type: "number", step: 16, min: 256, max: 1536, "aria-label": "width" }} props={{ value: String(form.width) }}
            on={{ change: (e: Event) => set("width", Math.round(Number((e.target as HTMLInputElement).value) / 16) * 16) }} />
          ×
          <input attrs={{ type: "number", step: 16, min: 256, max: 1536, "aria-label": "height" }} props={{ value: String(form.height) }}
            on={{ change: (e: Event) => set("height", Math.round(Number((e.target as HTMLInputElement).value) / 16) * 16) }} />
        </span>
      </div>
      <div class="knobs">
        <label>Temperature <b>{form.temperature.toFixed(2)}</b>
          <input attrs={{ type: "range", min: 0, max: 1.5, step: 0.05 }} props={{ value: String(form.temperature) }}
            on={{ input: (e: Event) => set("temperature", Number((e.target as HTMLInputElement).value)) }} />
          <small class="dim">0.9 is the release's; lower is safer and plainer, 0 always takes the likeliest code</small>
        </label>
        <label>Top-p <b>{form.topP.toFixed(2)}</b>
          <input attrs={{ type: "range", min: 0.5, max: 1, step: 0.01 }} props={{ value: String(form.topP) }}
            on={{ input: (e: Event) => set("topP", Number((e.target as HTMLInputElement).value)) }} />
          <small class="dim">1 draws from every code (the release's); lower drops the unlikely ones</small>
        </label>
        <label>Seed
          <span class="seed">
            <input attrs={{ type: "number", placeholder: "random" }} props={{ value: form.seed === null ? "" : String(form.seed) }}
              on={{ change: (e: Event) => { const v = (e.target as HTMLInputElement).value; set("seed", v === "" ? null : Number(v)); } }} />
            <button class="ghost" attrs={{ title: "a new random seed" }} on={{ click: () => set("seed", Math.floor(Math.random() * 1e6)) }}>⟳</button>
            <button class="ghost" attrs={{ title: "random each time" }} on={{ click: () => set("seed", null) }}>∅</button>
          </span>
        </label>
        <label>Pictures
          <span class="seg">{[1, 2, 3, 4].map((k) => <button class={{ on: form.n === k }} on={{ click: () => set("n", k) }}>{String(k)}</button>)}</span>
        </label>
        <label>Preview every
          <span class="seg">{[[4, "4 rows"], [8, "8"], [16, "16"], [0, "off"]].map(([k, l]) => <button class={{ on: form.previewEvery === k }} on={{ click: () => set("previewEvery", k) }}>{String(l)}</button>)}</span>
        </label>
      </div>
      <div class="go">
        <button class="primary" attrs={{ disabled: st.busy || loading || !form.prompt.trim() || !sizeOk(), title: "Ctrl+Enter" }} on={{ click: () => void generate() }}>
          {st.busy ? "Drawing…" : loading ? "Loading the model…" : form.n > 1 ? `Draw ${form.n} pictures` : "Draw"}
        </button>
        <span class="dim">{st.error ? "" : st.status}</span>
        {st.error ? <span class="err">{st.error}</span> : null}
      </div>
    </section>
  );
}

function Shot(m: Made): VNode {
  return (
    <figure class="shot">
      <img attrs={{ src: m.url, alt: m.prompt, loading: "lazy" }} on={{ click: () => { st.big = m; render(); } }} />
      <figcaption>
        <span class="p" attrs={{ title: m.prompt }}>{m.prompt}</span>
        <span class="dim">{`${m.width}×${m.height} · seed ${m.seed}${m.seconds ? ` · ${m.seconds.toFixed(0)} s` : ""}`}</span>
        <button class="ghost" attrs={{ title: "this prompt and seed in the form" }} on={{ click: () => { form.prompt = m.prompt; form.seed = m.seed; form.width = m.width || form.width; form.height = m.height || form.height; keep(); render(); } }}>reuse</button>
      </figcaption>
    </figure>
  );
}

function App(): VNode {
  const i = st.info;
  return (
    <div class="page">
      <header>
        <h1>Nemotron-Labs-Image <span class="dim">30B-A3B</span></h1>
        <span class={{ pill: true, warn: !!i?.loading }}>{!i ? "connecting…" : i.loading ? "loading the model" : `ready · ${i.model}`}</span>
        <span class="pill nc" attrs={{ title: i?.license_note || "NVIDIA One-Way Noncommercial License" }}>non-commercial</span>
      </header>
      <p class="about dim">
        An autoregressive image model: Nemotron 3 Nano's hybrid 30B-A3B (Mamba-2, 128 experts with 6 a token, attention) writes the picture's
        16 × 16 patches as codes, a row at a time - each code one of the Leech lattice's 196,560 shortest vectors - and the L24SQ ViT decoder turns the
        grid into pixels. No steps and no guidance: a picture is as many tokens as it has patches (1024 × 1024: 4,096).
      </p>
      {Form()}
      {Drawing()}
      {st.results.length ? <section><h2>Just made</h2><div class="grid">{st.results.map(Shot)}</div></section> : null}
      <section>
        <h2>Made here</h2>
        {st.history.length ? <div class="grid">{st.history.map(Shot)}</div> : <p class="dim">Nothing yet.</p>}
      </section>
      {st.big ? (
        <div class="lightbox" on={{ click: () => { st.big = null; render(); } }}>
          <img attrs={{ src: st.big.url, alt: st.big.prompt }} />
          <p>{st.big.prompt}</p>
        </div>
      ) : null}
    </div>
  );
}

void pollInfo();
void pollProgress();
void refreshHistory();
addEventListener("keydown", (e) => { if (e.key === "Escape" && st.big) { st.big = null; render(); } });
