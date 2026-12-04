/** The page: a clip, the mask painted on its first frame, the settings, the run, and each result beside its source. */
import { jsx } from "../jsx.js";
import { cancel, run, setClip, setMaskPicture } from "../actions.js";
import * as mask from "../mask.js";
import { render, saveForm, state } from "../state.js";
import { Spinner } from "./Spinner.js";
import type { VNode } from "../../../vendor/snabbdom/vnode.js";

function Header() {
  const i = state.info;
  const g = state.gpu;
  const busy = state.busy || !!state.progress?.busy;
  return (
    <div class="top">
      <h1>Video inpainting</h1>
      <div class="pill">
        <span class={{ dot: true, busy, off: !i || !!i.loading }} />
        <span><b>{i?.model ?? "…"}</b>{i?.loading ? " loading" : ""}</span>
        {g ? <span class="sep">|</span> : null}
        {g ? <span>{g.name} <b>{Math.round(g.vram_used_mb / 1024 * 10) / 10}</b>/{Math.round(g.vram_total_mb / 1024)} GB</span> : null}
      </div>
    </div>
  );
}

function ClipInput() {
  const pick = (e: Event) => {
    const f = (e.target as HTMLInputElement).files;
    if (f) void setClip(f);
  };
  return (
    <label class={{ drop: true, on: state.dragging }}
      on={{
        dragover: (e: DragEvent) => { e.preventDefault(); if (!state.dragging) { state.dragging = true; render(); } },
        dragleave: () => { state.dragging = false; render(); },
        drop: (e: DragEvent) => { e.preventDefault(); state.dragging = false; if (e.dataTransfer?.files.length) void setClip(e.dataTransfer.files); },
      }}>
      <input attrs={{ type: "file", accept: "video/*", hidden: true }} on={{ change: pick }} />
      {state.clip ? `${state.clip.name} - ${state.clip.width} x ${state.clip.height}, ${state.clip.seconds.toFixed(1)} s (choose another)` : "Drop a clip here, or click to choose one (MP4, MOV, WebM; a few seconds is plenty for a try)"}
    </label>
  );
}

function Painter() {
  if (!state.clip) return null;
  const toClip = (e: PointerEvent): [number, number] => {
    const c = e.target as HTMLCanvasElement;
    const r = c.getBoundingClientRect();
    return [(e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height];
  };
  const radius = (c: HTMLCanvasElement) => state.form.brush / 2 * c.width / c.getBoundingClientRect().width;
  return (
    <div>
      <p class="hint">Paint over what to remove (red). The mask holds for every frame: cover where it moves too.</p>
      <div class="painter">
        <canvas key="painter" hook={{ insert: (v: VNode) => mask.attach(v.elm as HTMLCanvasElement) }}
          on={{
            pointerdown: (e: PointerEvent) => {
              const c = e.target as HTMLCanvasElement;
              c.setPointerCapture(e.pointerId);
              const [x, y] = toClip(e);
              mask.stroke(x, y, radius(c), state.erase, true);
            },
            pointermove: (e: PointerEvent) => {
              if (!(e.buttons & 1)) return;
              const c = e.target as HTMLCanvasElement;
              const [x, y] = toClip(e);
              mask.stroke(x, y, radius(c), state.erase, false);
            },
            pointerup: () => mask.lift(),
            pointercancel: () => mask.lift(),
          }} />
      </div>
      {state.maskClip ? <p class="stage">mask clip: <b>{state.maskClip.name}</b> (frame for frame; the painting is not used) <button class="tbtn" on={{ click: () => { state.maskClip = null; render(); } }}>use the painting</button></p> : null}
      <div class="tools">
        <label>brush <input attrs={{ type: "range", min: 6, max: 200 }} props={{ value: String(state.form.brush) }}
          on={{ input: (e: Event) => { state.form.brush = Number((e.target as HTMLInputElement).value); saveForm(); render(); } }} /> {state.form.brush}px</label>
        <button class={{ tbtn: true, on: !state.erase }} on={{ click: () => { state.erase = false; render(); } }}>paint</button>
        <button class={{ tbtn: true, on: state.erase }} on={{ click: () => { state.erase = true; render(); } }}>erase</button>
        <button class="tbtn" on={{ click: () => mask.clear() }}>clear</button>
        <label class="tbtn" attrs={{ title: "a picture (white = remove) for every frame, or a mask clip frame for frame with this one" }}>mask picture or clip…<input attrs={{ type: "file", accept: "image/*,video/*", hidden: true }}
          on={{ change: (e: Event) => { const f = (e.target as HTMLInputElement).files; if (f) void setMaskPicture(f); } }} /></label>
      </div>
    </div>
  );
}

function num(label: string, key: "raftIter" | "dilation" | "subvideo", min: number, max: number, title: string) {
  return (
    <label attrs={{ title }}>{label} <input attrs={{ type: "number", min, max }} props={{ value: String(state.form[key]) }}
      on={{ change: (e: Event) => { state.form[key] = Math.max(min, Math.min(max, Number((e.target as HTMLInputElement).value) || min)); saveForm(); render(); } }} /></label>
  );
}

function Run() {
  if (!state.clip) return null;
  const p = state.progress;
  const at = p?.busy ? p.at ?? 0 : 0;
  const of = p?.busy ? p.of ?? 0 : 0;
  const secs = state.started ? (Date.now() - state.started) / 1000 : 0;
  return (
    <div>
      <div class="row">
        {num("RAFT iterations", "raftIter", 1, 40, "the optical flow's refinement steps (20: ProPainter's; fewer is faster)")}
        {num("mask grow (px)", "dilation", 0, 64, "the mask grown by this much before use (4: ProPainter's)")}
        {num("sub-video", "subvideo", 2, 400, "frames per flow-completion piece; also how far back and ahead references reach (80)")}
      </div>
      <div class="row">
        <button attrs={{ id: "go", disabled: state.busy || !state.info?.inpaints_clips }} on={{ click: () => void run() }}>
          {state.busy ? "Inpainting…" : "Remove it"}
        </button>
        {state.busy ? <button class="tbtn" on={{ click: () => void cancel() }}>stop</button> : null}
        {state.busy ? <span class="stage">{of ? `frame ${at} of ${of}` : "uploading and starting (the first frames come out after the first ~90 are read)"} · {secs.toFixed(0)} s</span> : null}
      </div>
      {state.busy ? <div class="bar"><div class="fill" style={{ width: of ? `${Math.min(100, at / of * 100)}%` : "2%" }} /></div> : null}
      {state.busy && !of ? <Spinner label="working" small={true} /> : null}
    </div>
  );
}

function Results() {
  if (!state.made.length) return null;
  return (
    <div>
      {state.made.map((m) => (
        <div class="result" key={m.name}>
          <div class="pair">
            <figure><figcaption>before</figcaption><video attrs={{ src: m.source, controls: true, muted: true, loop: true, playsinline: true }} /></figure>
            <figure><figcaption>after</figcaption><video attrs={{ src: m.url, controls: true, muted: true, loop: true, playsinline: true }} /></figure>
          </div>
          <div class="meta">{m.frames} frames in {m.seconds.toFixed(1)} s ({m.fps_done.toFixed(2)} frames/s){m.wh ? `, ${m.wh.toFixed(1)} Wh` : ""} · region {m.crop} · <a attrs={{ href: m.url, download: m.name }}>download</a></div>
        </div>
      ))}
    </div>
  );
}

export function App() {
  const i = state.info;
  return (
    <div>
      <Header />
      {i && !i.loading && !i.inpaints_clips ? <p class="err">{i.model} does not inpaint clips: load propainter on this server.</p> : null}
      <ClipInput />
      <Painter />
      <Run />
      {state.error ? <pre>{state.error}</pre> : null}
      <Results />
      <p class="hint">ProPainter fills what the mask covers from the frames where it is uncovered (flow-guided propagation and a video transformer). It shines on things that move or that the camera moves past; something that never moves leaves nothing to fill from. Only the region round the mask goes through the model; the rest of each frame is the source's.</p>
    </div>
  );
}
