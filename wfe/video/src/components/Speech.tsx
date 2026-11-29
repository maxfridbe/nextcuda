/** The Speech tab: a prompt-only speech (the studio's spoken.rs). The words are cut at sentence ends into clips, H3
 *  says each clip's words itself in the voice described, and every clip starts and ends on the same picture - the way
 *  hardac1's Goodnight Borg narration and Picard speech take 3 were made, none of them drifting.
 *
 *  The form shows the clips as the words are typed (speech.plan); Make queues them as one project (speech.make), whose
 *  clips are then on the Jobs tab. The speeches made are listed below the form, each a link to its project. */
import { jsx } from "../jsx.js";
import { api, rpc } from "../api.js";
import { navigate } from "../router.js";
import { refresh, render, state } from "../state.js";
import type { SpeechPlan, SpeechRecipe, SpeechReq } from "../gen/studio.js";

const CANVASES: [number, number, string][] = [
  [768, 576, "768x576 (4:3, as Goodnight Borg)"],
  [1024, 576, "1024x576 (16:9)"],
  [1344, 768, "1344x768 (16:9, slower)"],
  [576, 768, "576x768 (portrait)"],
];

interface Form {
  project: string;
  words: string;
  speaker: string;
  setting: string;
  background: string;
  stays: string;
  expression: string;
  voice: string;
  soundscape: string;
  pronoun: string;
  /** the uploaded picture's name in the clips directory ("" = clip 1 from the prompt alone, the rest on its frame) */
  picture: string;
  canvas: number;
  steps: number;
  paused: boolean;
  /** every clip H3's longest take, 15 s (false: each as long as its words) */
  long: boolean;
  /** small hand gestures, each going back to where the hands rested in the picture */
  gestures: boolean;
}

const blank = (): Form => ({
  project: "", words: "", speaker: "", setting: "", background: "", stays: "", expression: "", voice: "", soundscape: "",
  pronoun: "he", picture: "", canvas: 0, steps: 8, paused: false, long: true, gestures: true,
});

let form: Form = blank();
let plan: { key: string; result: SpeechPlan | null; error: string } | null = null;
let timer: number | undefined;
let opened: number | null = null;
let speeches: SpeechRecipe[] | null = null;
let busy = false;

function request(): SpeechReq {
  const [width, height] = CANVASES[form.canvas] ?? [768, 576];
  const opt = (k: keyof Form) => (String(form[k]).trim() ? String(form[k]).trim() : undefined);
  return {
    project: form.project.trim() || "Speech", words: form.words, speaker: form.speaker, voice: form.voice, setting: form.setting,
    background: opt("background"), stays: opt("stays"), expression: opt("expression"), soundscape: opt("soundscape"),
    pronoun: form.pronoun, picture: opt("picture"), width, height, steps: form.steps,
    clip_seconds: form.long ? 15 : undefined, gestures: form.gestures,
  };
}

/** The clips as the form is now, asked for once typing pauses */
function askPlan(): void {
  const req = request();
  const key = JSON.stringify({ ...req, picture: undefined, project: undefined });
  if (plan?.key === key) return;
  window.clearTimeout(timer);
  if (!form.words.trim() || !form.speaker.trim() || !form.voice.trim()) {
    plan = null;
    return;
  }
  timer = window.setTimeout(async () => {
    try {
      plan = { key, result: await rpc("speech.plan", req), error: "" };
    } catch (e) {
      plan = { key, result: null, error: String(e) };
    }
    render();
  }, 400);
}

function set(patch: Partial<Form>): void {
  form = { ...form, ...patch };
  askPlan();
  render();
}

async function loadSpeeches(): Promise<void> {
  try {
    speeches = (await rpc("speech.list", {})).speeches;
  } catch (e) {
    state.error = String(e);
    speeches = [];
  }
  render();
}

async function upload(files: FileList | null): Promise<void> {
  const f = files?.[0];
  if (!f) return;
  try {
    set({ picture: (await api.upload(f)).name });
    state.error = null;
  } catch (e) {
    state.error = `${f.name}: ${String(e)}`;
    render();
  }
}

async function make(): Promise<void> {
  busy = true;
  render();
  try {
    const r = await rpc("speech.make", { ...request(), paused: form.paused });
    const project = r.project;
    form = blank();
    plan = null;
    state.error = null;
    await refresh();
    void loadSpeeches();
    navigate({ tab: "jobs", project, clip: null });
  } catch (e) {
    state.error = String(e);
  }
  busy = false;
  render();
}

const fmt = (s: number) => (s >= 60 ? `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s` : `${s.toFixed(1)}s`);

function PlanView() {
  if (!plan) return <div class="hint">The words, the speaker and the voice: the clips they make show here.</div>;
  if (plan.error || !plan.result) return <div class="err">{plan.error}</div>;
  const p = plan.result;
  return (
    <div class="speech-plan">
      <div><b>{`${p.clips.length} clip${p.clips.length === 1 ? "" : "s"}, ${fmt(p.seconds)}`}</b>
        <span class="hint"> · each one shot, starting and ending on the picture · click a clip for its prompt</span></div>
      <table style={{ width: "100%", borderCollapse: "collapse" }}>
        {p.clips.map((c) => (
          <tbody>
            <tr style={{ cursor: "pointer" }} on={{ click: () => { opened = opened === c.n ? null : c.n; render(); } }}>
              <td style={{ padding: "2px 6px", verticalAlign: "top" }}>{String(c.n)}</td>
              <td style={{ padding: "2px 6px", verticalAlign: "top", whiteSpace: "nowrap" }}>{`${c.seconds.toFixed(1)}s · ${c.words}w`}</td>
              <td style={{ padding: "2px 6px" }}>{c.text}</td>
            </tr>
            {opened === c.n
              ? <tr><td attrs={{ colspan: 3 }}><pre style={{ whiteSpace: "pre-wrap", fontSize: "12px", margin: "4px 6px" }}>{c.prompt}</pre></td></tr>
              : null}
          </tbody>
        ))}
      </table>
    </div>
  );
}

function Made() {
  if (speeches === null) {
    void loadSpeeches();
    return <div class="hint">…</div>;
  }
  if (!speeches.length) return <div class="hint">No speeches yet.</div>;
  return (
    <div class="speech-list">
      {speeches.map((s) => (
        <div class="row">
          <a attrs={{ href: "#", title: "its clips on the Jobs tab" }}
            on={{ click: (e: Event) => { e.preventDefault(); navigate({ tab: "jobs", project: s.plan.project, clip: null }); } }}>
            {s.plan.project}
          </a>
          <span class="hint">{` ${s.plan.clips.length} clips, ${fmt(s.plan.seconds)} · ${s.req.words.slice(0, 90)}${s.req.words.length > 90 ? "…" : ""}`}</span>
        </div>
      ))}
    </div>
  );
}

export function Speech() {
  askPlan();
  const text = (k: keyof Form, placeholder: string, title = "") => (
    <input attrs={{ type: "text", placeholder, title }} style={{ width: "100%" }} props={{ value: String(form[k]) }}
      on={{ input: (e: Event) => set({ [k]: (e.target as HTMLInputElement).value } as Partial<Form>) }} />
  );
  const ready = !!plan?.result && !busy && !!form.project.trim();
  return (
    <div class="create speech">
      <div class="hint">
        A prompt-only speech: no recording - H3 says the words itself, in the voice described. The words are cut at
        sentence ends into clips of about 22 words; each clip is its own shot that starts and ends on the picture,
        camera locked off, so the clips cut on the same frame and nothing drifts (as Goodnight Borg was made).
      </div>
      <label>Project{text("project", "Picard speech")}</label>
      <label>The words
        <textarea attrs={{ spellcheck: true, rows: 8 }} props={{ value: form.words }}
          on={{ input: (e: Event) => set({ words: (e.target as HTMLTextAreaElement).value }) }} />
      </label>
      <div class="hint">"..." inside a sentence is a pause; a sentence of more than 29 words is cut at a comma.</div>
      <div class="row">
        <span class="ref">
          <label class="tbtn" attrs={{ title: "the picture every clip starts and ends on: frame it as the clips should be framed" }}>
            <span class="i" props={{ innerHTML: "&#xf093;" }} />The speaker's picture
            <input attrs={{ type: "file", accept: "image/png,image/jpeg,image/webp", style: "display:none" }}
              on={{ change: (e: Event) => void upload((e.target as HTMLInputElement).files) }} />
          </label>
          {form.picture
            ? <span> <span class="hint">{form.picture.replace(/^ref_\d+_/, "")}</span>
                <a attrs={{ href: "#", title: "remove" }} on={{ click: (e: Event) => { e.preventDefault(); set({ picture: "" }); } }}> ✕</a></span>
            : <span class="hint"> none: clip 1 is made from the words alone, and the rest start and end on its frame</span>}
        </span>
      </div>
      <label>Who speaks, as the picture shows them{text("speaker", "Patrick Stewart as Captain Jean-Luc Picard, a bald older man ... wearing a red and black Starfleet uniform")}</label>
      <label>Where they are, how they sit or stand{text("setting", "seated in the captain's chair on the bridge, sitting back with his forearms on its armrests")}</label>
      <label>What keeps them in place (optional){text("stays", "He stays seated in the chair the whole time.")}</label>
      <label>Behind them (optional){text("background", "The bridge behind him is quiet and still, every station unmanned.")}</label>
      <label>The voice H3 makes{text("voice", "a deep, calm, resonant British baritone, in a measured, commanding cadence")}</label>
      <div class="row">
        <label>pronoun
          <select on={{ change: (e: Event) => set({ pronoun: (e.target as HTMLSelectElement).value }) }}>
            {["he", "she", "they"].map((p) => <option attrs={{ value: p }} props={{ selected: form.pronoun === p }}>{p}</option>)}
          </select>
        </label>
        <label>canvas
          <select on={{ change: (e: Event) => set({ canvas: Number((e.target as HTMLSelectElement).value) }) }}>
            {CANVASES.map(([, , t], i) => <option attrs={{ value: String(i) }} props={{ selected: form.canvas === i }}>{t}</option>)}
          </select>
        </label>
        <label>steps
          <input attrs={{ type: "number", min: 1, max: 100 }} style={{ width: "4em" }} props={{ value: String(form.steps) }}
            on={{ change: (e: Event) => set({ steps: Math.max(1, Math.min(100, Math.round(Number((e.target as HTMLInputElement).value)) || 8)) }) }} />
        </label>
        <label>expression (optional){text("expression", "a calm, resolute expression")}</label>
      </div>
      <div class="row">
        <label class="inline" attrs={{ title: "every clip 15 s, H3's longest take: more room to breathe between the words" }}>
          <input attrs={{ type: "checkbox" }} props={{ checked: form.long }} on={{ change: (e: Event) => set({ long: (e.target as HTMLInputElement).checked }) }} />
          15 s takes
        </label>
        <label class="inline" attrs={{ title: "small hand gestures as they talk, each going back to where the hands rested in the picture: a clip that only speaks reads as a bad lip sync" }}>
          <input attrs={{ type: "checkbox" }} props={{ checked: form.gestures }} on={{ change: (e: Event) => set({ gestures: (e.target as HTMLInputElement).checked }) }} />
          small hand gestures
        </label>
      </div>
      <label>The sound around the voice (optional){text("soundscape", "Quiet room tone, with a short soft intake of breath before he speaks.")}</label>
      <PlanView />
      <div class="row">
        <label class="inline">
          <input attrs={{ type: "checkbox" }} props={{ checked: form.paused }} on={{ change: (e: Event) => set({ paused: (e.target as HTMLInputElement).checked }) }} />
          queue it held
        </label>
        <button attrs={{ type: "button", disabled: !ready }} on={{ click: () => void make() }}>
          {busy ? "Queueing…" : plan?.result ? `Make the ${plan.result.clips.length} clips` : "Make the clips"}
        </button>
      </div>
      {state.error ? <div class="err">{state.error}</div> : null}
      <h3>Speeches made</h3>
      <Made />
    </div>
  );
}
