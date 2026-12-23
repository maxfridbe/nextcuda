/** Boot, the state, the actions: poll /internal_api/state, keep the tree in sync (H3's scheme). */
import { init } from "../../vendor/snabbdom/init.js";
import { attributesModule } from "../../vendor/snabbdom/modules/attributes.js";
import { classModule } from "../../vendor/snabbdom/modules/class.js";
import { eventListenersModule } from "../../vendor/snabbdom/modules/eventlisteners.js";
import { propsModule } from "../../vendor/snabbdom/modules/props.js";
import { styleModule } from "../../vendor/snabbdom/modules/style.js";
import type { VNode } from "../../vendor/snabbdom/vnode.js";
import { App } from "./components/App.js";
import type { Config, ConfigSaved, Spec, StatsAnswer, State } from "./types.js";
import { routes } from "./gen/routes.js";
import type { Action, ActionDo } from "./gen/routes.js";

/** The front door's routes (src/gen/routes.ts): absolute, as the page is served at the root */
const api = routes("/");

/** Fold a model section shut or open again. */
/** Show a model's summary under its name, or fold it away again (folded by default; not kept across reloads). */
export function toggleSummary(id: string): void {
  ui.summaryOpen[id] = !ui.summaryOpen[id];
  render();
}

export function toggleKind(kind: string): void {
  ui.collapsed[kind] = !ui.collapsed[kind];
  try { localStorage.setItem("ns-collapsed", JSON.stringify(ui.collapsed)); } catch { /* a private window: it is only not kept */ }
  render();
}

/** Hide the reservations (the enabled models not loaded) from each card's list, or show them again. */
export function toggleRsvp(): void {
  ui.hideRsvp = !ui.hideRsvp;
  try { localStorage.setItem("ns-hide-rsvp", ui.hideRsvp ? "1" : "0"); } catch { /* a private window: it is only not kept */ }
  render();
}

/** A kind's models sorted by family, release day or speed (or in use first): kept across reloads, per kind */
export function setSort(kind: string, by: SortBy): void {
  ui.sort[kind] = by;
  try { localStorage.setItem("ns-sort", JSON.stringify(ui.sort)); } catch { /* a private window: it is only not kept */ }
  render();
}

/** Add a functionality tag to the filter (every kind's list shows the models with all of them), or take it off */
export function toggleTag(tag: string | null): void {
  ui.tags = tag === null ? [] : ui.tags.includes(tag) ? ui.tags.filter((t) => t !== tag) : [...ui.tags, tag];
  render();
}

export type SortBy = "listed" | "family" | "released" | "speed";

export const ui = {
  /** per kind: how its models are sorted (Sort.tsx) - kept across reloads */
  sort: (() => {
    try {
      const v: unknown = JSON.parse(localStorage.getItem("ns-sort") ?? "{}");
      return (v && typeof v === "object" ? v : {}) as Record<string, SortBy>;
    } catch { return {} as Record<string, SortBy>; }
  })(),
  /** the functionality tags the model lists are filtered by (all of them: AND); not kept across reloads */
  tags: [] as string[],
  /** per model (registered or not downloaded): its summary shown under its name */
  summaryOpen: {} as Record<string, boolean>,
  state: null as State | null,
  /** when the state came (ms): the ages it carries run on from then (ages.ts) */
  stateAt: 0,
  spec: null as Spec | null,
  error: null as string | null,
  tab: (() => { try { return localStorage.getItem("ns-tab") ?? "status"; } catch { return "status"; } })() as Tab,
  config: null as Config | null,
  /** settings edited and not saved: name -> value ("" removes it) */
  edits: {} as Record<string, string>,
  /** the raw file being edited (the File view), or null */
  raw: null as string | null,
  newName: "",
  newValue: "",
  saved: null as ConfigSaved | null,
  /** restarts under way, by service */
  restarting: {} as Record<string, boolean>,
  /** the cards' lists show only what is loaded (the reservations hidden): kept across reloads */
  hideRsvp: (() => { try { return localStorage.getItem("ns-hide-rsvp") === "1"; } catch { return false; } })(),
  /** the model sections (by kind) folded shut: kept across reloads */
  collapsed: (() => { try { return JSON.parse(localStorage.getItem("ns-collapsed") ?? "{}") as Record<string, boolean>; } catch { return {} as Record<string, boolean>; } })(),
  /** per model: the GPUs picked before enabling */
  pick: {} as Record<string, number[]>,
  /** per model: an action under way from this page (its button spins until the state says it is done) */
  pending: {} as Record<string, { what: string; since: number }>,
  /** the run whose output is open */
  openRun: null as number | null,
  copied: null as string | null,
  /** the run chart (Stats.tsx): the models on it (one kind), and each one's system.stats answer, or "loading", or an error */
  stats: { models: [] as string[], kind: "" as string, data: {} as Record<string, StatsAnswer | string> },
};

const patch = init([attributesModule, propsModule, classModule, styleModule, eventListenersModule]);
let tree: VNode | Element = document.getElementById("app") as Element;
let scheduled = false;

export function render(): void {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    tree = patch(tree, App() as VNode);
  });
}

/** An action is done when the state shows its result (or after 20 min) */
function settle(): void {
  const st = ui.state;
  if (!st) return;
  for (const [id, p] of Object.entries(ui.pending)) {
    const m = st.models.find((x) => x.id === id);
    const done = !m || Date.now() - p.since > 1_200_000
      || (p.what === "pin" && ["loaded", "busy", "ready"].includes(m.state))
      || (p.what === "unpin" && !m.pinned)
      || (p.what === "unload" && !["loaded", "busy", "loading"].includes(m.state))
      || (p.what === "enable" && m.enabled) || (p.what === "disable" && !m.enabled);
    // a failed load shows in the actions: stop spinning
    const failed = p.what === "pin" && m && m.state === "unloaded" && Date.now() - p.since > 8000
      && st.runs.some((r) => r.label === `load ${id}` && r.started * 1000 > p.since && r.rc !== null && r.rc !== 0);
    if (done || failed) delete ui.pending[id];
  }
}

async function poll(): Promise<void> {
  try {
    ui.state = await api.state();
    ui.stateAt = Date.now();
    ui.error = null;
    settle();
  } catch (e) {
    ui.error = `nextcuda serve does not answer (${String(e)})`;
  }
  render();
  const pulling = (ui.state?.pulls ?? []).some((p) => !["done", "failed", "cancelled"].includes(p.state));
  const busy = Object.keys(ui.pending).length > 0 || ui.state?.runs.some((x) => x.rc === null)
    || !!(ui.state?.drives?.move as { running?: boolean } | null | undefined)?.running || !!ui.state?.drives?.measuring || pulling;
  setTimeout(() => void poll(), busy ? 1000 : 2500);
}

export async function loadSpec(): Promise<void> {
  try {
    ui.spec = (await api.spec()) as Spec;
  } catch (e) {
    ui.error = String(e);
  }
  render();
}

/** A failed /rpc call: the envelope's error */
export class RpcFailed extends Error {
  constructor(readonly code: string, readonly words: string, readonly retryable: boolean) {
    super(`${code}: ${words}`);
  }
}

/** The front door's /rpc with the page's token (the spec carries it) */
export async function rpc(method: string, body: unknown): Promise<unknown> {
  if (!ui.spec) await loadSpec();
  const r = await fetch(`/rpc/${method}`, { method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${ui.spec?.token ?? ""}` }, body: JSON.stringify(body) });
  const j = (await r.json()) as { ok: boolean; result?: unknown; error?: { code: string; message: string; retryable?: boolean } };
  if (!j.ok) throw new RpcFailed(j.error?.code ?? "internal", j.error?.message ?? `HTTP ${r.status}`, !!j.error?.retryable);
  return j.result;
}

/** enable / disable / pin / unpin a model; its button spins until the state shows the result */
export async function act(what: string, model: string, extra: Record<string, unknown> = {}): Promise<void> {
  ui.pending[model] = { what, since: Date.now() };
  render();
  try {
    await api.action({ do: what as ActionDo, model, ...extra });
    // a change of cards is done when answered (an unload it needed was made before); a download started or
    // cancelled too (its progress is in the state's pulls)
    if (["gpus", "pull", "pull_cancel"].includes(what)) delete ui.pending[model];
    if (what === "enable" || what === "disable" || what === "gpus") void loadSpec();
  } catch (e) {
    ui.error = e instanceof Error ? e.message : String(e);
    delete ui.pending[model];
  }
  render();
  void poll();
}

/** A drive action (measure, move, move_cancel): answered at once, its progress in the state's drives */
export async function driveAct(body: Record<string, unknown>): Promise<void> {
  try {
    await api.action(body as unknown as Action);
  } catch (e) {
    ui.error = e instanceof Error ? e.message : String(e);
  }
  render();
  void poll();
}

/** NS_AUTO_PULL from the page's checkbox: a request for a model not downloaded fetches it (no restart needed) */
export async function autoPull(on: boolean): Promise<void> {
  try {
    await api.action({ do: "auto_pull", on });
  } catch (e) {
    ui.error = String(e);
  }
  void poll();
}

/** Maintenance mode on (asking what to tell callers and for how long) or off */
export async function maintenance(on: boolean): Promise<void> {
  const body: Action = { do: "maintenance", on };
  if (on) {
    const message = prompt("Maintenance: what should callers be told?", "development on the GPUs");
    if (message === null) return;
    const mins = prompt("About how many minutes? (empty: unknown)", "60");
    if (mins === null) return;
    body.message = message;
    if (mins.trim() && Number(mins) > 0) body.eta_s = Number(mins) * 60;
    body.unload = confirm("Unload the loaded models that are not answering now (free the cards)?");
  } else if (!confirm("End maintenance? Queued work starts again.")) {
    return;
  }
  try {
    await api.action(body);
  } catch (e) {
    ui.error = e instanceof Error ? e.message : String(e);
  }
  render();
  void poll();
}

export type Tab = "status" | "api" | "config";

export async function loadConfig(): Promise<void> {
  try {
    ui.config = await api.config();
  } catch (e) {
    ui.error = String(e);
  }
  render();
}

/** Save the edited settings (or the raw file); the answer says what to restart */
export async function saveConfig(raw: boolean): Promise<void> {
  const body: Action = raw ? { do: "config", text: ui.raw ?? "" }
    : { do: "config", set: Object.fromEntries(Object.entries(ui.edits).map(([k, v]) => [k, v.trim() === "" ? null : v])) };
  try {
    ui.saved = (await api.action(body)) as unknown as ConfigSaved;
    ui.edits = {};
    ui.raw = null;
    ui.error = null;
  } catch (e) {
    ui.error = String(e);
  }
  await loadConfig();
}

export async function restartService(service: string): Promise<void> {
  ui.restarting[service] = true;
  render();
  try {
    await api.action({ do: "restart", service });
    if (ui.saved) ui.saved.restart = ui.saved.restart.filter((x) => x !== service);
  } catch (e) {
    // this page restarting itself drops the connection: that is the answer
    if (service !== "serve") ui.error = `restart ${service}: ${String(e)}`;
  }
  // give a restarted service a moment before the next poll
  setTimeout(() => { delete ui.restarting[service]; render(); }, service === "serve" ? 4000 : 1500);
  render();
}

export function setTab(t: Tab): void {
  ui.tab = t;
  try { localStorage.setItem("ns-tab", t); } catch { /* no storage */ }
  if (t === "api" && !ui.spec) void loadSpec();
  if (t === "config") void loadConfig();
  render();
}

export async function copy(text: string, key: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = document.createElement("textarea");
    t.value = text;
    document.body.appendChild(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
  ui.copied = key;
  render();
  setTimeout(() => { if (ui.copied === key) { ui.copied = null; render(); } }, 1500);
}

/** Seconds since the state came: what the ages it carries have run on by */
export function since(): number {
  return ui.stateAt ? Math.max(0, (Date.now() - ui.stateAt) / 1000) : 0;
}

/** The ages on the page count up every second between polls */
function tick(): void {
  if (ui.state && ui.tab === "status") render();
  setTimeout(tick, 1000);
}

render();
void poll();
setTimeout(tick, 1000);
if (ui.tab === "api") void loadSpec();
if (ui.tab === "config") void loadConfig();
