/** The only module that talks to the server. */
import type { Gpu, Info, Progress } from "./types.js";

async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

export interface InpaintAnswer {
  data: { url: string; name: string; frames: number; fps: string; crop: string; width: number; height: number }[];
  nextsycl: { seconds: number; frames: number; fps_done: number; wh: number | null };
  error?: { message: string };
}

export const api = {
  info: () => getJSON<Info>("internal_api/info"),
  progress: () => getJSON<Progress>("internal_api/progress"),
  gpu: () => getJSON<Gpu>("internal_api/gpu"),

  /** A clip inpainted: the clip and the mask as data URLs; an error carries the server's message. */
  async inpaint(body: Record<string, unknown>): Promise<InpaintAnswer> {
    const r = await fetch("internal_api/videos/inpaint", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const j = (await r.json()) as InpaintAnswer;
    if (!r.ok || j.error) throw new Error(j.error?.message ?? `HTTP ${r.status}`);
    return j;
  },

  /** Stop the inpainting running */
  async cancel(): Promise<void> {
    await fetch("internal_api/cancel", { method: "POST", headers: { "content-type": "application/json" }, body: "{}" });
  },
};
