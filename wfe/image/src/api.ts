/** The only module that talks to the server: its routes' typed client (src/gen/routes.ts). */
import { routes } from "./gen/routes.js";
import type { ImageEditBody, ImageGenerateBody } from "./gen/routes.js";
import type { DescribeJob, Describers, GenAnswer, Picture } from "./types.js";

/** A server path made relative to the page, so the page works on its server's own port and through the front door
 *  (`/open/<id>/`) alike; a link the server made absolute (from the Host it was asked on) keeps only its path. */
export function here(u: string): string {
  if (/^(data|blob):/.test(u)) return u;
  const p = /^https?:\/\//.test(u) ? new URL(u).pathname : u;
  return p.startsWith("/") ? p.slice(1) : p;
}

const r = routes();

export const api = {
  info: r.info,
  progress: r.progress,
  gpu: r.gpu,
  /** the pictures made (the other work an image server does - upscales, SVGs - has pages of its own) */
  history: async (): Promise<Picture[]> =>
    (await r.history()).data.filter((p) => !p.kind && p.url).map((p) => ({
      url: here(p.url ?? ""), prompt: p.prompt, seed: p.seed ?? 0, steps: p.steps ?? 0, width: p.width ?? 0, height: p.height ?? 0,
      loras: p.loras ?? [], seconds: p.seconds, wh: p.wh, pictures: p.pictures ?? undefined, created: p.created,
    })),

  /** OpenAI's images endpoint (an edit: the edits one, its pictures as data URLs), with our fields; an error carries
   *  the server's message. */
  async generate(body: ImageGenerateBody & Partial<ImageEditBody>, edit = false): Promise<GenAnswer> {
    const j = edit ? await r.edits({ ...body, images: body.images ?? [] }) : await r.generations(body);
    for (const d of j.data ?? []) if (d.url) d.url = here(d.url);
    return j;
  },

  /** The Describe panel's four calls: the front door answers them under /open/<id>/ (image.describers, image.describe as
   *  a job, image.status, image.cancel; a server run alone has no such route: the 404 says so). An error is thrown as
   *  the server's error object. */
  describers: () => rpc<Describers>("internal_api/describe"),
  describe: (body: Record<string, unknown>) => rpc<DescribeJob>("internal_api/describe", body),
  describeJob: (label: string) => rpc<DescribeJob>(`internal_api/describe/status?label=${encodeURIComponent(label)}`),
  describeCancel: (label: string) => rpc<{ cancelled?: number }>("internal_api/describe/cancel", { label }),
};

/** The error object a describe call carries (the /rpc envelope), thrown; `status` is the HTTP one (404: no such route). */
export class RpcError extends Error {
  constructor(public status: number, public code: string, message: string, public field: string | null = null) {
    super(message);
  }
}

/** A GET, or a POST with a body, answered as the front door's envelope {ok, result | error}. */
async function rpc<T>(path: string, body?: Record<string, unknown>): Promise<T> {
  const r = await fetch(path, body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const j = (await r.json().catch(() => ({}))) as { ok?: boolean; result?: T; error?: { code?: string; message?: string; field?: string | null } };
  if (!r.ok || j.ok === false) throw new RpcError(r.status, j.error?.code ?? "", j.error?.message ?? `${path}: HTTP ${r.status}`, j.error?.field ?? null);
  return j.result as T;
}
