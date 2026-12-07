//! A prompt-only speech (the page's Speech tab): the words of a speech cut at sentence ends into clips, H3 speaking each
//! clip's words itself (no recording: the words are in the prompt, the voice described) in one locked-off shot that
//! starts and ends on the same picture. That is how hardac1's Goodnight Borg narration (108 clips of a seated Picard,
//! 2026-09-24, none drifting) and Picard speech take 3 (2026-11-28, the user: "it is not as good as original prompt only
//! version make a take 3 prompt only speech like we had") were made; a film that carries each pass on from the last
//! and is pinned to a recording drifted (the creative platform's d4319385 and ba088716: he stood up).
//!
//! Each clip is its own shot, so nothing carries over and nothing can drift: the picture is its first and last frame
//! (none given: clip 1 is made from the prompt alone, and the others start and end on its frame, as Borg's did), and the
//! prompt ends on the pose it began in. The clips join on the same frame, so the cuts do not show.
//!
//! What a speech was made from (its recipe) is kept in the studio's directory (speech/<project>.json), so the tab lists
//! the speeches and shows each one's words beside its clips.

use rpcgen::Rpc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{now, write_atomic, RpcError, Studio};

/// The most words a clip is given (Borg's longest clip said 28 and its "[English]" tag)
pub const MAX_WORDS: usize = 29;
/// What the grouping aims at: clips of about this many words, sentences kept whole
pub const AIM_WORDS: usize = 22;
/// A clip's length: (words + 1) x this, the pace Borg's clips were cut to (half of each clip spoken, the rest the
/// breath before and the settle after)
const SECS_PER_WORD: f64 = 0.52;
const FPS: f64 = 24.0;
/// 4.4 s to 15.04 s (Borg's longest clip): H3 takes 8k + 1 frames
const MIN_FRAMES: i64 = 105;
const MAX_FRAMES: i64 = 361;

/// What a prompt-only speech is made from
#[derive(Clone, Serialize, Deserialize, Rpc)]
pub struct SpeechReq {
    /// the project its clips are queued as (and its recipe's name)
    #[schema(max_length = 60)]
    pub project: String,
    /// the whole speech: it is cut at sentence ends ("..." inside a sentence is a pause, kept)
    pub words: String,
    /// who speaks, as the picture shows them ("Patrick Stewart as Captain Jean-Luc Picard, a bald older man ... wearing a red and black Starfleet uniform")
    pub speaker: String,
    /// where they are and how they sit or stand ("seated in the captain's chair on the bridge of the starship Enterprise, sitting back in the chair with his forearms resting on its armrests")
    #[serde(default)]
    pub setting: String,
    /// what is behind them, sentences of their own (optional)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    /// the voice H3 makes ("a deep, calm, resonant British baritone, in a measured, commanding cadence")
    pub voice: String,
    /// he | she | they (default he)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pronoun: Option<String>,
    /// the shot ("a medium shot, his head, shoulders, arms and the chair visible"; default: a medium shot, head and shoulders)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub framing: Option<String>,
    /// what keeps them in place ("He stays seated in the chair the whole time."; default: stays where they are, does not stand up or walk)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stays: Option<String>,
    /// their face as they speak (default "a calm expression")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expression: Option<String>,
    /// the sound around the voice (default: quiet room tone and a breath before speaking)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soundscape: Option<String>,
    /// the language the words are in (default English)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// the picture every clip starts and ends on: a file beside the clips (/internal_api/upload's name). None: clip 1 is made from the prompt alone and the rest start and end on its frame
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture: Option<String>,
    /// the canvas (default 768 x 576, Borg's)
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 64, max = 2048)]
    pub width: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 64, max = 2048)]
    pub height: Option<i64>,
    /// default 8
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 1, max = 100)]
    pub steps: Option<i64>,
    /// default 0: every clip the same seed
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    pub seed: Option<i64>,
    /// the denoiser (engines.list's quant; default the studio's)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// teacher | student (default teacher)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub te: Option<String>,
    /// speech.make: queue it held (its project paused)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<bool>,
    /// every clip this long (seconds, at most 15.04: H3's longest take), the words grouped to fill it; none: each clip as
    /// long as its words (Borg's pace)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(min = 5, max = 15.04)]
    pub clip_seconds: Option<f64>,
    /// small hand gestures as the speaker talks, each going back to where the hands rested in the picture (a clip that
    /// only speaks reads as a bad lip sync: Picard take 3, 2026-11-29)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gestures: Option<bool>,
    /// speech.make: false keeps the recipe only, nothing queued (a speech whose clips were made elsewhere)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue: Option<bool>,
}

/// One clip of a speech
#[derive(Clone, Serialize, Deserialize, Rpc)]
pub struct SpeechClip {
    /// its place in the project (1 and up)
    pub n: i64,
    pub label: String,
    /// the words it says
    pub text: String,
    pub words: i64,
    pub seconds: f64,
    /// the final prompt
    pub prompt: String,
}

/// A speech cut into clips
#[derive(Clone, Serialize, Deserialize, Rpc)]
pub struct SpeechPlan {
    pub project: String,
    pub clips: Vec<SpeechClip>,
    /// the clips' length together
    pub seconds: f64,
    /// speech.make: the clips queued (0: the recipe kept only)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued: Option<i64>,
}

/// A speech as kept: what it was made from and its clips
#[derive(Clone, Serialize, Deserialize, Rpc)]
pub struct SpeechRecipe {
    pub req: SpeechReq,
    pub plan: SpeechPlan,
    /// when it was made (unix seconds)
    pub made: f64,
}

/// The speeches kept, newest first
#[derive(Serialize, Deserialize, Rpc)]
pub struct SpeechList {
    pub speeches: Vec<SpeechRecipe>,
}

/// Whether a word ends a sentence: . ! ? at its end (past closing quotes and brackets), but not an ellipsis, which is
/// a pause inside one
fn ends_sentence(w: &str) -> bool {
    let w = w.trim_end_matches(['"', '\'', '\u{201d}', '\u{2019}', ')', ']']);
    if w.ends_with("...") || w.ends_with('\u{2026}') {
        return false;
    }
    w.ends_with(['.', '!', '?'])
}

/// How many words are spoken: a token of punctuation alone ("...", a dash) is a pause, not a word
pub fn count(words: &[String]) -> usize {
    words.iter().filter(|w| w.chars().any(char::is_alphanumeric)).count()
}

/// The speech as sentences, each a list of its words
pub fn sentences(text: &str) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for w in text.split_whitespace() {
        cur.push(w.to_string());
        if ends_sentence(w) {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// A sentence longer than a clip, cut at the comma nearest its middle (at its middle when it has none), again until
/// each piece fits
fn fit(s: Vec<String>, max: usize, out: &mut Vec<Vec<String>>) {
    if count(&s) <= max {
        out.push(s);
        return;
    }
    let mid = s.len() as f64 / 2.0;
    let at = (0..s.len() - 1)
        .filter(|&i| s[i].ends_with([',', ';', ':']))
        .min_by(|&a, &b| (a as f64 + 1.0 - mid).abs().total_cmp(&(b as f64 + 1.0 - mid).abs()))
        .map(|i| i + 1)
        .unwrap_or(s.len() / 2);
    let (a, b) = s.split_at(at);
    fit(a.to_vec(), max, out);
    fit(b.to_vec(), max, out);
}

/// The speech cut into clips' words: whole sentences (a long one cut at a comma), grouped so each clip is near
/// AIM_WORDS and none past MAX_WORDS (the grouping that strays least from the aim, over the whole speech)
pub fn split(text: &str) -> Vec<String> {
    split_to(text, AIM_WORDS, MAX_WORDS)
}

/// The words a clip of a fixed length is given: (aim, most), about 1.75 and at most 2 words a second (take 3's
/// 15 s clip said 29), leaving room for the breath, the gestures and the settle
pub fn words_for(secs: f64) -> (usize, usize) {
    ((secs * 1.75).round() as usize, (secs * 2.0).round() as usize)
}

/// split, aiming at `aim` words a clip and none past `max`
pub fn split_to(text: &str, aim: usize, max: usize) -> Vec<String> {
    let mut pieces = Vec::new();
    for s in sentences(text) {
        fit(s, max, &mut pieces);
    }
    let n = pieces.len();
    // best[i]: the least cost of grouping pieces[..i]; from[i]: where its last group starts
    let mut best = vec![f64::INFINITY; n + 1];
    let mut from = vec![0usize; n + 1];
    best[0] = 0.0;
    for i in 1..=n {
        let mut words = 0;
        for j in (0..i).rev() {
            words += count(&pieces[j]);
            if words > max && j + 1 < i {
                break;
            }
            let d = words as f64 - aim as f64;
            let c = best[j] + d * d;
            if c < best[i] {
                best[i] = c;
                from[i] = j;
            }
        }
    }
    let mut groups = Vec::new();
    let mut i = n;
    while i > 0 {
        let j = from[i];
        groups.push(pieces[j..i].iter().map(|p| p.join(" ")).collect::<Vec<_>>().join(" "));
        i = j;
    }
    groups.reverse();
    groups
}

/// A clip's length for its words, on H3's frame grid
pub fn seconds_for(words: usize) -> f64 {
    grid((words + 1) as f64 * SECS_PER_WORD, 0)
}

/// Seconds as the nearest of H3's 8k + 1 frames (15 s: 361, its longest take), between MIN_FRAMES and MAX_FRAMES
pub fn on_grid(secs: f64) -> f64 {
    grid(secs, 4)
}

/// Seconds as 8k + 1 frames, `up` frames added before rounding down (0: down, 4: the nearest)
fn grid(secs: f64, up: i64) -> f64 {
    let f = (secs * FPS).round() as i64;
    let f = (f - 1 + up) / 8 * 8 + 1;
    f.clamp(MIN_FRAMES, MAX_FRAMES) as f64 / FPS
}

/// The small gesture clip `n` makes, as "he lifts ..." follows: one of a few in turn, so the clips do not repeat one
/// motion, each ending with the hands back where they rested in the picture
fn gesture(n: usize, he: &str, his: &str, they: bool) -> String {
    let v = |base: &str| if they { base.to_string() } else if base.ends_with('h') { format!("{base}es") } else { format!("{base}s") };
    let g = [
        format!("{} {his} right hand a few inches from where it rests in a small, open-palmed gesture on a key word, then {} it back to exactly where it rested", v("lift"), v("lower")),
        format!("{} {his} left hand slightly, fingers loosely open, to underline a point, then {} it back down exactly where it rested", v("raise"), v("rest")),
        format!("{} both hands up a little, palms turned slightly inward, as {he} {} {his} point, then {} them settle back exactly where they rested", v("bring"), v("make"), v("let")),
        format!("{} {his} right hand a little and {} a small, measured motion with it on a key phrase, then {} it back to exactly where it rested", v("raise"), v("make"), v("return")),
    ];
    g[n % g.len()].clone()
}

fn or<'a>(v: &'a Option<String>, d: &'a str) -> &'a str {
    v.as_deref().map(str::trim).filter(|x| !x.is_empty()).unwrap_or(d)
}

/// A clip's prompt: Goodnight Borg's, the speaker and the words this speech's
pub fn prompt(r: &SpeechReq, words: &str) -> String {
    prompt_n(r, 0, words)
}

/// The prompt of clip `n` (from 0): its gesture, when the speech has them, the n-th in turn
pub fn prompt_n(r: &SpeechReq, n: usize, words: &str) -> String {
    let (he, his, man, they) = match r.pronoun.as_deref().map(str::trim).unwrap_or("he") {
        "she" => ("she", "her", "woman", false),
        "they" => ("they", "their", "person", true),
        _ => ("he", "his", "man", false),
    };
    let cap = |w: &str| w[..1].to_uppercase() + &w[1..];
    // the verb as the pronoun takes it: "he speaks", "they speak"
    let v = |base: &str| if they { base.to_string() } else { format!("{base}s") };
    let end = |t: &str| {
        let t = t.trim();
        if t.ends_with(['.', '!', '?']) { t.to_string() } else { format!("{t}.") }
    };
    let setting = r.setting.trim().trim_end_matches('.');
    let place = if setting.is_empty() { String::new() } else { format!(", {setting}") };
    let background = r.background.as_deref().map(str::trim).filter(|b| !b.is_empty()).map(|b| format!("{} ", end(b))).unwrap_or_default();
    let framing = or(&r.framing, "").trim_end_matches('.').to_string();
    let framing = if framing.is_empty() { format!("a medium shot, {his} head and shoulders visible") } else { framing };
    let stays = r.stays.as_deref().map(str::trim).filter(|x| !x.is_empty()).map(end)
        .unwrap_or_else(|| format!("{} {} where {he} {} the whole time and {} not stand up or walk.", cap(he), v("stay"), if they { "are" } else { "is" }, if they { "do" } else { "does" }));
    let expression = or(&r.expression, "a calm expression").trim_end_matches('.');
    let soundscape = r.soundscape.as_deref().map(str::trim).filter(|x| !x.is_empty()).map(end)
        .unwrap_or_else(|| format!("Quiet room tone, with a short soft intake of breath before {he} {}.", v("speak")));
    let language = or(&r.language, "English");
    let voice = r.voice.trim().trim_end_matches('.');
    format!(
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot frames {speaker}{place}. {background}\
         The overall level and colour of the light filling the room stays exactly the same from the first frame to the last. \
         The framing is {framing}, and that exact shot size and camera position hold from the first frame to the last. \
         The camera is locked off on a tripod and does not move at all; it does not pan, zoom or push in. {stays} \
         As {he} {speaks} {he} {turns} {his} head very slightly, no more than a few degrees, and {settles} it back.{moves} \
         {He} {looks} directly into the camera with {expression}, blinking naturally every few seconds the way a person does, \
         speaking aloud on camera with {his} lips clearly forming every word, and the {man} with {voice} (S1), {says}: \
         <d>[{language}] {words}</d> {He} {finishes} the line{still} and {settles} back to exactly the pose {he} began in, facing the \
         camera squarely at the same distance, perfectly still, as the shot ends.\n\n\
         overall_soundscape: {soundscape}\n\nnon_diegetic_music: None.",
        speaker = r.speaker.trim().trim_end_matches('.'),
        moves = if r.gestures == Some(true) {
            format!(" While {he} {} {he} {}, small and natural, and the rest of {his} body stays still.", v("talk"), gesture(n, he, his, they))
        } else {
            String::new()
        },
        still = if r.gestures == Some(true) { format!(", {his} hands at rest") } else { String::new() },
        speaks = v("speak"),
        turns = v("turn"),
        settles = v("settle"),
        He = cap(he),
        looks = v("look"),
        says = v("say"),
        finishes = if they { "finish".to_string() } else { "finishes".to_string() },
    )
}

/// The speech cut into its clips, prompts final
pub fn plan(r: &SpeechReq) -> Result<SpeechPlan, RpcError> {
    let project = r.project.trim();
    if project.is_empty() {
        return Err(RpcError::param("project: a name for the speech"));
    }
    if r.speaker.trim().is_empty() || r.voice.trim().is_empty() {
        return Err(RpcError::param("speaker and voice: who speaks, and the voice H3 makes for them"));
    }
    let fixed = r.clip_seconds.filter(|s| *s > 0.0).map(on_grid);
    let groups = match fixed {
        Some(s) => {
            let (aim, max) = words_for(s);
            split_to(&r.words, aim, max)
        }
        None => split(&r.words),
    };
    if groups.is_empty() {
        return Err(RpcError::param("words: the speech"));
    }
    let total = groups.len();
    let clips: Vec<SpeechClip> = groups
        .into_iter()
        .enumerate()
        .map(|(i, text)| {
            let words = count(&text.split_whitespace().map(str::to_string).collect::<Vec<_>>());
            let head: String = text.chars().take(32).collect();
            SpeechClip {
                n: i as i64 + 1,
                label: format!("{project} {:02}/{total}: {head}...", i + 1),
                seconds: fixed.unwrap_or_else(|| seconds_for(words)),
                prompt: prompt_n(r, i, &text),
                words: words as i64,
                text,
            }
        })
        .collect();
    let seconds = (clips.iter().map(|c| c.seconds).sum::<f64>() * 100.0).round() / 100.0;
    Ok(SpeechPlan { project: project.to_string(), clips, seconds, queued: None })
}

/// The plan as a scene document (library.rs's scene_import queues it)
pub fn scene(r: &SpeechReq, p: &SpeechPlan) -> Value {
    let picture = r.picture.as_deref().map(str::trim).filter(|x| !x.is_empty());
    let clips: Vec<Value> = p.clips.iter().map(|c| {
        let mut v = json!({"n": c.n, "label": c.label, "title": c.label, "seconds": c.seconds, "prompt": c.prompt});
        // the picture, or (none given) clip 1's frame: the first clip of the series ("first", runner.rs's resolve)
        let anchor = picture.map(str::to_string).or_else(|| (c.n > 1).then(|| "first".to_string()));
        if let Some(a) = anchor {
            v["first_frame"] = json!(a);
            v["last_frame"] = json!(a);
        }
        v
    }).collect();
    let mut defaults = json!({
        "chain_mode": "png", "width": r.width.unwrap_or(768), "height": r.height.unwrap_or(576), "steps": r.steps.unwrap_or(8),
        "seed": r.seed.unwrap_or(0), "te": r.te.as_deref().unwrap_or("teacher"),
    });
    if let Some(e) = r.engine.as_deref().map(str::trim).filter(|e| !e.is_empty()) {
        defaults["engine"] = json!(e);
    }
    json!({"version": 1, "title": p.project, "project": p.project, "batch": format!("{}-speech", p.project), "exported": now() as i64,
           "notes": "A prompt-only speech (the Speech tab): H3 speaks each clip's words; every clip starts and ends on the same picture.",
           "defaults": defaults, "clips": clips})
}

/// A project's name as a file name
fn slug(project: &str) -> String {
    project.trim().chars().map(|c| if c.is_ascii_alphanumeric() || "-_".contains(c) { c } else { '_' }).collect()
}

impl Studio {
    fn speech_dir(&self) -> std::path::PathBuf {
        self.dir.join("speech")
    }

    /// The speech kept for a project
    pub fn speech_get(&self, project: &str) -> Result<SpeechRecipe, RpcError> {
        let f = self.speech_dir().join(format!("{}.json", slug(project)));
        let b = std::fs::read(&f).map_err(|_| RpcError::not_found(&format!("no speech {project:?}")))?;
        serde_json::from_slice(&b).map_err(|e| RpcError::param(&format!("{}: {e}", f.display())))
    }

    /// Every speech kept, newest first
    pub fn speech_list(&self) -> Vec<SpeechRecipe> {
        let mut v: Vec<SpeechRecipe> = std::fs::read_dir(self.speech_dir()).into_iter().flatten().flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| std::fs::read(e.path()).ok().and_then(|b| serde_json::from_slice(&b).ok()))
            .collect();
        v.sort_by(|a, b| b.made.total_cmp(&a.made));
        v
    }

    /// A speech kept and (unless queue is false) its clips queued as its project
    pub fn speech_make(&self, r: SpeechReq) -> Result<SpeechPlan, RpcError> {
        let mut p = plan(&r)?;
        if let Some(pic) = r.picture.as_deref().map(str::trim).filter(|x| !x.is_empty()) {
            if pic.contains('/') || !self.out.join(pic).is_file() {
                return Err(RpcError::param(&format!("picture: no file {pic:?} beside the clips (upload it first)")));
            }
        }
        let f = self.speech_dir().join(format!("{}.json", slug(&p.project)));
        if f.exists() {
            return Err(RpcError::param(&format!("a speech {:?} is kept already: give this one another name", p.project)));
        }
        let queued = if r.queue == Some(false) {
            0
        } else {
            let mut st = self.st.lock().unwrap();
            let done = self.timeline(&st, &p.project);
            if !done.is_empty() {
                return Err(RpcError::param(&format!("a project {:?} has clips already: give the speech another name", p.project)));
            }
            let imported = self.scene_import(&mut st, &scene(&r, &p), None, r.paused == Some(true))?;
            imported["imported"].as_i64().unwrap_or(0)
        };
        p.queued = Some(queued);
        let rec = SpeechRecipe { req: r, plan: p.clone(), made: now() };
        std::fs::create_dir_all(self.speech_dir()).map_err(|e| RpcError::param(&e.to_string()))?;
        write_atomic(&f, &serde_json::to_vec_pretty(&rec).unwrap_or_default()).map_err(|e| RpcError::param(&e.to_string()))?;
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Picard speech take 3's words (2026-11-28), cut as the clips were filmed
    const PICARD: &str = "The computer can calculate the odds of survival in a fraction of a second. It can plot a course through an asteroid field with flawless mathematical precision, balance the warp core to the thousandth of a percent and execute a tactical maneuver without a flicker of hesitation. If efficiency were our sole objective, we would all be obsolete. But exploration is not an exercise in efficiency. The computer knows the rules, the probabilities, and the precedents. It does not know when to break them. An algorithm cannot look at a hostile commander across a viewscreen and recognize the subtle tremor of fear behind a mask of aggression. It cannot weigh the cold logic of a tactical retreat against the moral imperative to save a single, stranded life. It does not understand hope, nor does it comprehend the quiet courage required to step into the unknown when every calculation tells you to turn back. When we entrust our lives and our mission to a machine, we surrender the very thing that makes exploration worthwhile: human judgment. We forfeit the spark of intuition, ... the capacity for compassion, ... and the burden of conscience. I do not rely on this crew because you are infallible. I rely on you because you are accountable. Because when a difficult choice must be made ... when logic fails us and the variables become impossible ... you bring wisdom, empathy, and the essence of humanity to the bridge. A computer can fly a starship. Only a crew bring it to life.";

    fn req() -> SpeechReq {
        serde_json::from_value(json!({"project": "Picard", "words": PICARD, "speaker": "Patrick Stewart as Captain Jean-Luc Picard",
                                      "voice": "a deep, calm, resonant British baritone"})).unwrap()
    }

    #[test]
    fn an_ellipsis_is_a_pause_inside_a_sentence_not_its_end() {
        let s = sentences("We forfeit the spark, ... the capacity, ... and the burden. Next one.");
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].last().unwrap(), "burden.");
        assert_eq!(sentences("He said \"stop.\" Then left.").len(), 2);
    }

    #[test]
    fn the_speech_is_cut_at_sentence_ends_into_clips_none_past_the_most_words() {
        let g = split(PICARD);
        let n = |c: &String| count(&c.split_whitespace().map(str::to_string).collect::<Vec<_>>());
        assert!(g.iter().all(|c| n(c) <= MAX_WORDS), "{g:#?}");
        assert_eq!(g.join(" ").split_whitespace().collect::<Vec<_>>(), PICARD.split_whitespace().collect::<Vec<_>>(), "every word, once, in order");
        // only the 31-word sentence is cut inside, at its comma
        let inside: Vec<_> = g.iter().filter(|c| !ends_sentence(c.split_whitespace().last().unwrap())).collect();
        assert_eq!(inside.len(), 1, "{g:#?}");
        assert!(inside[0].ends_with("mathematical precision,"), "{g:#?}");
        // no stub: nothing as short as the two 8-word sentences alone
        assert!(g.iter().all(|c| n(c) > 10), "{g:#?}");
        // and as take 3 was filmed: 12 clips, the last two "...you bring wisdom, empathy ... to the bridge." and the close
        assert_eq!(g.len(), 12, "{g:#?}");
        assert!(g[10].starts_with("Because when") && g[10].ends_with("to the bridge."), "{g:#?}");
    }

    #[test]
    fn a_clip_is_long_enough_for_its_words_on_the_frame_grid_and_at_most_borgs_longest() {
        assert_eq!(seconds_for(27), 345.0 / 24.0);
        assert_eq!(seconds_for(18), 233.0 / 24.0);
        assert_eq!(seconds_for(60), 361.0 / 24.0);
        assert_eq!(seconds_for(1), 105.0 / 24.0);
        for w in 1..40 {
            assert_eq!(((seconds_for(w) * 24.0).round() as i64 - 1) % 8, 0);
        }
    }

    #[test]
    fn the_prompt_is_borgs_holding_the_speaker_still_and_ending_on_the_first_pose() {
        let p = prompt(&req(), "Make it so.");
        assert!(p.starts_with("integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot frames Patrick Stewart as Captain Jean-Luc Picard. "), "{p}");
        assert!(p.contains("The camera is locked off on a tripod and does not move at all"));
        assert!(p.contains("He stays where he is the whole time and does not stand up or walk."));
        assert!(p.contains("the man with a deep, calm, resonant British baritone (S1), says: <d>[English] Make it so.</d> He finishes the line and settles back to exactly the pose he began in"));
        assert!(p.ends_with("overall_soundscape: Quiet room tone, with a short soft intake of breath before he speaks.\n\nnon_diegetic_music: None."));
        let mut r = req();
        r.pronoun = Some("they".into());
        let p = prompt(&r, "Hello.");
        assert!(p.contains("As they speak they turn their head") && p.contains("the person with") && p.contains("(S1), say:") && p.contains("They finish the line"), "{p}");
    }

    #[test]
    fn every_clip_starts_and_ends_on_the_picture_or_without_one_on_clip_ones_frame() {
        let mut r = req();
        let p = plan(&r).unwrap();
        let s = scene(&r, &p);
        let c = s["clips"].as_array().unwrap();
        assert!(c[0].get("first_frame").is_none(), "clip 1 from the prompt alone");
        assert!(c[1..].iter().all(|x| x["first_frame"] == "first" && x["last_frame"] == "first"));
        r.picture = Some("ref_1_master.png".into());
        let s = scene(&r, &p);
        assert!(s["clips"].as_array().unwrap().iter().all(|x| x["first_frame"] == "ref_1_master.png" && x["last_frame"] == "ref_1_master.png"));
        assert_eq!(s["defaults"]["width"], 768);
        assert_eq!(s["defaults"]["steps"], 8);
        assert_eq!(c.len(), p.clips.len());
        assert!(p.clips[0].label.starts_with("Picard 01/"));
    }

    #[test]
    fn fifteen_second_takes_with_gestures_that_go_back_to_the_picture() {
        let mut r = req();
        r.clip_seconds = Some(15.0);
        r.gestures = Some(true);
        let p = plan(&r).unwrap();
        assert!(p.clips.iter().all(|c| c.seconds == 361.0 / 24.0), "every clip H3's longest take");
        assert!(p.clips.iter().all(|c| c.words <= 30), "{:?}", p.clips.iter().map(|c| c.words).collect::<Vec<_>>());
        // its sentences are about 20 words, two too many for one take: still 12 clips, each with more room to breathe
        assert_eq!(p.clips.len(), 12);
        let all: Vec<&str> = p.clips.iter().flat_map(|c| c.text.split_whitespace()).collect();
        assert_eq!(all, PICARD.split_whitespace().collect::<Vec<_>>());
        assert!(p.clips[0].prompt.contains("While he talks he lifts his right hand") && p.clips[0].prompt.contains("back to exactly where it rested"), "{}", p.clips[0].prompt);
        assert!(p.clips[1].prompt.contains("he raises his left hand"), "{}", p.clips[1].prompt);
        assert!(p.clips[0].prompt.contains("He finishes the line, his hands at rest and settles back"));
        r.pronoun = Some("they".into());
        assert!(prompt_n(&r, 2, "Hi.").contains("While they talk they bring both hands up a little, palms turned slightly inward, as they make their point, then let them settle back"));
        r.gestures = None;
        assert!(!prompt_n(&r, 0, "Hi.").contains("hand"));
    }
}
