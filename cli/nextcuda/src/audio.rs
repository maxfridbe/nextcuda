//! `nextcuda audio ...`: the audio commands. `gen` runs the engine in this process (inside the image); `check`
//! compares an engine's stages with a reference's dumps.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextcuda_audio::{AudioRequest, ModelFiles};
use nextcuda_models::{config::Config, registry as models};
use serde_json::Value;

const USAGE: &str = "nextcuda audio gen \"<description>\" [--lyrics TEXT | --lyrics-file FILE] [--model ID | --dir DIR] [--seconds N] [--steps N]
                   [--cfg X] [--seed N] [--set NAME=VALUE]... [--opt-NAME VALUE]... [--out FILE|DIR] [--gpu N]
nextcuda audio gen \"<text to say>\" --model qwen3-tts-... [--voice NAME] [--language L] [--instructions TEXT]
                   [--ref-audio FILE.wav [--ref-text TEXT]] [--cfg X] [--seconds N] [--seed N] [--out FILE|DIR]   (speech)
                   [--speaker FILE]...   (several speakers: a script of \"Speaker N:\" lines, Speaker 1's recording first; vibevoice)
nextcuda audio gen \"<style>\" --model yue2-3b-q8 --lyrics-file FILE [--opt-cot full|melody|off] [--abc-file SCORE.abc]   (a song over a
                   score: a cover's melody, or an earlier song's .abc with new words; its own score saved beside it)
nextcuda audio gen \"<new style>\" --model yue2-3b-q8 --source RECORDING --lyrics-file ITS-WORDS [--opt-cot melody|full]   (a cover: the
                   recording's score by SheetSage2 - its melody, or melody and chords - sung in the new style with the words
                   given, the song's own or new ones; --opt-score-only true: only the score, RECORDING's .abc)
nextcuda audio gen \"<description>\" --model acestep-1.5 --source FILE --opt-task cover | repaint | edit | lego [--opt-repaint-start S]
                   [--opt-repaint-end S] [--opt-cover-strength X] [--opt-source-lyrics TEXT] ...   (a song made from a recording)
nextcuda audio serve [MODEL] [--port 8087] [--host 127.0.0.1] [--gpu N] [--set NAME=VALUE]... [--wfe] [--out DIR] [--cors ORIGIN]
nextcuda audio start [serve's options] [--slot N]   (in the background; slot N: another server beside the first) | ps | logs [-f] | stop  [--slot N]
nextcuda audio voice list                                   the saved voices (spoken by name: --voice NAME, \"voice\": NAME)
nextcuda audio voice add NAME --sample FILE [--text \"what it says\"] [--description D] [--language L] [--replace]
                   a voice cloned from a recording (WAV, MP3, FLAC, Ogg, M4A; 3-15 s of one speaker)
nextcuda audio voice design NAME --instructions \"the voice\" [--text \"what the sample says\"] [--language L] [--seed N] [--replace]
                   a voice made up from a description (the front door's voice-design model reads a sample)
nextcuda audio voice enroll NAME [--arch voxtral-tts|libra-tts] [--gpu N] [--steps 2000]
                   a saved voice fitted for Voxtral TTS (experimental: no encoder in its open weights; its codes fitted through the
                   decoder on GPU N, Rust + CUDA; [--relax 0.5] [--lr 0.05] [--commit 0.25] [--seconds 15] [--seed 0]); --arch
                   libra-tts: Libra-TTS's voice row fitted on GPU N ([--steps 150] [--lr 0.01] [--residual 0.5] [--init-voice V];
                   Libra speaks it with NS_LIBRA_CLONING=1). Kept with the voice; spoken as \"voice\": NAME
nextcuda audio voxtral-fit --audio FILE --out CODES.npy [--report R.json] [--steps 2000] [--relax 0.5] [--lr 0.05] [--seconds 15] [--seed 0]
                   [--mode 0] [--gpu N] [--dir D | --model ID | --gguf FILE]   (Voxtral's enrolment of any recording; CODES.wav: the decoder's
                   speech of the codes) | --decode CODES.npy --out FILE.wav [--audio REF] (the fit's decoder on given codes) | --check-kernels
nextcuda audio voice rm NAME            (addvoice / clonevoice NAME ... = voice add; designvoice = voice design)
nextcuda audio transcribe FILE [--model ID | --dir DIR] [--language L] [--translate] [--no-words] [--prompt TEXT] [--opt-NAME VALUE]...
                   [--json] [--gpu N]   (speech to text: a recogniser, whisper-large-v3-turbo; any rate, WAV, MP3, FLAC, Ogg, M4A)
nextcuda audio isolate FILE [--model ID | --dir DIR] [--out VOICE.wav] [--background REST.wav] [--rate HZ] [--gpu N]
                   (a recording's voice kept, the rest taken away: a voice isolator, voice-isolator; any rate, WAV, MP3, FLAC, Ogg, M4A)
nextcuda audio check <dump dir> [--model ID | --dir DIR] [--stages ar,dit,voc,chunks | prompt,frames,codec | mel,encoder,logits,transcribe | text,te,enc,velocity,sample,vae,song | tokens,ar,neg,noise,vel,steps,solve,vae |
                   wave,mel,encoder,decoder,generate,notation,transcribe (yue2's SheetSage2) | codec,prompt,frames,speed (haru) | spec,net,chunk,clips (voiceisolator) | text,te,dit,velocity,noise,sample,vae,sound (mosssfx)] [--gpu N]
nextcuda audio engines | selftest [--gpu N]";

/// The audio engines this program has (audio/<arch>)
pub fn engines() -> Vec<nextcuda_audio::AudioKind> {
    vec![nextcuda_audio_minimaxmusic3::kind(), nextcuda_audio_breezetts2::kind(), nextcuda_audio_qwen3tts::kind(), nextcuda_audio_voxcpm2::kind(),
         nextcuda_audio_whisper::kind(), nextcuda_audio_vibevoice::kind(), nextcuda_audio_acestep::kind(), nextcuda_audio_yue2::kind(),
         nextcuda_audio_zonos3::kind(), nextcuda_audio_libratts::libra::kind(), nextcuda_audio_ming3::kind(), nextcuda_audio_dotstts::kind(), nextcuda_audio_auk::kind(), nextcuda_audio_fireredtts3::kind(), nextcuda_audio_gepard::kind(), nextcuda_audio_s2pro::kind(), nextcuda_audio_voxtraltts::kind(), nextcuda_audio_haru::kind(), nextcuda_audio_voiceisolator::kind(), nextcuda_audio_mosssfx::kind()]
}

/// Every `--speaker FILE` (a recording a speaker, Speaker 1 first: a multi-speaker script's voices)
fn speakers(args: &[String]) -> Result<Vec<nextcuda_audio::Reference>, String> {
    let mut out = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--speaker" {
            let f = args.get(i + 1).ok_or("--speaker FILE")?;
            let b = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
            let (samples, rate) = nextcuda_audio::decode_audio(&b).map_err(|e| format!("{f}: {e}"))?;
            out.push(nextcuda_audio::Reference { samples, rate, text: None });
        }
    }
    Ok(out)
}

fn opt<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// The registered audio model `id` (or the first one), or `--dir`: a checkpoint's directory as downloaded (MiniMax
/// Music 3's diffusers layout, or Qwen3-TTS's: its config.json and speech_tokenizer/): (entry, files by role)
fn model(cfg: &Config, args: &[String]) -> Result<(Value, ModelFiles), String> {
    if let Some(d) = opt(args, "--dir") {
        let dir = Path::new(d);
        let whisper = std::fs::read_to_string(dir.join("config.json")).is_ok_and(|c| c.contains("\"model_type\": \"whisper\""));
        let vibevoice = std::fs::read_to_string(dir.join("config.json")).is_ok_and(|c| c.contains("\"model_type\": \"vibevoice\""));
        let yue2 = std::fs::read_dir(dir).into_iter().flatten().flatten().any(|e| e.file_name().to_string_lossy().starts_with("yue2-lm-"));
        let haru = std::fs::read_to_string(dir.join("config.json")).is_ok_and(|c| c.contains("\"model_type\": \"haru\""));
        let libra = std::fs::read_to_string(dir.join("config.json")).is_ok_and(|c| c.contains("\"model_type\": \"libra-tts\""));
        let zonos3 = ["backbone-ptq-edit.gguf", "backbone-ptq.gguf", "backbone-f16.gguf"].iter().any(|f| dir.join(f).is_file());
        let isolator = dir.join("denoiser.safetensors").is_file() || dir.extension().is_some_and(|e| e == "safetensors");
        let (arch, files) = if isolator {
            (nextcuda_audio_voiceisolator::ARCH, nextcuda_audio_voiceisolator::files_in(dir).map_err(|e| e.0)?)
        } else if haru {
            (nextcuda_audio_haru::ARCH, nextcuda_audio_haru::files_in(dir).map_err(|e| e.0)?)
        } else if libra {
            (nextcuda_audio_libratts::libra::ARCH, nextcuda_audio_libratts::libra::files_in(dir).map_err(|e| e.0)?)
        } else if zonos3 {
            (nextcuda_audio_zonos3::ARCH, nextcuda_audio_zonos3::files_in(dir).map_err(|e| e.0)?)
        } else if yue2 {
            (nextcuda_audio_yue2::ARCH, nextcuda_audio_yue2::files_in(dir).map_err(|e| e.0)?)
        } else if vibevoice {
            (nextcuda_audio_vibevoice::ARCH, nextcuda_audio_vibevoice::files_in(dir).map_err(|e| e.0)?)
        } else if whisper {
            (nextcuda_audio_whisper::ARCH, nextcuda_audio_whisper::files_in(dir).map_err(|e| e.0)?)
        } else if dir.join("acestep-v15-turbo").is_dir() {
            (nextcuda_audio_acestep::ARCH, nextcuda_audio_acestep::files_in(dir).map_err(|e| e.0)?)
        } else if let Ok(f) = nextcuda_audio_mosssfx::files_in(dir) {
            (nextcuda_audio_mosssfx::ARCH, f)
        } else if let Ok(f) = nextcuda_audio_breezetts2::files_in(dir) {
            (nextcuda_audio_breezetts2::ARCH, f)
        } else if let Ok(f) = nextcuda_audio_ming3::files_in(dir) {
            (nextcuda_audio_ming3::ARCH, f)
        } else if let Ok(f) = nextcuda_audio_dotstts::files_in(dir) {
            (nextcuda_audio_dotstts::ARCH, f)
        } else if let Ok(f) = nextcuda_audio_auk::files_in(dir) {
            (nextcuda_audio_auk::ARCH, f)
        } else if let Ok(f) = nextcuda_audio_fireredtts3::files_in(dir) {
            (nextcuda_audio_fireredtts3::ARCH, f)
        } else if let Ok(f) = nextcuda_audio_gepard::files_in(dir) {
            (nextcuda_audio_gepard::ARCH, f)
        } else if let Ok(f) = nextcuda_audio_s2pro::files_in(dir) {
            (nextcuda_audio_s2pro::ARCH, f)
        } else if let Ok(f) = nextcuda_audio_voxtraltts::files_in(dir) {
            (nextcuda_audio_voxtraltts::ARCH, f)
        } else if dir.join("audiovae.pth").exists() {
            (nextcuda_audio_voxcpm2::ARCH, nextcuda_audio_voxcpm2::files_in(dir).map_err(|e| e.0)?)
        } else if dir.join("speech_tokenizer").is_dir() {
            (nextcuda_audio_qwen3tts::ARCH, nextcuda_audio_qwen3tts::files_in(dir).map_err(|e| e.0)?)
        } else {
            (nextcuda_audio_minimaxmusic3::ARCH, nextcuda_audio_minimaxmusic3::files_in(dir).map_err(|e| e.0)?)
        };
        let id = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        return Ok((serde_json::json!({"id": id, "kind": "audio", "arch": arch, "env": {}}), files));
    }
    let all = models::all(cfg)?;
    let m = match opt(args, "--model") {
        Some(id) => all.into_iter().find(|m| m["id"] == id).ok_or_else(|| format!("no model {id} (nextcuda models search --kind audio)"))?,
        None => all.into_iter().find(|m| models::kind_of(m) == "audio").ok_or("no audio model (nextcuda models pull minimax-music3)")?,
    };
    if models::kind_of(&m) != "audio" {
        return Err(format!("{} is a {} model, not an audio one", m["id"].as_str().unwrap_or("?"), models::kind_of(&m)));
    }
    // not while its files move to another drive (nextcuda models move)
    crate::drives::not_moving(cfg, m["id"].as_str().unwrap_or(""))?;
    let files: ModelFiles = m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect();
    Ok((m, files))
}

/// The load options: the registry entry's settings, `--set NAME=VALUE`s, the --opt-NAMEs taken at load
fn options(m: &Value, args: &[String]) -> Result<nextcuda_audio::LoadOptions, String> {
    let mut settings = std::collections::BTreeMap::new();
    for (k, v) in m["env"].as_object().into_iter().flatten() {
        if let Some(v) = v.as_str() {
            settings.insert(k.clone(), v.to_string());
        }
    }
    for (i, a) in args.iter().enumerate() {
        if a == "--set" {
            let (k, v) = args.get(i + 1).and_then(|x| x.split_once('=')).ok_or("--set NAME=VALUE")?;
            settings.insert(k.to_string(), v.to_string());
        }
    }
    let ks = engines();
    let k = nextcuda_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    // the --opt-NAMEs for the load: a request's own (a song's bpm, task ...) are left for the request
    let request_only = |n: &str| k.options.iter().any(|o| (o.name == n || o.env == n) && o.at == nextcuda_core::At::Request);
    let load: nextcuda_core::options::Given = super::engine_opts().iter().filter(|(n, _)| !request_only(n)).map(|(a, b)| (a.clone(), b.clone())).collect();
    for (var, v) in nextcuda_core::options::resolve(&load, k.options, nextcuda_core::At::Load, k.name)? {
        settings.insert(var, v);
    }
    // the silo variant's settings (every GPU of the process matching it): below all of the above (CONTRIBUTING rule 5)
    for line in nextcuda_core::variant_settings_into(k.archs, &[], k.options, &mut settings).map_err(|e| e.0)? {
        eprintln!("{line}");
    }
    Ok(nextcuda_audio::LoadOptions { settings })
}

fn gpu(args: &[String]) -> Result<Arc<nextcuda_core::Gpu>, String> {
    Ok(gpus(args)?.remove(0))
}

/// `--gpu 0` or `--gpu 0,1` (an engine that splits its stages over two cards takes the second too: MiniMax Music 3)
fn gpus(args: &[String]) -> Result<Vec<Arc<nextcuda_core::Gpu>>, String> {
    let list = opt(args, "--gpu").unwrap_or("0");
    let mut v = Vec::new();
    for i in list.split(',').filter(|x| !x.trim().is_empty()) {
        let i: usize = i.trim().parse().map_err(|_| format!("--gpu {list}: card numbers, comma separated"))?;
        v.push(nextcuda_core::Gpu::open(i).map_err(|e| e.0)?);
    }
    if v.is_empty() {
        v.push(nextcuda_core::Gpu::open(0).map_err(|e| e.0)?);
    }
    Ok(v)
}

fn num<T: std::str::FromStr>(args: &[String], k: &str) -> Result<Option<T>, String> {
    opt(args, k).map(|s| s.parse().map_err(|_| format!("{k}: {s}?"))).transpose()
}

fn gen(cfg: &Config, args: &[String]) -> Result<(), String> {
    let prompt = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    let lyrics = match (opt(args, "--lyrics"), opt(args, "--lyrics-file")) {
        (Some(l), _) => Some(l.replace("\\n", "\n")),
        (None, Some(f)) => Some(std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?),
        (None, None) => None,
    };
    nextcuda_core::use_kind("audio");
    let (m, files) = model(cfg, args)?;
    let ks = engines();
    let k = nextcuda_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &gs, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    let seed: u64 = num(args, "--seed")?.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_nanos() as u64 % 100_000).unwrap_or(0)
    });
    let mut voice = opt(args, "--voice").map(str::to_string);
    let reference = match opt(args, "--ref-audio") {
        Some(f) => {
            let b = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
            let (samples, rate) = nextcuda_audio::decode_audio(&b).map_err(|e| format!("{f}: {e}"))?;
            Some(nextcuda_audio::Reference { samples, rate, text: opt(args, "--ref-text").map(str::to_string) })
        }
        // a saved voice: its recording and transcript (for a model that clones)
        None => match (&voice, e.speech()) {
            (Some(v), Some(sp)) if !sp.voices.iter().any(|x| x.eq_ignore_ascii_case(v)) => {
                let lib = nextcuda_serve::voices::Library::of(&out_dir(cfg, &[]));
                if lib.get(v).is_none() {
                    return Err(format!("voice {v}: not one of the model's ({}) nor a saved one (nextcuda audio voice list)", sp.voices.join(", ")));
                }
                if !sp.clone {
                    return Err(format!("voice {v} is a saved voice: speak it with a model that clones (--model qwen3-tts-base)"));
                }
                let r = lib.reference(v)?;
                voice = None;
                Some(r)
            }
            _ => None,
        },
    };
    // the request's own --opt-NAMEs (those taken at load went into the load options)
    let mut given: nextcuda_core::options::Given = nextcuda_core::options::given(args).into_iter()
        .filter(|(n, _)| k.options.iter().any(|o| (o.name == n.as_str() || o.env == n.as_str()) && o.at != nextcuda_core::At::Load)).collect();
    // a score from a file (YuE2's abc: a cover's melody, or an earlier song's score with new words)
    if let Some(f) = opt(args, "--abc-file") {
        given.insert("abc".into(), std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?);
    }
    nextcuda_core::options::resolve(&given, k.options, nextcuda_core::At::Request, k.name)?;
    let req = AudioRequest {
        prompt: prompt.clone(),
        lyrics: lyrics.clone(),
        seconds: num(args, "--seconds")?,
        steps: num(args, "--steps")?,
        cfg: num(args, "--cfg")?,
        seed,
        extra: nextcuda_core::options::by_name(&given, k.options),
        voice: voice.clone(),
        language: opt(args, "--language").map(str::to_string),
        instructions: opt(args, "--instructions").map(str::to_string),
        reference,
        speakers: speakers(args)?,
        source: match opt(args, "--source") {
            Some(f) => Some(nextcuda_audio::read_audio(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?).map_err(|e| format!("{f}: {e}"))?),
            None => None,
        },
    };
    if req.source.is_some() && !e.sources() {
        return Err(format!("--source: {} makes no song from a recording (acestep does: --opt-task cover | repaint | edit; yue2 with its sheetsage file: a cover)", e.arch()));
    }
    let t0 = std::time::Instant::now();
    // frames a second of sound: speech 12.5, songs 25
    let fps = match e.arch() {
        "voxcpm2" => 6.25,
        "vibevoice" | "haru" => 7.5,
        nextcuda_audio_dotstts::ARCH => nextcuda_audio_dotstts::PPS as f64,
        nextcuda_audio_auk::ARCH => nextcuda_audio_auk::LPS as f64,
        nextcuda_audio_fireredtts3::ARCH => nextcuda_audio_fireredtts3::PPS as f64,
        nextcuda_audio_gepard::ARCH => nextcuda_audio_gepard::FPS as f64,
        nextcuda_audio_s2pro::ARCH => nextcuda_audio_s2pro::FPS as f64,
        _ if e.speech().is_some() => 12.5,
        _ => 25.0,
    };
    let mut phase = "";
    let mut mark = 0f64;
    // each phase's time (the time up to a report is its phase's) and its last count, in the order first seen
    let mut spans: Vec<(&'static str, f64, u32)> = Vec::new();
    let mut last = 0f64;
    let audio = e.generate(&req, &mut |s| {
        if s.phase != phase {
            if !phase.is_empty() {
                eprintln!();
            }
            phase = s.phase;
            mark = s.seconds;
        }
        let i = spans.iter().position(|x| x.0 == s.phase).unwrap_or_else(|| {
            spans.push((s.phase, 0.0, 0));
            spans.len() - 1
        });
        spans[i].1 += s.seconds - last;
        spans[i].2 = s.at;
        last = s.seconds;
        let rate = if s.phase == "tokens" && s.seconds > mark { s.at as f64 / (s.seconds - mark) } else { 0.0 };
        match s.phase {
            "tokens" => eprint!("\rtokens {}/{} ({:.1} s of sound)  {rate:.1} frames/s  {:.0} s   ", s.at, s.of, s.at as f64 / fps, s.seconds),
            _ => eprint!("\r{} {}/{}  {:.0} s   ", s.phase, s.at, s.of, s.seconds),
        }
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!();
    // no sound, a score (yue2's score-only: a recording's transcription): the score alone, named for the recording
    if audio.samples.is_empty() {
        let sc = e.score().ok_or("the engine made neither sound nor a score")?;
        let stem = opt(args, "--source").and_then(|f| Path::new(f).file_stem()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "score".into());
        let path = match opt(args, "--out").map(PathBuf::from) {
            Some(o) if o.is_dir() => o.join(format!("{stem}.abc")),
            Some(o) => o.with_extension("abc"),
            None => PathBuf::from(format!("{stem}.abc")),
        };
        std::fs::write(&path, &sc).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("score {}  ({} lines in {:.1} s)", path.display(), sc.lines().count(), t0.elapsed().as_secs_f64());
        return Ok(());
    }
    let parts: Vec<String> = spans.iter().map(|(p, t, n)| {
        let t = *t;
        match *p {
            "tokens" => format!("tokens {n} frames in {t:.1} s ({:.1} frames/s)", *n as f64 / t.max(1e-9)),
            "flow" => format!("flow {n} steps in {t:.1} s"),
            "decode" => format!("decode {n} windows in {t:.1} s"),
            p => format!("{p} {t:.1} s"),
        }
    }).collect();
    eprintln!("{}", parts.join(" · "));
    let id = m["id"].as_str().unwrap_or("audio");
    let name = format!("{id}-{seed}.wav");
    let path = match opt(args, "--out").map(PathBuf::from) {
        Some(o) if o.is_dir() => o.join(name),
        Some(o) => o,
        None => PathBuf::from(name),
    };
    let comment = match e.speech() {
        Some(_) => format!("model {id}, seed {seed}, voice {}, language {}, instructions {}", req.voice.as_deref().unwrap_or("-"),
                           req.language.as_deref().unwrap_or("auto"), req.instructions.as_deref().unwrap_or("-")),
        None => format!("model {id}, seed {seed}, steps {}, cfg {}", req.steps.unwrap_or(e.defaults().steps), req.cfg.unwrap_or(e.defaults().cfg)),
    };
    let lyr = lyrics.unwrap_or_default();
    audio.write_wav(&path, &[("INAM", &prompt), ("ICMT", &comment), ("ILYR", &lyr)])?;
    println!("saved {}  ({:.1} s of sound in {:.1} s)", path.display(), audio.seconds(), t0.elapsed().as_secs_f64());
    // the score it sang over, beside it (--abc-file it with the same seed and style and new lyrics: the same melody)
    if let Some(sc) = e.score() {
        let p = path.with_extension("abc");
        std::fs::write(&p, sc).map_err(|e| format!("{}: {e}", p.display()))?;
        println!("score {}", p.display());
    }
    Ok(())
}

/// `nextcuda audio transcribe FILE`: the recording written down by a recogniser in this process (inside the image)
fn transcribe(cfg: &Config, args: &[String]) -> Result<(), String> {
    let file = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    nextcuda_core::use_kind("audio");
    let mut margs = args.to_vec();
    let all = models::all(cfg)?;
    // no model named: the first registered recogniser
    if opt(args, "--model").is_none() && opt(args, "--dir").is_none() {
        let m = all.iter().find(|m| m["arch"] == nextcuda_audio_whisper::ARCH).ok_or("no recogniser registered (nextcuda models pull whisper-large-v3-turbo)")?;
        margs.extend(["--model".to_string(), m["id"].as_str().unwrap_or("").to_string()]);
    }
    let (m, files) = model(cfg, &margs)?;
    let ks = engines();
    let k = nextcuda_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &gs, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    if e.recogniser().is_none() {
        return Err(format!("{} makes sound; transcribe needs a recogniser (--model whisper-large-v3-turbo)", m["id"].as_str().unwrap_or("?")));
    }
    let b = std::fs::read(&file).map_err(|e| format!("{file}: {e}"))?;
    let (samples, rate) = nextcuda_audio::decode_audio(&b).map_err(|e| format!("{file}: {e}"))?;
    let given: nextcuda_core::options::Given = nextcuda_core::options::given(args).into_iter()
        .filter(|(n, _)| k.options.iter().any(|o| (o.name == n.as_str() || o.env == n.as_str()) && o.at != nextcuda_core::At::Load)).collect();
    nextcuda_core::options::resolve(&given, k.options, nextcuda_core::At::Request, k.name)?;
    let req = nextcuda_audio::TranscribeRequest {
        samples,
        rate,
        language: opt(args, "--language").map(str::to_string),
        translate: args.iter().any(|a| a == "--translate"),
        words: !args.iter().any(|a| a == "--no-words"),
        prompt: opt(args, "--prompt").map(str::to_string),
        extra: nextcuda_core::options::by_name(&given, k.options),
    };
    let t0 = std::time::Instant::now();
    let t = e.transcribe(&req, &mut |s| {
        eprint!("\r{} {}/{} frames  {:.1} s   ", s.phase, s.at, s.of, s.seconds);
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!();
    let took = t0.elapsed().as_secs_f64();
    if args.iter().any(|a| a == "--json") {
        let timed = |v: &[nextcuda_audio::Timed]| -> Vec<serde_json::Value> {
            v.iter().map(|x| serde_json::json!({"start": x.start, "end": x.end, "text": x.text, "probability": x.probability})).collect()
        };
        println!("{}", serde_json::json!({"text": t.text, "language": t.language, "duration": t.duration, "took": took,
                                          "segments": timed(&t.segments), "words": timed(&t.words)}));
    } else {
        for s in &t.segments {
            println!("[{:8.2} - {:8.2}] {}", s.start, s.end, s.text);
        }
        eprintln!("{:.1} s of recording ({}) in {took:.1} s, {} segments, {} words", t.duration, t.language, t.segments.len(), t.words.len());
    }
    Ok(())
}

/// `nextcuda audio isolate FILE`: the recording's voice kept and the rest taken away, by a voice isolator in this process
fn isolate(cfg: &Config, args: &[String]) -> Result<(), String> {
    let file = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    nextcuda_core::use_kind("audio");
    let mut margs = args.to_vec();
    if opt(args, "--model").is_none() && opt(args, "--dir").is_none() {
        let all = models::all(cfg)?;
        let m = all.iter().find(|m| m["arch"] == nextcuda_audio_voiceisolator::ARCH).ok_or("no voice isolator registered (nextcuda models pull voice-isolator)")?;
        margs.extend(["--model".to_string(), m["id"].as_str().unwrap_or("").to_string()]);
    }
    let (m, files) = model(cfg, &margs)?;
    let ks = engines();
    let k = nextcuda_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &gs, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    if !e.isolates() {
        return Err(format!("{} does not isolate voices (--model voice-isolator)", m["id"].as_str().unwrap_or("?")));
    }
    let b = std::fs::read(&file).map_err(|e| format!("{file}: {e}"))?;
    let (samples, rate) = nextcuda_audio::decode_audio(&b).map_err(|e| format!("{file}: {e}"))?;
    let secs = samples.len() as f64 / rate.max(1) as f64;
    let out_rate = opt(args, "--rate").map(|r| r.parse::<u32>().map_err(|_| format!("--rate {r}: a number of Hz"))).transpose()?;
    let req = nextcuda_audio::IsolateRequest { samples, rate, out_rate, ..Default::default() };
    let t0 = std::time::Instant::now();
    let out = e.isolate(&req, &mut |s| {
        eprint!("\r{} {}/{} windows  {:.1} s   ", s.phase, s.at, s.of, s.seconds);
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!();
    let took = t0.elapsed().as_secs_f64();
    let stem = Path::new(&file).with_extension("");
    let voice = opt(args, "--out").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(format!("{}.voice.wav", stem.display())));
    out.voice.write_wav(&voice, &[("ICMT", "voice isolated by voice-isolator")])?;
    println!("voice {}", voice.display());
    if let Some(bg) = opt(args, "--background") {
        out.background.write_wav(Path::new(bg), &[("ICMT", "the rest: the recording less its voice")])?;
        println!("rest  {bg}");
    }
    eprintln!("{secs:.1} s of recording in {took:.2} s (real-time factor {:.3})", took / secs.max(1e-9));
    Ok(())
}

fn check(cfg: &Config, args: &[String]) -> Result<(), String> {
    let dir = Path::new(args.first().filter(|a| !a.starts_with("--")).ok_or(USAGE)?);
    nextcuda_core::use_kind("audio");
    let (m, files) = model(cfg, args)?;
    let g = gpu(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let worst = if m["arch"] == nextcuda_audio_minimaxmusic3::ARCH {
        let gs = gpus(args)?;
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("ar,dit,voc").split(',').collect();
        let e = nextcuda_audio_minimaxmusic3::MiniMaxMusic3::load_on(&files, &gs[0], gs.get(1), &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_minimaxmusic3::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_breezetts2::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,codec").split(',').collect();
        let e = nextcuda_audio_breezetts2::BreezeTts2::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_breezetts2::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_qwen3tts::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,codec").split(',').collect();
        let e = nextcuda_audio_qwen3tts::Qwen3Tts::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_qwen3tts::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_voxcpm2::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,prefill,patches,vae").split(',').collect();
        let e = nextcuda_audio_voxcpm2::VoxCpm2::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_voxcpm2::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_vibevoice::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,voice,prefill,head,decode,semantic,frames").split(',').collect();
        let e = nextcuda_audio_vibevoice::VibeVoice::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_vibevoice::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_whisper::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("mel,encoder,logits,transcribe").split(',').collect();
        let e = nextcuda_audio_whisper::Whisper::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_whisper::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_acestep::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("text,te,enc,velocity,sample,vae").split(',').collect();
        let e = nextcuda_audio_acestep::AceStep::load(&files, std::slice::from_ref(&g), &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_acestep::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_yue2::ARCH && opt(args, "--stages").is_some_and(|st| st.split(',').all(|x| nextcuda_audio_yue2::sheet::check::STAGES.contains(&x))) {
        // SheetSage2's stages alone: its file, on the first card given
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or_default().split(',').collect();
        let p = files.get("sheetsage").ok_or("the model has no sheetsage file (SheetSage2: a cover's score)")?;
        let e = nextcuda_audio_yue2::sheet::SheetSage::load(p, &g).map_err(|e| e.0)?;
        nextcuda_audio_yue2::sheet::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_yue2::ARCH {
        let gs = gpus(args)?;
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("tokens,ar,neg,noise,vel,steps,solve,vae").split(',').collect();
        let e = nextcuda_audio_yue2::Yue2::load(&files, &gs, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_yue2::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_haru::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("codec,prompt,frames").split(',').collect();
        let e = nextcuda_audio_haru::Haru::load(&files, std::slice::from_ref(&g), &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_haru::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_voiceisolator::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("spec,net,chunk,clips").split(',').collect();
        let e = nextcuda_audio_voiceisolator::VoiceIsolator::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_voiceisolator::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_voxtraltts::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,flow,codec").split(',').collect();
        let e = nextcuda_audio_voxtraltts::VoxtralTts::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_voxtraltts::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_s2pro::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,codec").split(',').collect();
        let e = nextcuda_audio_s2pro::S2Pro::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_s2pro::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_gepard::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("ids,codes,prefix,prefill,frames,codec").split(',').collect();
        let e = nextcuda_audio_gepard::Gepard::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_gepard::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_fireredtts3::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("tokens,speaker,redae,prefill,dit,patches,codec").split(',').collect();
        let e = nextcuda_audio_fireredtts3::FireRedTts3::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_fireredtts3::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_auk::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("mel,tower,ids,text,vae,dit,sample").split(',').collect();
        let e = nextcuda_audio_auk::Auk::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_auk::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_dotstts::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("tokens,speaker,vae,prefill,patches,codec").split(',').collect();
        let e = nextcuda_audio_dotstts::DotsTts::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_dotstts::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_ming3::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("text,prompt,spk,venc,prefill,steps,decode").split(',').collect();
        let e = nextcuda_audio_ming3::Ming3::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_ming3::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_libratts::libra::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,codec").split(',').collect();
        let e = nextcuda_audio_libratts::libra::Libra::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_libratts::libra::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_mosssfx::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("text,te,dit,velocity,noise,sample,vae").split(',').collect();
        let e = nextcuda_audio_mosssfx::MossSfx::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_mosssfx::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextcuda_audio_zonos3::ARCH {
        let stages: Vec<String> = opt(args, "--stages").unwrap_or("lm,decoder").split(',').map(str::to_string).collect();
        let e = nextcuda_audio_zonos3::Zonos3::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextcuda_audio_zonos3::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?;
        0.0
    } else {
        return Err(format!("check knows {}, {}, {}, {}, {}, {} and {}", nextcuda_audio_yue2::ARCH, nextcuda_audio_minimaxmusic3::ARCH, nextcuda_audio_breezetts2::ARCH, nextcuda_audio_qwen3tts::ARCH,
                           nextcuda_audio_voxcpm2::ARCH, nextcuda_audio_whisper::ARCH, nextcuda_audio_acestep::ARCH));
    };
    println!("worst relative error {worst:.2e}");
    Ok(())
}

/// The music server's container (`audio serve` in the foreground, `audio start` in the background)
const SERVED: crate::served::Served = crate::served::Served { name: "nextcuda-audio", kind: "audio", port: "8087" };

/// Where songs go: --out, NS_AUDIO_OUT, ~/.local/share/nextcuda/audio
fn out_dir(cfg: &Config, args: &[String]) -> PathBuf {
    opt(args, "--out").map(PathBuf::from).or_else(|| cfg.get("NS_AUDIO_OUT").map(PathBuf::from)).unwrap_or_else(|| {
        PathBuf::from(format!("{}/.local/share/nextcuda/audio", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())))
    })
}

/// `nextcuda audio serve`: from the host, the build image as container `nextcuda-audio` (the GPU, the program and its
/// libraries, the registry, the model's files read-only, the output directory) running this command inside with
/// `--here`; there, the engine loaded and served (nextcuda_serve::audio)
fn serve(cfg: &Config, args: &[String], detach: bool) -> Result<(), String> {
    let id = args.first().filter(|a| !a.starts_with("--")).map(String::as_str);
    let mut margs = args.to_vec();
    if let Some(i) = id {
        margs.extend(["--model".to_string(), i.to_string()]);
    }
    let (m, files) = model(cfg, &margs)?;
    let model_id = m["id"].as_str().unwrap_or("audio").to_string();
    let out = out_dir(cfg, args);
    if args.iter().any(|a| a == "--here") {
        return serve_here(&m, files, args, out, cfg);
    }
    // no container program asked for: the server is this program, as a process (as the image server)
    if crate::native::native(cfg) {
        options(&m, args)?;
        if args.iter().any(|a| a == "--wfe") && !nextcuda_serve::wfe::exists(&cfg.dist.join("wfe"), "audio/index.html") {
            return Err(format!("{}: the web front end is not built yet (./build.sh wfe)", cfg.dist.join("wfe").display()));
        }
        std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        let name = SERVED.name_for(args)?;
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut a = vec!["audio".to_string(), "serve".into(), model_id.clone()];
        let mut it = args.iter().skip(if id.is_some() { 1 } else { 0 });
        while let Some(x) = it.next() {
            if x == "--out" || x == "--model" || x == "--slot" {
                it.next();
                continue;
            }
            a.push(x.clone());
        }
        a.extend(["--out".into(), out.to_string_lossy().into_owned(), "--here".into()]);
        let port = opt(args, "--port").unwrap_or(SERVED.port).to_string();
        return crate::native::launch(cfg, &name, &port, &exe, &a, !detach);
    }
    use crate::container::{mount, Ce};
    // the engine options checked here, before a container starts (they travel inside with the other arguments)
    options(&m, args)?;
    let ce = Ce::new(cfg)?;
    ce.need_image()?;
    for f in ["nextcuda", "libnextcuda-audio.so"] {
        crate::service::need_dist(cfg, f)?;
    }
    if args.iter().any(|a| a == "--wfe") && !nextcuda_serve::wfe::exists(&cfg.dist.join("wfe"), "audio/index.html") {
        return Err(format!("{}: the web front end is not built yet (./build.sh wfe)", cfg.dist.join("wfe").display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let name = SERVED.name_for(args)?;
    if ce.running(&name) {
        return Err(format!("{name} is running already ({} stop {name})", ce.bin));
    }
    ce.remove(&name);
    // --init: the server is not PID 1, so a stop's SIGTERM ends it (PID 1 ignores signals it does not handle)
    let mut a = SERVED.run_args(detach, args)?;
    a.extend(ce.user_args());
    a.extend(ce.gpu_args());
    a.extend(mount(&cfg.dist, "/app", true));
    let reg = models::registry(cfg);
    let mut dirs = std::collections::BTreeSet::new();
    let mut paths: Vec<PathBuf> = files.values().cloned().collect();
    if let Some(d) = opt(args, "--dir") {
        paths.push(PathBuf::from(d));
    }
    paths.push(reg.clone());
    for p in paths {
        let d = if p.is_dir() { p } else { p.parent().map(PathBuf::from).unwrap_or_default() };
        if !d.as_os_str().is_empty() && d.exists() && dirs.insert(d.clone()) {
            a.extend(mount(&d, &d.to_string_lossy(), true));
        }
    }
    a.extend(mount(&out, &out.to_string_lossy(), false));
    a.extend(["-e".into(), format!("NS_REGISTRY={}", reg.display()), "-e".into(), "ONEAPI_DEVICE_SELECTOR=level_zero:*".into()]);
    // the engines' own settings from the configuration (NS_MM3_INT8=1 ...)
    for (k, v) in cfg.with_prefix("NS_MM3_").into_iter().chain(cfg.with_prefix("NS_Q3T_")).chain(cfg.with_prefix("NS_VCP_")).chain(cfg.with_prefix("NS_BZ2_")).chain(cfg.with_prefix("NS_WH_"))
        .chain(cfg.with_prefix("NSD_")) {
        a.extend(["-e".into(), format!("{k}={v}")]);
    }
    a.extend([ce.image.clone(), "bash".into(), "-c".into(),
              "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextcuda audio serve \"$@\"".into(), "nextcuda".into()]);
    if opt(args, "--dir").is_none() {
        a.push(model_id);
    }
    let mut it = args.iter().skip(if id.is_some() { 1 } else { 0 });
    while let Some(x) = it.next() {
        if x == "--out" || x == "--model" || x == "--slot" {
            it.next();
            continue;
        }
        a.push(x.clone());
    }
    a.extend(["--out".into(), out.to_string_lossy().into_owned(), "--here".into()]);
    SERVED.launch(&ce, &a, detach)
}

fn serve_here(m: &Value, files: ModelFiles, args: &[String], out: PathBuf, cfg: &Config) -> Result<(), String> {
    nextcuda_core::use_kind("audio");
    let ks = engines();
    let k = nextcuda_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let g = gs[0].clone();
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &gs, &options(m, args)?, &mut log).map_err(|e| e.0)?;
    let wfe = args.iter().any(|a| a == "--wfe").then(|| cfg.dist.join("wfe"));
    let cors: Vec<String> = opt(args, "--cors").map(str::to_string).or(cfg.get("NS_CORS")).map(|c| c.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_default();
    let addr = format!("{}:{}", opt(args, "--host").unwrap_or("127.0.0.1"), opt(args, "--port").unwrap_or("8087"));
    let mut srv = nextcuda_serve::audio::AudioServer::new(m["id"].as_str().unwrap_or("audio").to_string(), g, e, Some(out), wfe, cors)?;
    srv.idle = crate::served::idle_exit(args)?;
    srv.license = nextcuda_serve::page::licence_of(m);
    srv.keep = nextcuda_serve::audio::keep_patterns(m);
    Arc::new(srv).run(&addr)
}

/// `nextcuda audio voice ...`: the saved voices (beside the audio output: list, add and remove here; design through
/// the front door, whose voice-design model reads the sample)
fn voice(cfg: &Config, args: &[String]) -> Result<(), String> {
    let lib = nextcuda_serve::voices::Library::of(&out_dir(cfg, args));
    let name = args.get(1).filter(|a| !a.starts_with("--")).map(String::as_str).or_else(|| opt(args, "--name")).unwrap_or("");
    let replace = args.iter().any(|a| a == "--replace");
    match args.first().map(String::as_str) {
        Some("list" | "ls") | None => {
            let list = lib.list();
            if list.is_empty() {
                println!("no saved voices ({}); nextcuda audio voice add NAME --sample FILE", lib.dir.display());
            }
            for v in list {
                let s = |k: &str| v[k].as_str().unwrap_or("").to_string();
                let enrolled = lib.enrolled(&s("name"));
                println!("{:<16} {:<6} {:>5.1} s  {}{}{}", s("name"), s("kind"), v["seconds"].as_f64().unwrap_or(0.0),
                         if s("description").is_empty() { String::new() } else { format!("{} - ", s("description")) },
                         if s("text").is_empty() { "(no transcript: an x-vector clone)".into() } else { format!("\"{}\"", s("text")) },
                         if enrolled.is_empty() { String::new() } else { format!("  [enrolled: {}]", enrolled.join(", ")) });
            }
            Ok(())
        }
        Some("add") => {
            let f = opt(args, "--sample").ok_or("--sample FILE: the recording to clone")?;
            let b = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
            let v = lib.add(name, &b, opt(args, "--text"), opt(args, "--description"), opt(args, "--language"), "clone",
                            &format!("a recording ({})", Path::new(f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()), replace)?;
            println!("saved voice {name}: {:.1} s at {} Hz{}", v["seconds"].as_f64().unwrap_or(0.0), v["rate"],
                     if v["text"].is_null() { " (no --text: cloned from its timbre alone; with the transcript the clone is closer)" } else { "" });
            Ok(())
        }
        Some("design") => {
            // through the front door: it loads the voice-design model and saves what it reads
            let ins = opt(args, "--instructions").or_else(|| opt(args, "--description")).ok_or("--instructions \"the voice: age, gender, timbre, pace ...\"")?;
            let mut b = serde_json::json!({"name": name, "instructions": ins, "replace": replace});
            for (k, f) in [("text", "--text"), ("language", "--language"), ("model", "--model")] {
                if let Some(v) = opt(args, f) {
                    b[k] = serde_json::json!(v);
                }
            }
            if let Some(n) = num::<u64>(args, "--seed")? {
                b["seed"] = serde_json::json!(n);
            }
            let reg = models::registry(cfg);
            let token = cfg.get("NS_API_TOKEN").or_else(|| {
                std::fs::read_to_string(reg.with_file_name("serve.json")).ok()
                    .and_then(|t| serde_json::from_str::<Value>(&t).ok()).and_then(|v| v["token"].as_str().map(str::to_string))
            }).ok_or("the front door's token (NS_API_TOKEN, or serve.json beside the registry): is nextcuda serve running?")?;
            let port = cfg.get("NS_SERVE_PORT").unwrap_or_else(|| "8000".into());
            let t = nextcuda_serve::http::Target::Tcp(format!("127.0.0.1:{port}"));
            eprintln!("designing {name} through the front door (:{port}) ...");
            let r = nextcuda_serve::http::rpc(&t, &token, "audio.voices.design", &b, 900)?;
            println!("saved voice {name}: {:.1} s, seed {}  - \"{}\"", r["voice"]["seconds"].as_f64().unwrap_or(0.0), r["seed"],
                     r["voice"]["text"].as_str().unwrap_or(""));
            Ok(())
        }
        Some("enroll") => enroll(cfg, &lib, name, args),
        Some("rm" | "remove" | "delete") => {
            lib.remove(name)?;
            println!("removed voice {name}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

/// Voxtral's files for an enrolment: --gguf FILE, --dir or --model, else the first registered voxtral-tts model
fn vxt_files(cfg: &Config, args: &[String]) -> Result<ModelFiles, String> {
    let arch = nextcuda_audio_voxtraltts::ARCH;
    if let Some(f) = opt(args, "--gguf") {
        return Ok([("model".to_string(), PathBuf::from(f))].into_iter().collect());
    }
    if opt(args, "--dir").is_some() || opt(args, "--model").is_some() {
        let (m, f) = model(cfg, args)?;
        if m["arch"] != arch {
            return Err(format!("{}: not a {arch} model", m["id"].as_str().unwrap_or("?")));
        }
        return Ok(f);
    }
    let m = models::all(cfg)?.into_iter().find(|m| m["arch"] == arch).ok_or_else(|| format!("no {arch} model: --gguf FILE, --dir DIR or --model ID"))?;
    Ok(m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect())
}

/// Voxtral's fit settings from the command line (enroll.py's flags)
fn vxt_options(args: &[String]) -> Result<nextcuda_audio_voxtraltts::enrol::Options, String> {
    let mut o = nextcuda_audio_voxtraltts::enrol::Options::default();
    o.steps = num(args, "--steps")?.unwrap_or(o.steps);
    o.relax = num(args, "--relax")?.unwrap_or(o.relax);
    o.lr = num(args, "--lr")?.unwrap_or(o.lr);
    o.commit = num(args, "--commit")?.unwrap_or(o.commit);
    o.seconds = num(args, "--seconds")?.unwrap_or(o.seconds);
    o.seed = num(args, "--seed")?.unwrap_or(o.seed);
    o.mode = num(args, "--mode")?.unwrap_or(o.mode);
    if o.steps == 0 || !(0.0..=1.0).contains(&o.relax) || o.lr <= 0.0 || o.seconds <= 0.0 || !(0..=3).contains(&o.mode) {
        return Err("--steps above 0, --relax 0 to 1, --lr and --seconds above 0, --mode 0 to 3".into());
    }
    Ok(o)
}

/// The GGUF of Voxtral's files
fn vxt_gguf(files: &ModelFiles) -> Result<PathBuf, String> {
    files.get("model").cloned().ok_or_else(|| format!("{}: no model file", nextcuda_audio_voxtraltts::ARCH))
}

/// `nextcuda audio voice enroll NAME [--arch voxtral-tts | libra-tts]`: a saved voice fitted for Voxtral TTS
/// (experimental; no encoder in its open weights) - its codes fitted through the codec's decoder on a GPU in Rust
/// (voxtraltts::enrol: the frozen decoder's backward pass on the voxtraltts silo's kernels), kept with the voice
/// (`<voice>/enrolled/voxtral-tts.npy`, the report and the decoder's reconstruction beside them); or Libra-TTS's row.
/// Run here on the card (hold the GPU run lock around it by hand: nextcuda's front door has no enrolment job).
fn enroll(cfg: &Config, lib: &nextcuda_serve::voices::Library, name: &str, args: &[String]) -> Result<(), String> {
    let arch = opt(args, "--arch").unwrap_or(nextcuda_audio_voxtraltts::ARCH);
    if arch == nextcuda_audio_libratts::libra::ARCH {
        return enroll_libra(cfg, lib, name, args);
    }
    if arch != nextcuda_audio_voxtraltts::ARCH {
        return Err(format!("--arch {arch}: only {} and {} enroll voices", nextcuda_audio_voxtraltts::ARCH, nextcuda_audio_libratts::libra::ARCH));
    }
    let sample = lib.sample_path(name).ok_or_else(|| format!("no saved voice {name:?} (nextcuda audio voice list)"))?;
    let o = vxt_options(args)?;
    let gguf = vxt_gguf(&vxt_files(cfg, args)?)?;
    let out = sample.parent().ok_or("the voice's directory")?.join("enrolled");
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let b = std::fs::read(&sample).map_err(|e| format!("{}: {e}", sample.display()))?;
    let (samples, rate) = nextcuda_audio::decode_audio(&b).map_err(|e| format!("{}: {e}", sample.display()))?;
    nextcuda_core::use_kind("audio");
    let g = gpu(args)?;
    eprintln!("enrolling {name} for {arch} on {} ({} steps) ...", g.name, o.steps);
    let t0 = std::time::Instant::now();
    let (codes, wave, rep) = nextcuda_audio_voxtraltts::enrol::enroll(&gguf, &g, &samples, rate, &o, &mut |s| eprintln!("{s}"), &mut |l| println!("{l}"))
        .map_err(|e| e.0)?;
    // written beside, then moved in: a speech request never reads half a file
    let (tmp, tmp_rep, tmp_wav) = (out.join(format!(".{arch}.npy")), out.join(format!(".{arch}.json")), out.join(format!(".{arch}.wav")));
    nextcuda_audio_voxtraltts::enrol::write_codes(&tmp, &codes).map_err(|e| e.0)?;
    std::fs::write(&tmp_rep, serde_json::to_string_pretty(&rep).unwrap_or_default()).map_err(|e| format!("{}: {e}", tmp_rep.display()))?;
    nextcuda_audio::Audio { rate: nextcuda_audio_voxtraltts::RATE, channels: 1, samples: wave }.write_wav(&tmp_wav, &[])?;
    for ext in ["npy", "json", "wav"] {
        let (from, to) = (out.join(format!(".{arch}.{ext}")), out.join(format!("{arch}.{ext}")));
        std::fs::rename(&from, &to).map_err(|e| format!("{}: {e}", to.display()))?;
    }
    println!("enrolled {name} for {arch} on {} in {:.1} s (fit {} s): {} (experimental: Voxtral speaks it as \"voice\": \"{name}\")", g.name,
             t0.elapsed().as_secs_f64(), rep["fit_s"], out.join(format!("{arch}.npy")).display());
    Ok(())
}

/// `nextcuda audio voxtral-fit ...`: Voxtral's enrolment of any recording (enroll.py's command line on the GPU: the
/// codes, the report, the decoder's speech of them), the fit's decoder on given codes (`--decode`: a check against
/// enroll.py's reconstruction), or the fit's kernels against the host's (`--check-kernels`)
fn voxtral_fit(cfg: &Config, args: &[String]) -> Result<(), String> {
    use nextcuda_audio_voxtraltts::enrol;
    nextcuda_core::use_kind("audio");
    let g = gpu(args)?;
    if args.iter().any(|a| a == "--check-kernels") {
        let r = enrol::check_kernels(&g, &mut |s| eprintln!("{s}")).map_err(|e| e.0)?;
        println!("{r}");
        return Ok(());
    }
    let read = |p: &str| -> Result<(Vec<f32>, u32), String> {
        let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
        nextcuda_audio::decode_audio(&b).map_err(|e| format!("{p}: {e}"))
    };
    let gguf = vxt_gguf(&vxt_files(cfg, args)?)?;
    let out = PathBuf::from(opt(args, "--out").ok_or("--out FILE")?);
    if let Some(c) = opt(args, "--decode") {
        let codes = enrol::read_codes(Path::new(c)).map_err(|e| e.0)?;
        let reference = opt(args, "--audio").map(read).transpose()?;
        let (w, parts) = enrol::decode_codes(&gguf, &g, &codes, reference.as_ref().map(|(s, r)| (s.as_slice(), *r)), num(args, "--mode")?.unwrap_or(0))
            .map_err(|e| e.0)?;
        nextcuda_audio::Audio { rate: nextcuda_audio_voxtraltts::RATE, channels: 1, samples: w }.write_wav(&out, &[])?;
        if let Some(p) = parts {
            println!("{}", serde_json::json!({"wave": p.wave, "stft": p.stft, "mel": p.mel}));
        }
        return Ok(());
    }
    let (samples, rate) = read(opt(args, "--audio").ok_or("--audio FILE: the recording")?)?;
    let o = vxt_options(args)?;
    let (codes, wave, mut rep) = enrol::enroll(&gguf, &g, &samples, rate, &o, &mut |s| eprintln!("{s}"), &mut |l| println!("{l}")).map_err(|e| e.0)?;
    enrol::write_codes(&out, &codes).map_err(|e| e.0)?;
    nextcuda_audio::Audio { rate: nextcuda_audio_voxtraltts::RATE, channels: 1, samples: wave }.write_wav(&out.with_extension("wav"), &[])?;
    if let Some(r) = opt(args, "--report") {
        std::fs::write(r, serde_json::to_string_pretty(&rep).unwrap_or_default()).map_err(|e| format!("{r}: {e}"))?;
    }
    if let Some(h) = rep.as_object_mut() {
        h.remove("history");
    }
    eprintln!("{}: {rep}", out.display());
    Ok(())
}

/// A saved voice's language as Libra's code (en unless the record says another it speaks)
fn libra_lang(rec: &Value) -> &'static str {
    match rec["language"].as_str().unwrap_or("").to_lowercase().as_str() {
        "chinese" | "zh" => "zh",
        "japanese" | "ja" => "ja",
        "korean" | "ko" => "ko",
        "german" | "de" => "de",
        "french" | "fr" => "fr",
        "spanish" | "es" => "es",
        "italian" | "it" => "it",
        "portuguese" | "pt" => "pt",
        "russian" | "ru" => "ru",
        _ => "en",
    }
}

/// Libra's files for an enrolment: --dir or --model, else NS_LIBRA_CHECKPOINT's download, else the first registered
/// libra-tts model
fn libra_files(cfg: &Config, args: &[String]) -> Result<ModelFiles, String> {
    let arch = nextcuda_audio_libratts::libra::ARCH;
    if opt(args, "--dir").is_some() || opt(args, "--model").is_some() {
        let (m, f) = model(cfg, args)?;
        if m["arch"] != arch {
            return Err(format!("{}: not a {arch} model", m["id"].as_str().unwrap_or("?")));
        }
        return Ok(f);
    }
    if let Some(d) = cfg.get("NS_LIBRA_CHECKPOINT").map(PathBuf::from).filter(|p| p.is_dir()) {
        return nextcuda_audio_libratts::libra::files_in(&d).map_err(|e| e.0);
    }
    let m = models::all(cfg)?.into_iter().find(|m| m["arch"] == arch)
        .ok_or_else(|| format!("no {arch} model: --dir DOWNLOAD, --model ID or NS_LIBRA_CHECKPOINT"))?;
    Ok(m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect())
}

/// `nextcuda audio voice enroll NAME [--arch libra-tts] [--gpu N] [--steps 400] [--lr 0.01] [--residual 0.5]
/// [--frames-per-step N] [--seed N] [--init-voice V] [--init-scale X] [--init ROW.npy] [--plan FILE]`: a saved voice's
/// row fitted for Libra-TTS on a GPU (libra::enrol: the frozen model's backward pass) - its recording's codes from the
/// codec's encoder, its transcript as the prompt, started from the recording's x-vector when
/// `<voice>/enrolled/libra-tts.xvec.npy` is there, else from the nearest built-in voice; kept as
/// `<voice>/enrolled/libra-tts.npy` with its report beside it. Libra then speaks it as `"voice": NAME` (cloning on:
/// NS_LIBRA_CLONING=1). As nextsycl's `enroll_libra`, run here on the card (no container step).
fn enroll_libra(cfg: &Config, lib: &nextcuda_serve::voices::Library, name: &str, args: &[String]) -> Result<(), String> {
    use nextcuda_audio_libratts::libra::{enrol, read_row, ARCH};
    if let Some(a) = opt(args, "--arch").filter(|a| *a != ARCH) {
        return Err(format!("--arch {a}: only {ARCH} enrolls voices here"));
    }
    let sample = lib.sample_path(name).ok_or_else(|| format!("no saved voice {name:?} (nextcuda audio voice list)"))?;
    let rec = lib.get(name).ok_or_else(|| format!("no saved voice {name:?}"))?;
    let text = rec["text"].as_str().filter(|t| !t.trim().is_empty())
        .ok_or_else(|| format!("voice {name}: no transcript (nextcuda audio voice add {name} --sample ... --text ... --replace)"))?.to_string();
    let files = libra_files(cfg, args)?;
    let out = sample.parent().ok_or("the voice's directory")?.join("enrolled");
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut o = enrol::Options { frames_per_step: 400, ..Default::default() };
    o.steps = num(args, "--steps")?.unwrap_or(o.steps);
    o.lr = num(args, "--lr")?.unwrap_or(o.lr);
    o.residual = num(args, "--residual")?.unwrap_or(o.residual);
    o.frames_per_step = num(args, "--frames-per-step")?.unwrap_or(o.frames_per_step);
    o.seed = num(args, "--seed")?.unwrap_or(o.seed);
    o.init_scale = num(args, "--init-scale")?.unwrap_or(o.init_scale);
    o.init = opt(args, "--init-voice").map(str::to_string);
    if let Some(p) = opt(args, "--plan") {
        o.plan = Some(enrol::read_plan(Path::new(p)).map_err(|e| e.0)?);
    }
    let mut row = match opt(args, "--init") {
        Some(p) => {
            o.init = Some(p.to_string());
            Some(read_row(Path::new(p)).map_err(|e| e.0)?)
        }
        None => None,
    };
    let xvec = out.join(format!("{ARCH}.xvec.npy"));
    if row.is_none() && o.init.is_none() && xvec.is_file() {
        row = Some(read_row(&xvec).map_err(|e| e.0)?);
        o.init = Some(xvec.display().to_string());
    }
    let b = std::fs::read(&sample).map_err(|e| format!("{}: {e}", sample.display()))?;
    let (samples, rate) = nextcuda_audio::decode_audio(&b).map_err(|e| format!("{}: {e}", sample.display()))?;
    let clips = vec![enrol::ClipIn { wav: sample.display().to_string(), samples, rate, text, lang: libra_lang(&rec).into(), codes: None }];
    nextcuda_core::use_kind("audio");
    let g = gpu(args)?;
    eprintln!("enrolling {name} for {ARCH} on {} ({} steps) ...", g.name, o.steps);
    let t0 = std::time::Instant::now();
    let (v, rep) = enrol::enroll(&files, &g, &clips, &o, row, &mut |s| eprintln!("{s}"), &mut |l| println!("{l}")).map_err(|e| e.0)?;
    // written beside, then moved in: a speech request never reads half a row
    let (tmp, tmp_rep) = (out.join(format!(".{ARCH}.npy")), out.join(format!(".{ARCH}.json")));
    enrol::write_row(&tmp, &v).map_err(|e| e.0)?;
    std::fs::write(&tmp_rep, serde_json::to_string_pretty(&rep).unwrap_or_default()).map_err(|e| format!("{}: {e}", tmp_rep.display()))?;
    for ext in ["npy", "json"] {
        let (from, to) = (out.join(format!(".{ARCH}.{ext}")), out.join(format!("{ARCH}.{ext}")));
        std::fs::rename(&from, &to).map_err(|e| format!("{}: {e}", to.display()))?;
    }
    println!("enrolled {name} for {ARCH} on {} in {:.1} s (fit {} s): {} (Libra speaks it as \"voice\": \"{name}\" with NS_LIBRA_CLONING=1)",
             g.name, t0.elapsed().as_secs_f64(), rep["seconds"], out.join(format!("{ARCH}.npy")).display());
    Ok(())
}

/// `nextcuda audio <command>`
pub fn cmd(cfg: &Config, args: &[String], selftest: impl Fn(&[String]) -> Result<(), String>) -> Result<(), String> {
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("engines") => {
            super::list_engines(engines().iter().map(|k| (k.archs.join(", "), k.name, k.options.to_vec())));
            Ok(())
        }
        Some("selftest") => selftest(rest),
        Some("gen") => gen(cfg, rest),
        Some("transcribe" | "stt") => transcribe(cfg, rest),
        Some("isolate") => isolate(cfg, rest),
        Some("check") => check(cfg, rest),
        Some("voice" | "voices") => voice(cfg, rest),
        Some("voxtral-fit") => voxtral_fit(cfg, rest),
        Some("addvoice" | "clonevoice") => voice(cfg, &[&["add".to_string()], rest].concat()),
        Some("designvoice") => voice(cfg, &[&["design".to_string()], rest].concat()),
        Some("serve") => serve(cfg, rest, false),
        Some("start") => SERVED.start(cfg, rest, |d| serve(cfg, rest, d)),
        Some("ps") => SERVED.ps(cfg, rest),
        Some("stop") => SERVED.stop(cfg, rest),
        Some("logs") => SERVED.logs(cfg, rest),
        _ => Err(USAGE.into()),
    }
}
