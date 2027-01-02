//! The catalog of supported models: the model cards (`model-cards/<kind>/<id>.yml`, read when it is needed -
//! `NS_MODEL_CARDS` names another directory; model-cards/README.md has the format). A card is one model: what it is,
//! every file it needs as a direct link pinned to a revision with its size and SHA-256, the settings its registry
//! entry gets, its prompt guide. `nextcuda models search` lists them; `nextcuda models pull <id>` downloads what is
//! missing, checks it, and registers the model.
//!
//! Files are keyed once and shared by key: a card defines a file (`key`, `url`, `size`, `sha256`, `path`) or names
//! one another card defines (two models naming the same file download it once); a file with the same content
//! already on the disk under another name (the Coder's shard 2 is the original's) is hard-linked, not fetched
//! again. Some parts are made locally rather than downloaded (Qwen3.8-Flash-Next's MTP draft layer is built by
//! Strata's tools): a model lists them under "local", and `pull` uses one it finds (the setting in nextcuda.conf,
//! or another registry entry's) or registers the model without it.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::config::Config;

/// The kinds of model, in the order `search` lists them
pub const KINDS: &[&str] = &["llm", "image", "video", "audio", "model3d", "lora"];

/// What a card says of its weights' licence: its name, whether it allows commercial use, the conditions it puts on it
pub const LICENSE_KEYS: &[&str] = &["license", "commercial", "license_note"];

/// The catalog: its files by key, its models (each card as JSON, its files as role -> key)
pub struct Catalog {
    pub files: Map<String, Value>,
    pub models: Vec<Value>,
    /// the cards' directory (a card's guide is relative to it)
    pub dir: PathBuf,
}

/// The model cards' directory: `NS_MODEL_CARDS`, else model-cards/ beside the program (a release), else in the
/// repository it was built in (dist/../model-cards)
pub fn cards_dir(cfg: &Config) -> PathBuf {
    if let Some(d) = cfg.get("NS_MODEL_CARDS") {
        return PathBuf::from(d);
    }
    let here = cfg.dist.join("model-cards");
    if here.is_dir() {
        return here;
    }
    cfg.dist.join("../model-cards")
}

impl Catalog {
    /// The cards of `cards_dir`
    pub fn load(cfg: &Config) -> Result<Catalog, String> {
        Catalog::from_dir(&cards_dir(cfg))
    }

    /// Every `<kind>/<id>.yml` under `dir`: checked (the id is the file's name, the kind its folder, each file
    /// defined once and every key named defined), in kind order, then by id
    pub fn from_dir(dir: &Path) -> Result<Catalog, String> {
        let mut cards = Vec::new();
        for kind in KINDS {
            let Ok(rd) = std::fs::read_dir(dir.join(kind)) else { continue };
            let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "yml" || x == "yaml")).collect();
            paths.sort();
            for p in paths {
                let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                let v: Value = serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?;
                let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                if v["id"].as_str() != Some(stem.as_str()) {
                    return Err(format!("{}: its id is not its file's name ({stem})", p.display()));
                }
                if v["kind"].as_str() != Some(kind) {
                    return Err(format!("{}: its kind is not its folder ({kind})", p.display()));
                }
                // the concurrency profile (crates/core profile.rs): bad values are refused here, with the card's name
                backplane_scheduler::profile::Profile::from_card(&v).map_err(|e| format!("{}: {e}", p.display()))?;
                summary_check(&v).map_err(|e| format!("{}: {e}", p.display()))?;
                meta_check(&v).map_err(|e| format!("{}: {e}", p.display()))?;
                trained_check(&v).map_err(|e| format!("{}: {e}", p.display()))?;
                cards.push((p, v));
            }
        }
        if cards.is_empty() {
            return Err(format!("{}: no model cards (<kind>/<id>.yml; NS_MODEL_CARDS names another directory)", dir.display()));
        }
        let mut files = Map::new();
        let mut models = Vec::with_capacity(cards.len());
        let mut named = Vec::new();
        for (p, mut v) in cards {
            // `files` (pulled with the model) and `optional_files` (pulled with --optional, or registered when already
            // there: parts a request may choose, too many to download by default - H3's stand-in text encoders)
            for block in ["files", "optional_files"] {
                if let Some(fs) = v.get_mut(block).and_then(Value::as_object_mut) {
                    for (role, f) in fs.iter_mut() {
                        if let Some(def) = f.as_object() {
                            let key = def.get("key").and_then(Value::as_str).ok_or_else(|| format!("{}: {block}.{role} has no key", p.display()))?.to_string();
                            let mut body = def.clone();
                            body.remove("key");
                            if files.get(&key).is_some_and(|x| x != &Value::Object(body.clone())) {
                                return Err(format!("{}: {block}.{role}: {key} defined otherwise in another card", p.display()));
                            }
                            files.insert(key.clone(), Value::Object(body));
                            *f = Value::String(key);
                        } else if let Some(key) = f.as_str() {
                            named.push((p.clone(), role.clone(), key.to_string()));
                        } else {
                            return Err(format!("{}: {block}.{role}: a file (key, url or made, size, sha256, path) or another card's file key", p.display()));
                        }
                    }
                }
            }
            models.push(v);
        }
        for (p, role, key) in named {
            if !files.contains_key(&key) {
                return Err(format!("{}: files.{role} names {key}, which no card defines", p.display()));
            }
        }
        // the inline annotations of each architecture (annotations.yml), on every card of it that has none of its own
        let ann_path = dir.join("annotations.yml");
        if let Ok(text) = std::fs::read_to_string(&ann_path) {
            let by_arch: Value = serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", ann_path.display()))?;
            for (arch, a) in by_arch.as_object().into_iter().flatten() {
                let list = a.get("list").and_then(Value::as_array).ok_or_else(|| format!("{}: {arch}: no list", ann_path.display()))?;
                for (i, x) in list.iter().enumerate() {
                    for k in ["syntax", "does", "tested"] {
                        if x.get(k).and_then(Value::as_str).is_none_or(str::is_empty) {
                            return Err(format!("{}: {arch}: entry {i} has no {k}", ann_path.display()));
                        }
                    }
                }
                for m in models.iter_mut().filter(|m| s(m, "arch") == *arch && m.get("annotations").is_none()) {
                    m["annotations"] = Value::Array(list.clone());
                    if let Some(n) = a.get("note") {
                        m["annotations_note"] = n.clone();
                    }
                }
            }
        }
        let mut ids = BTreeSet::new();
        for m in &models {
            if !ids.insert(s(m, "id")) {
                return Err(format!("{}: two cards", s(m, "id")));
            }
        }
        Ok(Catalog { files, models, dir: dir.to_path_buf() })
    }

    /// The prompt guide (Markdown) for a registry entry: its card's (the one it was pulled from, or of its id), else
    /// a card's of the same kind and architecture, else of the same kind
    pub fn guide(&self, entry: &Value) -> Option<String> {
        let kind = entry.get("kind").and_then(Value::as_str).unwrap_or("llm");
        let has = |m: &&Value| m.get("guide").and_then(Value::as_str).is_some();
        let card = [s(entry, "catalog"), s(entry, "id")].iter().find_map(|id| self.models.iter().filter(has).find(|m| !id.is_empty() && s(m, "id") == *id))
            .or_else(|| self.models.iter().filter(has).find(|m| s(m, "kind") == kind && s(m, "arch") == s(entry, "arch")))
            // the kind's guide: the one the most of its architectures share (a model's own guide is not the kind's)
            .or_else(|| {
                let of_kind: Vec<&Value> = self.models.iter().filter(has).filter(|m| s(m, "kind") == kind).collect();
                let count = |m: &Value| {
                    let mut archs: Vec<String> = of_kind.iter().filter(|x| s(x, "guide") == s(m, "guide")).map(|x| s(x, "arch")).collect();
                    archs.sort();
                    archs.dedup();
                    archs.len()
                };
                of_kind.iter().copied().fold(None::<&Value>, |best, m| match best {
                    Some(b) if count(b) >= count(m) => Some(b),
                    _ => Some(m),
                })
            })?;
        let text = std::fs::read_to_string(self.dir.join(s(card, "guide"))).ok()?;
        Some(match Self::annotations_md(card) {
            Some(md) => text.trim_end().to_string() + &md,
            None => text,
        })
    }

    pub fn model(&self, id: &str) -> Option<&Value> {
        self.models.iter().find(|m| m["id"] == id)
    }

    /// The summary of every entry that has none of its own, from the card its `catalog` names - read live, so a card's
    /// new summary shows without pulling again. The registry's file is not rewritten.
    pub fn fill_summary(&self, entries: &mut [Value]) {
        for e in entries.iter_mut().filter(|e| e.get("summary").is_none()) {
            if let Some(t) = self.model(&s(e, "catalog")).and_then(|c| c.get("summary")) {
                e["summary"] = t.clone();
            }
        }
    }

    /// The licence of every entry that has none, from the card its `catalog` names (an entry registered before cards
    /// carried it): `license`, `commercial`, `license_note`. The registry's file is not rewritten.
    pub fn fill_license(&self, entries: &mut [Value]) {
        for e in entries.iter_mut().filter(|e| e.get("license").is_none()) {
            let Some(card) = self.model(&s(e, "catalog")) else { continue };
            for k in LICENSE_KEYS {
                if let Some(v) = card.get(k) {
                    e[k] = v.clone();
                }
            }
        }
    }

    /// Every entry's inline annotations from its card (the card is their one source: the server keeps their spans
    /// through its speech text pass, the guide lists them, the platform shows them where the text is written)
    pub fn fill_annotations(&self, entries: &mut [Value]) {
        for e in entries.iter_mut() {
            let Some(card) = self.model(&s(e, "catalog")) else { continue };
            if let Some(a) = card.get("annotations") {
                e["annotations"] = a.clone();
            }
            if let Some(n) = card.get("annotations_note") {
                e["annotations_note"] = n.clone();
            }
            // an image model's request rules (schema 1, docs/models.md "Image controls"): the card's, also for an
            // entry registered before cards carried them
            if let Some(c) = card.get("controls") {
                e["controls"] = c.clone();
            }
        }
    }

    /// A card's annotations as Markdown (the guide's last section): each syntax, what it does, how it was checked
    pub fn annotations_md(card: &Value) -> Option<String> {
        let list = card.get("annotations")?.as_array()?;
        let mut md = String::from("\n\n## Inline annotations (what the text may carry)\n\n| write | what it does | checked |\n|---|---|---|\n");
        for a in list {
            let cell = |k: &str| a.get(k).and_then(Value::as_str).unwrap_or("").replace('|', "\\|").replace('\n', " ");
            md.push_str(&format!("| `{}` | {} | {} |\n", cell("syntax"), cell("does"), cell("tested")));
        }
        if let Some(n) = card.get("annotations_note").and_then(Value::as_str) {
            md.push_str(&format!("\n{n}\n"));
        }
        Some(md)
    }

    /// A model's files: (role, key, the file's entry)
    pub(crate) fn files_of<'a>(&'a self, m: &'a Value) -> Vec<(&'a str, &'a str, &'a Value)> {
        m["files"].as_object().map_or_else(Vec::new, |o| {
            o.iter().filter_map(|(role, key)| {
                let k = key.as_str()?;
                Some((role.as_str(), k, self.files.get(k)?))
            }).collect()
        })
    }

    /// A model's optional files (its `optional_files`: pulled with `--optional`, else registered only when already
    /// there): (role, key, the file's entry)
    pub(crate) fn optional_of<'a>(&'a self, m: &'a Value) -> Vec<(&'a str, &'a str, &'a Value)> {
        m["optional_files"].as_object().map_or_else(Vec::new, |o| {
            o.iter().filter_map(|(role, key)| {
                let k = key.as_str()?;
                Some((role.as_str(), k, self.files.get(k)?))
            }).collect()
        })
    }

    /// Bytes to download for a model (each distinct file once; its optional files not counted)
    pub fn bytes(&self, m: &Value) -> u64 {
        let keys: BTreeSet<&str> = self.files_of(m).iter().map(|f| f.1).collect();
        keys.iter().filter_map(|k| self.files.get(*k)?["size"].as_u64()).sum()
    }

    /// A model's files as `pull` lays them out: (path under the models folder, bytes), each distinct file once - what
    /// the front door watches to show a download's progress
    pub fn file_list(&self, m: &Value) -> Vec<(String, u64)> {
        let mut seen = BTreeSet::new();
        self.files_of(m).into_iter().filter(|(_, k, _)| seen.insert(*k)).map(|(_, _, f)| (s(f, "path"), f["size"].as_u64().unwrap_or(0))).collect()
    }
}

fn s(v: &Value, k: &str) -> String {
    v.get(k).and_then(Value::as_str).unwrap_or("").to_string()
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// A card's licence as `search` shows it: its name, then "[non-commercial]" when it forbids commercial use, or
/// "[conditional]" when it allows it only on the conditions its note gives
fn licence_of(m: &Value) -> String {
    let name = s(m, "license");
    if m["commercial"] == false {
        format!("{name} [non-commercial]")
    } else if m["commercial"] == true && !s(m, "license_note").is_empty() {
        format!("{name} [conditional]")
    } else {
        name
    }
}

/// `nextcuda models search [TEXT] [--kind K]`
pub fn search(cfg: &Config, installed: &[Value], text: Option<&str>, kind: Option<&str>) -> Result<(), String> {
    let cat = Catalog::load(cfg)?;
    // the models whose files went to another machine's disk (archive.rs): "archived", not "-"
    let records = crate::archive::load(&crate::archive::file(cfg))?;
    let want = text.map(str::to_lowercase);
    println!("{:<44} {:<6} {:>8}  {:<6} {:<10} {:<18} {:<60} TITLE", "ID", "KIND", "SIZE", "GPUS", "INSTALLED", "SILO", "LICENSE");
    for m in &cat.models {
        let id = s(m, "id");
        if kind.is_some_and(|k| s(m, "kind") != k) {
            continue;
        }
        if let Some(w) = &want {
            let hay = format!("{id} {} {} {}", s(m, "title"), s(m, "summary"), s(m, "about")).to_lowercase();
            if !hay.contains(w.as_str()) {
                continue;
            }
        }
        let have = if installed.iter().any(|x| x["id"] == id.as_str()) {
            "yes"
        } else if crate::archive::card_state(&cat, installed, &records, &id).is_some() {
            "archived"
        } else {
            "-"
        };
        println!("{:<44} {:<6} {:>7.1}G  {:<6} {:<10} {:<18} {:<60} {}", id, s(m, "kind"), gib(cat.bytes(m)), s(m, "gpus"), have, silo_of(cfg, m), licence_of(m), s(m, "title"));
    }
    Ok(())
}

/// The file a path names, through a symbolic link (one to another filesystem, from `pull`): a container sees the
/// directories it is given, not where a link inside them points
pub(crate) fn real(p: &Path) -> PathBuf {
    if std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink()) {
        return p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    }
    p.to_path_buf()
}

/// The silo a card's model runs on (its tuned kernels: dist/silo/libnextcuda-<name>.so): its card's `silo`, else its
/// architecture's when one is built; `-` the shared kernels; "(not built)" a silo the card names that is not there
pub fn silo_of(cfg: &Config, m: &Value) -> String {
    if m["silo"] == "none" {
        return "-".into();
    }
    let named = m["silo"].as_str().or_else(|| m["silo"]["name"].as_str()).map(str::to_string);
    let name = named.clone().unwrap_or_else(|| s(m, "arch"));
    let built = cfg.dist.join("silo").join(format!("libnextcuda-{name}.so")).exists();
    match (built, named.is_some(), m["silo"]["required"] == true) {
        (true, _, true) => format!("{name} (required)"),
        (true, _, false) => name,
        (false, true, _) => format!("{name} (not built)"),
        (false, false, _) => "-".into(),
    }
}

/// A file's SHA-256, hex, reading it once
fn sha256_of(p: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("{}: {e}", p.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// `name` of `size` bytes somewhere under `dir` (a copy the machine already has)
fn find_copy(dir: &Path, name: &str, size: u64, depth: usize) -> Option<PathBuf> {
    let rd = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        let Ok(md) = std::fs::metadata(&p) else { continue };
        if md.is_dir() {
            subdirs.push(p);
        } else if p.file_name().is_some_and(|n| n == name) && md.len() == size {
            return Some(p);
        }
    }
    if depth == 0 {
        return None;
    }
    subdirs.iter().find_map(|d| find_copy(d, name, size, depth - 1))
}

/// One file in place at `target`: there already (the right size; `verify` hashes it too), linked from a file with the
/// same content (another catalog path under `root`, or a copy found under `from`), or downloaded and checked
fn fetch(cat: &Catalog, root: &Path, key: &str, f: &Value, from: &[PathBuf], verify: bool) -> Result<PathBuf, String> {
    let target = root.join(s(f, "path"));
    let size = f["size"].as_u64().unwrap_or(0);
    let sha = s(f, "sha256");
    let name = target.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if std::fs::metadata(&target).is_ok_and(|m| m.len() == size) {
        if verify && sha256_of(&target)? != sha {
            return Err(format!("{}: not the file the catalog names (SHA-256 differs)", target.display()));
        }
        println!("  {key}: have it ({})", target.display());
        return Ok(real(&target));
    }
    if let Some(d) = target.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    // the same content under another catalog path, or a copy elsewhere on the machine (by name and size)
    let same = cat.files.iter().filter(|(k, o)| *k != key && s(o, "sha256") == sha).map(|(_, o)| root.join(s(o, "path")))
        .find(|p| std::fs::metadata(p).is_ok_and(|m| m.len() == size));
    let copy = same.or_else(|| from.iter().find_map(|d| find_copy(d, &name, size, 4)));
    // a small copy found by its name and size is hashed whatever --verify says, and passed over when it differs:
    // waifu2x's three scale2.0x_model.param files share a name and a size, and the wrong one linked runs the wrong model
    let copy = match copy {
        Some(src) if !verify && size < (256 << 20) && sha256_of(&src)? != sha => {
            println!("  {key}: {} has the name and size but not the content: not used", src.display());
            None
        }
        c => c,
    };
    if let Some(src) = copy {
        if verify && sha256_of(&src)? != sha {
            return Err(format!("{}: not the file the catalog names (SHA-256 differs)", src.display()));
        }
        let _ = std::fs::remove_file(&target);
        if std::fs::hard_link(&src, &target).is_err() {
            // another filesystem: a symbolic link, and the registry names the file itself
            std::os::unix::fs::symlink(&src, &target).map_err(|e| format!("{}: {e}", target.display()))?;
        }
        println!("  {key}: linked from {}", src.display());
        return Ok(real(&target));
    }
    // a file made on the box from a release (`made`: the command; Nemotron-Labs-Image's language model, converted from
    // 130 GB of float32 safetensors): not downloadable, so pull says how to make it; once made it is used as any other
    if let Some(m) = f["made"].as_str() {
        return Err(format!("{key}: made on this box, not downloaded - run: {m} (then pull again: it is checked by its size and SHA-256 and used)"));
    }
    let part = target.with_file_name(format!("{name}.part"));
    let url = s(f, "url");
    println!("  {key}: downloading {:.2} GiB\n    {url}", gib(size));
    if let Some(prefix) = f["tensors"].as_str() {
        // a part of a larger safetensors file: its header, then only the tensors under `prefix`, by byte range
        fetch_tensors(&url, prefix, &part)?;
    } else if let Some(member) = f["member"].as_str() {
        // one file of a zip archive (a release's bundle: realesrgan-ncnn-vulkan's models/): the archive downloaded once
        // under <root>/.archives (resumed like any file), the member taken out of it
        fetch_member(&url, member, root, &part)?;
    } else {
        let st = Command::new("curl").args(["-fL", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o"]).arg(&part).arg(&url).status()
            .map_err(|e| format!("curl: {e}"))?;
        if !st.success() {
            return Err(format!("{url}: the download failed (run pull again: it resumes)"));
        }
    }
    let got = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if got != size {
        return Err(format!("{}: {got} bytes, the catalog says {size}", part.display()));
    }
    print!("    checking its SHA-256 ... ");
    let h = sha256_of(&part)?;
    if h != sha {
        let _ = std::fs::remove_file(&part);
        return Err(format!("{url}: SHA-256 {h}, the catalog says {sha} (the partial file is removed: pull again)"));
    }
    println!("ok");
    std::fs::rename(&part, &target).map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(target)
}

/// `member` of the zip archive at `url` into `out` (`unzip -p`), the archive kept under `<root>/.archives` for the
/// archive's other members
fn fetch_member(url: &str, member: &str, root: &Path, out: &Path) -> Result<(), String> {
    let dir = root.join(".archives");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let name = url.rsplit('/').next().filter(|n| !n.is_empty()).unwrap_or("archive.zip");
    let zip = dir.join(name);
    if !zip.is_file() {
        let part = dir.join(format!("{name}.part"));
        let st = Command::new("curl").args(["-fL", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o"]).arg(&part).arg(url).status()
            .map_err(|e| format!("curl: {e}"))?;
        if !st.success() {
            return Err(format!("{url}: the download failed (run pull again: it resumes)"));
        }
        std::fs::rename(&part, &zip).map_err(|e| format!("{}: {e}", zip.display()))?;
    }
    let o = Command::new("unzip").arg("-p").arg(&zip).arg(member).output().map_err(|e| format!("unzip: {e} (the archive's files need unzip)"))?;
    if !o.status.success() || o.stdout.is_empty() {
        return Err(format!("{}: no {member} in it", zip.display()));
    }
    std::fs::write(out, &o.stdout).map_err(|e| format!("{}: {e}", out.display()))
}

/// Bytes [a, b) of a URL
fn range(url: &str, a: u64, b: u64) -> Result<Vec<u8>, String> {
    let o = Command::new("curl").args(["-fsL", "--retry", "5", "--retry-delay", "5", "-r", &format!("{a}-{}", b - 1)]).arg(url).output()
        .map_err(|e| format!("curl: {e}"))?;
    if !o.status.success() || o.stdout.len() as u64 != b - a {
        return Err(format!("{url}: bytes {a}-{b}: the download failed ({} bytes)", o.stdout.len()));
    }
    Ok(o.stdout)
}

/// The tensors of a remote safetensors file whose names start with `prefix`, as a safetensors file of their own (the
/// header rewritten - compact, keys sorted - the data in the source's order, read in 64 MiB ranges); the same bytes
/// every time, so its SHA-256 can be in the catalog
fn fetch_tensors(url: &str, prefix: &str, out: &Path) -> Result<(), String> {
    use std::io::Write;
    let n = u64::from_le_bytes(range(url, 0, 8)?.try_into().map_err(|_| "a short header")?);
    let head: Value = serde_json::from_slice(&range(url, 8, 8 + n)?).map_err(|e| format!("{url}: its header: {e}"))?;
    let mut keep: Vec<(String, Value)> = head.as_object().into_iter().flatten()
        .filter(|(k, _)| k.as_str() != "__metadata__" && k.starts_with(prefix)).map(|(k, v)| (k.clone(), v.clone())).collect();
    if keep.is_empty() {
        return Err(format!("{url}: no tensor starts with {prefix}"));
    }
    let off = |v: &Value, i: usize| v["data_offsets"][i].as_u64().unwrap_or(0);
    keep.sort_by_key(|(_, v)| off(v, 0));
    let mut new = Map::new();
    let mut at = 0u64;
    for (k, v) in &keep {
        let len = off(v, 1) - off(v, 0);
        new.insert(k.clone(), serde_json::json!({"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [at, at + len]}));
        at += len;
    }
    if let Some(m) = head.get("__metadata__") {
        new.insert("__metadata__".into(), m.clone());
    }
    // the header compact with its keys sorted at every level, padded to 8 bytes. Sorted here: the workspace's
    // serde_json keeps insertion order (preserve_order), so its Map does not sort them itself
    fn sorted(v: Value) -> Value {
        match v {
            Value::Object(m) => Value::Object(m.into_iter().collect::<BTreeMap<_, _>>().into_iter().map(|(k, v)| (k, sorted(v))).collect()),
            Value::Array(a) => Value::Array(a.into_iter().map(sorted).collect()),
            v => v,
        }
    }
    let mut h = serde_json::to_string(&sorted(Value::Object(new))).map_err(|e| e.to_string())?;
    while h.len() % 8 != 0 {
        h.push(' ');
    }
    let mut f = std::fs::File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
    f.write_all(&(h.len() as u64).to_le_bytes()).and_then(|_| f.write_all(h.as_bytes())).map_err(|e| e.to_string())?;
    let base = 8 + n;
    for (_, v) in &keep {
        let (mut a, b) = (off(v, 0), off(v, 1));
        while a < b {
            let e = b.min(a + (64 << 20));
            f.write_all(&range(url, base + a, base + e)?).map_err(|e| e.to_string())?;
            a = e;
        }
    }
    Ok(())
}

/// The registry entry a pulled model gets. `local`: the made-locally parts found (role -> path)
/// The keys a registry entry copies from its card as they are (beside kind, arch, title, gpus and env, which `entry`
/// derives, and the licence, controls and annotations, which the front door reads from the card when an entry lacks
/// them): what `models refresh` brings up to the card
pub const CARD_KEYS: &[&str] = &["ctx", "tools", "tasks", "base", "presets", "recommended", "defaults", "speech", "does", "silo", "vram_gib", "headroom_gib",
                                 "streams", "split", "split_vram_gib", "concurrency", "coexistence", "resident"];

pub(crate) fn entry(m: &Value, paths: &BTreeMap<String, PathBuf>, local: &BTreeMap<String, String>) -> Value {
    let sub = |v: &str| -> Option<String> {
        let mut out = v.to_string();
        while let Some(a) = out.find('{') {
            let b = out[a..].find('}')? + a;
            let role = &out[a + 1..b];
            let p = paths.get(role).map(|p| p.to_string_lossy().into_owned()).or_else(|| local.get(role).cloned())?;
            out.replace_range(a..=b, &p);
        }
        Some(out)
    };
    let mut env = Map::new();
    for (k, v) in m["env"].as_object().into_iter().flatten() {
        // a setting naming a part that is not here (a local one not found) is left out
        if let Some(x) = v.as_str().and_then(sub) {
            env.insert(k.clone(), Value::String(x));
        }
    }
    // the card's presets (each a set of settings, perhaps recommended for some GPUs; the loader picks one: NS_PRESET, else
    // the one recommended for its GPUs, else `recommended`), their values' parts resolved as the card's own settings
    if let Some(ps) = m["presets"].as_object() {
        let mut out = Map::new();
        for (name, p) in ps {
            let mut pe = Map::new();
            for (k, v) in p["env"].as_object().into_iter().flatten() {
                if let Some(x) = v.as_str().and_then(sub) {
                    pe.insert(k.clone(), Value::String(x));
                }
            }
            let mut q = json!({"env": pe});
            if p.get("recommended_for").is_some() {
                q["recommended_for"] = p["recommended_for"].clone();
            }
            out.insert(name.clone(), q);
        }
        let all = json!({"presets": out, "recommended": m.get("recommended").cloned().unwrap_or(Value::Null)});
        env.insert("NS_PRESETS".into(), Value::String(all.to_string()));
    }
    // the card's silo as the settings the kernel loader reads: `none` the shared kernels only, another name that silo,
    // `required` no load without it, `variant` one of its variants on every GPU (or `none`)
    if m["silo"] == "none" {
        env.insert("NS_SILO".into(), json!("0"));
    } else {
        if let Some(n) = m["silo"].as_str().or_else(|| m["silo"]["name"].as_str()).filter(|n| *n != s(m, "arch")) {
            env.insert("NS_SILO_NAME".into(), json!(n));
        }
        if m["silo"]["required"] == true {
            env.insert("NS_SILO_REQUIRED".into(), json!("1"));
        }
        // a variant pinned (to measure it; `none`: the default silo's ops alone) - left alone, each GPU takes its own
        if let Some(v) = m["silo"]["variant"].as_str().filter(|v| !v.is_empty()) {
            env.insert("NS_SILO_VARIANT".into(), json!(v));
        }
    }
    let main = ["model", "transformer", "denoiser", "lora"].iter().find_map(|r| paths.get(*r)).or_else(|| paths.values().next());
    let files: Map<String, Value> = paths.iter().map(|(r, p)| (r.clone(), Value::String(p.to_string_lossy().into_owned()))).collect();
    let mut e = json!({
        "id": m["id"], "kind": m["kind"], "arch": m["arch"], "title": m["title"],
        "file": main.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
        "files": files, "gpus": m.get("gpus").cloned().unwrap_or(json!("0")), "env": env, "enabled": true,
        "catalog": m["id"],
    });
    for k in CARD_KEYS.iter().chain(&["annotations", "annotations_note", "controls"]).chain(LICENSE_KEYS) {
        if let Some(v) = m.get(k) {
            e[k] = v.clone();
        }
    }
    e
}

/// A made-locally part's path: `NS_<ROLE>` style settings in nextcuda.conf are the engine's own (the MTP layer:
/// NS_QW_MTP), else what another registry entry uses for the same setting
fn find_local(cfg: &Config, installed: &[Value], m: &Value, role: &str) -> Option<String> {
    let setting = m["env"].as_object()?.iter().find(|(_, v)| v.as_str() == Some(&format!("{{{role}}}")))?.0.clone();
    if let Some(v) = cfg.get(&setting).filter(|v| Path::new(v).exists()) {
        return Some(v);
    }
    installed.iter().filter_map(|x| x["env"][&setting].as_str()).find(|p| Path::new(p).exists()).map(str::to_string)
}

/// `nextcuda models pull <id>... [--dir DIR] [--from DIR]... [--verify]`: each model's missing files downloaded (or
/// linked), checked, and the model registered. Returns the entries to add.
pub fn pull(cfg: &Config, installed: &[Value], ids: &[String], raw: &[String]) -> Result<Vec<Value>, String> {
    let cat = Catalog::load(cfg)?;
    let opt = |k: &str| raw.iter().position(|a| a == k).and_then(|i| raw.get(i + 1)).cloned();
    let root = PathBuf::from(opt("--dir").or_else(|| cfg.get("NS_MODELS")).ok_or("set NS_MODELS (where models go) or pass --dir DIR")?);
    let mut from: Vec<PathBuf> = raw.iter().enumerate().filter(|(_, a)| *a == "--from").filter_map(|(i, _)| raw.get(i + 1)).map(PathBuf::from).collect();
    // and where the registered models' files already are (a model pulled again in another form - its files are
    // linked from there, not downloaded or copied again)
    for e in installed {
        for p in e["files"].as_object().into_iter().flatten().filter_map(|(_, p)| p.as_str()).chain(e["file"].as_str()) {
            if let Some(d) = Path::new(p).parent().filter(|d| d.is_dir() && !from.iter().any(|f| f == d)) {
                from.push(d.to_path_buf());
            }
        }
    }
    let verify = raw.iter().any(|a| a == "--verify");
    let mut out = Vec::new();
    for id in ids {
        let m = cat.model(id).ok_or_else(|| format!("{id}: not in the catalog (nextcuda models search)"))?;
        if installed.iter().any(|x| x["id"] == id.as_str()) && !raw.iter().any(|a| a == "--again") {
            println!("{id}: installed already (nextcuda models refresh {id} brings its entry up to its card; --again pulls it anew)");
            continue;
        }
        println!("{id}: {} ({:.1} GiB) into {}", s(m, "title"), gib(cat.bytes(m)), root.display());
        // archived (archive.rs): its files are on another machine's disk - copied back, --from DIR links them instead
        if let Some(a) = crate::archive::load(&crate::archive::file(cfg)).ok().and_then(|r| crate::archive::card_state(&cat, installed, &r, id)) {
            println!("  note: archived {} on {} - copied back, `--from DIR` uses those files (nextcuda models unarchive {id} clears the record)",
                     a["date"].as_str().unwrap_or(""), a["where"].as_str().unwrap_or("another machine"));
        }
        let mut paths = BTreeMap::new();
        for (role, key, f) in cat.files_of(m) {
            paths.insert(role.to_string(), fetch(&cat, &root, key, f, &from, verify)?);
        }
        // its optional files: all of them with --optional, else the ones already in place
        let all_optional = raw.iter().any(|a| a == "--optional");
        let mut skipped = 0u64;
        for (role, key, f) in cat.optional_of(m) {
            let there = std::fs::metadata(root.join(s(f, "path"))).is_ok_and(|md| Some(md.len()) == f["size"].as_u64());
            if all_optional && !there && f["made"].is_string() {
                // made on the box: the rest is pulled, and a pull (or a refresh) after it is made registers it
                println!("  {role}: made on this box, not downloaded - run: {}", s(f, "made"));
            } else if all_optional || there {
                paths.insert(role.to_string(), fetch(&cat, &root, key, f, &from, verify)?);
            } else {
                skipped += f["size"].as_u64().unwrap_or(0);
            }
        }
        if skipped > 0 {
            println!("  optional files not pulled: {:.1} GiB (--optional pulls them)", gib(skipped));
        }
        let mut local = BTreeMap::new();
        for (role, about) in m["local"].as_object().into_iter().flatten() {
            match find_local(cfg, installed, m, role) {
                Some(p) => {
                    println!("  {role}: {p}");
                    local.insert(role.clone(), p);
                }
                None => println!("  {role}: not found - {}", about.as_str().unwrap_or("")),
            }
        }
        out.push(crate::refresh::stamped(entry(m, &paths, &local), &crate::refresh::cards_tag(cfg)));
    }
    Ok(out)
}


/// A card's `trained_resolution` (what an image, video or 3D model was trained at or is best at: system.models rows
/// carry it, and the pages that pick a size show it and warn below it): `sizes` (WxH) and / or `pixels` (areas), an
/// optional `min_pixels` (below it the model is worse: the page warns, nothing is refused) and a `note`
pub fn trained_check(v: &Value) -> Result<(), String> {
    let Some(t) = v.get("trained_resolution") else { return Ok(()) };
    let bad = |m: &str| Err(format!("trained_resolution: {m}"));
    if !matches!(s(v, "kind").as_str(), "image" | "video" | "model3d") {
        return bad(&format!("an image, video or 3D model's (this one: kind {})", s(v, "kind")));
    }
    let Some(o) = t.as_object() else { return bad("a block: sizes, pixels, min_pixels, note") };
    if let Some(k) = o.keys().find(|k| !["sizes", "pixels", "min_pixels", "note"].contains(&k.as_str())) {
        return bad(&format!("unknown key {k} (sizes, pixels, min_pixels, note)"));
    }
    let size_ok = |x: &Value| x.as_str().and_then(|s| s.split_once('x')).is_some_and(|(a, b)| a.parse::<u32>().is_ok_and(|n| n > 0) && b.parse::<u32>().is_ok_and(|n| n > 0));
    let sizes = match o.get("sizes") {
        None => 0,
        Some(Value::Array(a)) if a.iter().all(size_ok) => a.len(),
        Some(_) => return bad("sizes: a list of WxH (\"2048x2048\")"),
    };
    let pixels = match o.get("pixels") {
        None => 0,
        Some(Value::Array(a)) if a.iter().all(|x| x.as_u64().is_some_and(|n| n > 0)) => a.len(),
        Some(_) => return bad("pixels: a list of areas (width x height, above 0)"),
    };
    if sizes + pixels == 0 {
        return bad("sizes or pixels: what it was trained at");
    }
    if o.get("min_pixels").is_some_and(|x| !x.as_u64().is_some_and(|n| n > 0)) {
        return bad("min_pixels: an area (width x height) above 0");
    }
    if !o.get("note").and_then(Value::as_str).is_some_and(|n| !n.trim().is_empty()) {
        return bad("note: a sentence saying where it comes from and what is worse below it");
    }
    Ok(())
}

/// A card's `family` (the model's family - DeepSeek, Qwen, H3 ...: the front door's page sorts by it), `released` (the
/// day the original model was published, YYYY-MM-DD: its Hugging Face repository's createdAt - absent when none is
/// known, never guessed) and `tags` (functionality the page filters by, beyond what it derives from the card's other
/// fields: short lowercase words - `code`, `uncensored`)
pub fn meta_check(v: &Value) -> Result<(), String> {
    match v.get("family") {
        None => {}
        Some(Value::String(f)) if !f.trim().is_empty() && f.len() <= 40 => {}
        Some(_) => return Err("family: the model's family, a short name (DeepSeek, Qwen, H3)".into()),
    }
    if let Some(r) = v.get("released") {
        if !r.as_str().is_some_and(is_date) {
            return Err(format!("released: the day the original model was published, YYYY-MM-DD (this one: {r})"));
        }
    }
    if let Some(t) = v.get("tags") {
        let word = |x: &Value| x.as_str().is_some_and(|w| !w.is_empty() && w.len() <= 24
            && w.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'));
        if !t.as_array().is_some_and(|a| a.iter().all(word)) {
            return Err("tags: a list of short lowercase words (code, uncensored)".into());
        }
    }
    Ok(())
}

/// A calendar day as YYYY-MM-DD (a real one: month 1-12, its day within the month, leap years counted)
pub fn is_date(d: &str) -> bool {
    let b = d.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' || !d.chars().enumerate().all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit()) {
        return false;
    }
    let (y, m, day): (u32, u32, u32) = (d[..4].parse().unwrap_or(0), d[5..7].parse().unwrap_or(0), d[8..].parse().unwrap_or(0));
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let days = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    y >= 1900 && (1..=days).contains(&day)
}

/// A card's `summary` (the two sentences people choosing a model read: the front door's model rows carry it): text when
/// given (cli/nextcuda/tests/architecture.rs holds every card of the repository to two sentences)
fn summary_check(v: &Value) -> Result<(), String> {
    match v.get("summary") {
        None => Ok(()),
        Some(Value::String(t)) if !t.trim().is_empty() => Ok(()),
        Some(_) => Err("summary: two sentences of text".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_cards() -> Catalog {
        Catalog::from_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../model-cards")).unwrap()
    }

    /// family, released (a real day, YYYY-MM-DD) and tags (short lowercase words): optional, bad ones refused
    /// trained_resolution: sizes or pixels, an optional min_pixels, a note; image, video and 3D cards only
    #[test]
    fn a_trained_resolution_reads_and_bad_ones_are_refused() {
        let ok = json!({"kind": "image", "trained_resolution": {"sizes": ["2048x2048"], "min_pixels": 4194304, "note": "tuned for 2048 x 2048"}});
        assert!(trained_check(&ok).is_ok());
        assert!(trained_check(&json!({"kind": "video", "trained_resolution": {"pixels": [407040], "note": "480p"}})).is_ok());
        assert!(trained_check(&json!({"kind": "image"})).is_ok(), "optional");
        for bad in [json!({"kind": "llm", "trained_resolution": {"sizes": ["1x1"], "note": "n"}}),
                    json!({"kind": "image", "trained_resolution": {"note": "n"}}),
                    json!({"kind": "image", "trained_resolution": {"sizes": ["big"], "note": "n"}}),
                    json!({"kind": "image", "trained_resolution": {"sizes": ["8x8"], "min_pixels": 0, "note": "n"}}),
                    json!({"kind": "image", "trained_resolution": {"sizes": ["8x8"]}}),
                    json!({"kind": "image", "trained_resolution": {"sizes": ["8x8"], "note": "n", "fps": 3}})] {
            assert!(trained_check(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_cards_family_release_day_and_tags_are_checked() {
        assert!(meta_check(&json!({"family": "DeepSeek", "released": "2026-07-31", "tags": ["code", "uncensored"]})).is_ok());
        assert!(meta_check(&json!({"kind": "llm"})).is_ok(), "optional");
        assert!(meta_check(&json!({"released": "2024-02-29"})).is_ok(), "a leap day");
        for bad in [json!({"released": "2025-02-29"}), json!({"released": "2026-13-01"}), json!({"released": "2026-7-31"}),
                    json!({"released": "2026-07-31T12:00:00Z"}), json!({"released": 20260731}), json!({"released": "2026-04-31"}),
                    json!({"family": ""}), json!({"family": 3}), json!({"tags": "code"}), json!({"tags": ["Code"]}), json!({"tags": ["two words"]})] {
            assert!(meta_check(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_card_with_bad_concurrency_values_is_refused_at_load() {
        let d = std::env::temp_dir().join(format!("nextcuda-cards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("image")).unwrap();
        std::fs::write(d.join("image/bad.yml"), "id: bad\nkind: image\narch: a\ntitle: t\nconcurrency:\n  max_copies_per_card: 2\n  recommended_copies: 3\n").unwrap();
        let e = Catalog::from_dir(&d).err().expect("refused");
        assert!(e.contains("bad.yml") && e.contains("recommended_copies 3"), "{e}");
        std::fs::write(d.join("image/bad.yml"), "id: bad\nkind: image\narch: a\ntitle: t\ncoexistence:\n  mode: exclusive\n").unwrap();
        let e = Catalog::from_dir(&d).err().expect("refused");
        assert!(e.contains("exclusive_reason"), "{e}");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn the_model_cards_are_whole() {
        let cat = repo_cards();
        for (k, f) in &cat.files {
            assert!(s(f, "url").starts_with("https://") || !s(f, "made").is_empty(), "{k}: a direct link, or the command that makes it (made)");
            assert_eq!(s(f, "sha256").len(), 64, "{k}: a SHA-256");
            assert!(f["size"].as_u64().unwrap_or(0) > 0, "{k}: a size");
            assert!(!s(f, "path").is_empty() && !s(f, "path").starts_with('/'), "{k}: a relative path");
        }
        for m in &cat.models {
            let id = s(m, "id");
            assert!(!s(m, "title").is_empty() && !s(m, "arch").is_empty(), "{id}: a title and an architecture");
            // its weights' licence, and whether it allows commercial use (a note says the conditions it puts on it)
            assert!(!s(m, "license").is_empty(), "{id}: a license");
            assert!(m["commercial"].is_boolean(), "{id}: commercial: true or false");
            assert!(m.get("license_note").is_none_or(|n| n.as_str().is_some_and(|n| !n.is_empty())), "{id}: license_note is a sentence");
            // a model's guide is a file beside the cards (loras have none: they ride on a model)
            if s(m, "kind") != "lora" {
                assert!(cat.dir.join(s(m, "guide")).is_file(), "{id}: its guide {}", s(m, "guide"));
            }
            // a silo the card names is a kernels/<kind>/<name>/silo of the repository
            if let Some(n) = m["silo"].as_str().or_else(|| m["silo"]["name"].as_str()).filter(|n| *n != "none") {
                let kind = if s(m, "kind") == "lora" { "image".to_string() } else { s(m, "kind") };
                assert!(cat.dir.join(format!("../kernels/{kind}/{n}/silo")).is_dir(), "{id}: no silo kernels/{kind}/{n}/silo");
            }
            // every {role} in a setting is a file or a local part of the model
            for v in m["env"].as_object().into_iter().flatten().filter_map(|(_, v)| v.as_str()) {
                if let (Some(a), Some(b)) = (v.find('{'), v.find('}')) {
                    let role = &v[a + 1..b];
                    assert!(m["files"].get(role).is_some() || m["local"].get(role).is_some(), "{id}: {{{role}}}");
                }
            }
        }
    }

    #[test]
    fn a_models_file_list_is_what_pull_lays_out() {
        let cat = repo_cards();
        for m in &cat.models {
            let list = cat.file_list(m);
            // each distinct file once, its bytes the model's download, its path the one fetch writes under the folder
            assert_eq!(list.iter().map(|f| f.1).sum::<u64>(), cat.bytes(m), "{}", s(m, "id"));
            for (_, key, f) in cat.files_of(m) {
                assert!(list.iter().any(|(p, n)| *p == s(f, "path") && Some(*n) == f["size"].as_u64()), "{}: {key}", s(m, "id"));
            }
        }
    }

    #[test]
    fn every_speech_and_song_card_says_what_its_text_may_carry() {
        let cat = repo_cards();
        // (a recogniser reads none, nor a voice isolator; nor does a live-conversation model - its speech list only realtime /
        // lockstep: Haru)
        let talk_only = |m: &Value| m["speech"].as_array().is_some_and(|a| !a.is_empty() && a.iter().all(|x| x == "realtime" || x == "lockstep"));
        for m in cat.models.iter().filter(|m| s(m, "kind") == "audio" && !["whisper", "voiceisolator"].contains(&s(m, "arch").as_str()) && !talk_only(m)) {
            let a = m["annotations"].as_array().unwrap_or_else(|| panic!("{}: no annotations", s(m, "id")));
            assert!(!a.is_empty());
            for x in a {
                if let Some(k) = x["keep"].as_str() {
                    assert!(fancy_regex::Regex::new(k).is_ok(), "{}: keep {k}", s(m, "id"));
                }
            }
        }
        let g = cat.guide(&json!({"id": "zonos3-mini", "catalog": "zonos3-mini", "kind": "audio", "arch": "zonos3"})).unwrap();
        assert!(g.contains("## Inline annotations") && g.contains("`[pause] [pause 0.25\\|0.5\\|1\\|2]`"), "{g}");
        let card = cat.model("zonos3-mini").unwrap();
        let e = entry(card, &BTreeMap::new(), &BTreeMap::new());
        assert!(e["annotations"].is_array() && e["annotations_note"].is_string());
    }

    #[test]
    fn a_guide_falls_back_to_its_architecture_then_its_kind() {
        let cat = repo_cards();
        let tts = cat.guide(&json!({"id": "mine", "kind": "audio", "arch": "qwen3-tts"})).unwrap();
        // the guide's file, then its architecture's inline annotations
        assert!(tts.starts_with(std::fs::read_to_string(cat.dir.join("guides/qwen3-tts.md")).unwrap().trim_end()));
        assert!(tts.contains("## Inline annotations"));
        let chat = cat.guide(&json!({"id": "mine", "kind": "llm", "arch": "new"})).unwrap();
        assert_eq!(chat, std::fs::read_to_string(cat.dir.join("guides/chat.md")).unwrap());
    }

    #[test]
    fn an_entry_carries_its_cards_licence_and_an_old_one_is_filled_in() {
        let cat = repo_cards();
        let card = cat.model("breeze-tts-2").unwrap();
        let e = entry(card, &BTreeMap::new(), &BTreeMap::new());
        assert_eq!((e["license"].as_str(), e["commercial"].as_bool()), (card["license"].as_str(), Some(false)));
        assert_eq!(e["license_note"], card["license_note"]);
        // an entry registered before: filled from the card its catalog names, its own licence kept, a card-less one left
        let mut old = vec![json!({"id": "mine", "catalog": "whisper-large-v3-turbo"}), json!({"id": "x", "catalog": "breeze-tts-2", "license": "mine", "commercial": true}),
                           json!({"id": "y"}), json!({"id": "z", "catalog": "none-such"})];
        cat.fill_license(&mut old);
        assert_eq!((old[0]["license"].as_str(), old[0]["commercial"].as_bool()), (Some("mit"), Some(true)));
        assert_eq!((old[1]["license"].as_str(), old[1]["commercial"].as_bool()), (Some("mine"), Some(true)));
        assert!(old[2].get("license").is_none() && old[3].get("license").is_none());
        assert_eq!(licence_of(card), format!("{} [non-commercial]", s(card, "license")));
        assert_eq!(licence_of(cat.model("whisper-large-v3-turbo").unwrap()), "mit");
        let h3 = cat.model("minimax-h3").unwrap();
        assert_eq!(licence_of(h3), format!("{} [conditional]", s(h3, "license")));
    }

    #[test]
    fn a_cards_silo_becomes_the_loaders_settings() {
        let e = |silo: Value| entry(&json!({"id": "x", "kind": "llm", "arch": "a", "title": "X", "silo": silo}), &BTreeMap::new(), &BTreeMap::new());
        assert_eq!(e(json!({"name": "a", "required": true}))["env"], json!({"NS_SILO_REQUIRED": "1"}));
        assert_eq!(e(json!("b"))["env"], json!({"NS_SILO_NAME": "b"}));
        assert_eq!(e(json!("none"))["env"], json!({"NS_SILO": "0"}));
        assert_eq!(e(Value::Null)["env"], json!({}));
    }

    #[test]
    fn an_entry_takes_the_files_and_drops_missing_local_parts() {
        let m = json!({"id": "x", "kind": "llm", "arch": "a", "title": "X", "gpus": "0", "ctx": "4096",
                       "env": {"A": "{model}", "B": "{mtp}", "C": "plain"}});
        let paths = BTreeMap::from([("model".to_string(), PathBuf::from("/m/x.gguf"))]);
        let e = entry(&m, &paths, &BTreeMap::new());
        assert_eq!(e["file"], "/m/x.gguf");
        assert_eq!(e["env"], json!({"A": "/m/x.gguf", "C": "plain"}));
        let e = entry(&m, &paths, &BTreeMap::from([("mtp".to_string(), "/d/rt".to_string())]));
        assert_eq!(e["env"]["B"], "/d/rt");
    }

    #[test]
    fn every_picture_making_card_states_its_request_rules() {
        // docs/models.md "Image controls" (schema 1): the platform's image control offers these and its request
        // builder refuses beyond them, so they must be whole and agree with the card's own defaults. The values
        // themselves were read off each engine (the comment above each card's block says where).
        let cat = repo_cards();
        let draws = ["qwen-image-2.1", "qwen-image-2512", "z-image", "p-h3-image", "ming-image", "moss-image", "jeveration", "janus-pro", "nemotron-labs-image", "cosmos3-image"];
        let mut seen = 0;
        for m in cat.models.iter().filter(|m| s(m, "kind") == "image") {
            let id = s(m, "id");
            let c = &m["controls"];
            if !draws.contains(&s(m, "arch").as_str()) {
                assert!(c.is_null(), "{id}: only picture-making models carry controls");
                continue;
            }
            seen += 1;
            assert_eq!(c["version"], 1, "{id}: controls version 1");
            let range = |k: &str| {
                let r = &c[k];
                let (lo, hi, d) = (r["min"].as_f64().unwrap(), r["max"].as_f64().unwrap(), r["default"].as_f64().unwrap());
                assert!(lo <= d && d <= hi, "{id}: {k} default {d} outside {lo}..{hi}");
                (lo, hi, d)
            };
            let (_, _, steps) = range("steps");
            assert_eq!(m["defaults"]["steps"].as_f64(), Some(steps), "{id}: the card's default steps are the rules'");
            if !c["cfg"].is_null() {
                range("cfg");
            } else {
                assert!(!c["negative"].as_bool().unwrap(), "{id}: no guidance, no negative prompt");
            }
            let size = &c["size"];
            let (lo, hi, mult) = (size["min_side"].as_u64().unwrap(), size["max_side"].as_u64().unwrap(), size["multiple"].as_u64().unwrap());
            let d = s(size, "default");
            assert_eq!(m["defaults"]["size"].as_str(), Some(d.as_str()), "{id}: the card's default size is the rules'");
            let (w, h) = d.split_once('x').map(|(a, b)| (a.parse::<u64>().unwrap(), b.parse::<u64>().unwrap())).unwrap();
            for v in [w, h] {
                assert!(lo <= v && v <= hi && v % mult == 0, "{id}: default size {d} inside its own rules");
            }
            assert!(size["max_pixels"].as_u64().is_none_or(|p| w * h <= p), "{id}: default size within max_pixels");
            for k in ["negative", "seed", "loras", "transparent"] {
                assert!(c[k].is_boolean(), "{id}: {k} true or false");
            }
            assert!(c["n"].as_u64().is_some_and(|n| (1..=8).contains(&n)), "{id}: n 1..8 (the server's own limit)");
            assert!(c["edit"].is_null() || c["edit"]["images"].as_u64().is_some_and(|n| (1..=8).contains(&n)), "{id}: edit pictures 1..8");
            // the server never passes a mask to an engine (glue/serve/src/image.rs: Edit.mask is None)
            assert!(c["edit"].is_null() || c["edit"]["mask"] == false, "{id}: no mask reaches an engine");
            // a turbo Qwen-Image 2.1 runs the card's own sigmas: exactly that many steps (c989bf51's lesson)
            if let Some(sig) = m["env"]["NS_QI_SIGMAS"].as_str() {
                let n = sig.split(',').count() as f64;
                assert_eq!((c["steps"]["min"].as_f64(), c["steps"]["max"].as_f64()), (Some(n), Some(n)), "{id}: fixed at its sigmas");
            }
            // an entry carries them, and an entry registered before cards did gets them from its card
            let e = entry(m, &BTreeMap::new(), &BTreeMap::new());
            assert_eq!(&e["controls"], c, "{id}: the entry carries the card's controls");
            let mut old = vec![json!({"id": id, "catalog": id})];
            cat.fill_annotations(&mut old);
            assert_eq!(&old[0]["controls"], c, "{id}: filled in for an old entry");
        }
        assert!(seen >= 15, "{seen} picture-making cards");
    }

    #[test]
    fn a_fast_card_is_its_base_card_with_int8_on_and_nothing_else_changed() {
        // a Qwen-Image 2.1 "-fast" card (int8 ConvRot) promises the same files and settings as the card it is named
        // after, one setting more: a drift in either (a new file key, a changed default) would make the two pictures
        // differ for a reason other than int8, and the comparison the cards offer would mislead. (Other models'
        // "-fast" cards, like ltx-2.5-fast, are fast in their own ways.)
        let cat = repo_cards();
        let fast: Vec<&Value> = cat.models.iter().filter(|m| s(m, "arch") == "qwen-image-2.1" && s(m, "id").ends_with("-fast")).collect();
        assert_eq!(fast.len(), 2, "the turbo and the full model's fast cards");
        for f in fast {
            let id = s(f, "id");
            let base = cat.model(id.trim_end_matches("-fast")).unwrap_or_else(|| panic!("{id}: no base card"));
            assert_eq!(f["env"]["NS_QI_INT8"], "1", "{id}: int8 on");
            assert!(base["env"].get("NS_QI_INT8").is_none_or(|v| v != "1"), "{id}: the base card has int8 off");
            let mut env = f["env"].as_object().cloned().unwrap_or_default();
            env.remove("NS_QI_INT8");
            assert_eq!(Value::Object(env), base["env"].as_object().cloned().map_or(json!({}), Value::Object), "{id}: otherwise the same settings");
            assert_eq!(f["files"], base["files"], "{id}: the same file keys");
            for k in ["kind", "arch", "license", "commercial", "license_note", "gpus", "vram_gib", "defaults", "guide", "silo", "concurrency", "coexistence"] {
                assert_eq!(f.get(k), base.get(k), "{id}: {k} as the base card's");
            }
        }
    }

    #[test]
    fn no_card_asks_for_the_removed_stable_diffusion_cpp_engine() {
        // the Rust engines are Qwen-Image's only ones since 2026-11-13 (f9fb895, 700aefe): a card still setting the old
        // backend's switches would do nothing now, and would read as if that path still existed
        let gone = ["NC_IMAGE_BACKEND", "NC_IMAGE_WORKER", "NC_SDCPP_BIN", "NC_SDCPP_EXTRA_ARGS"];
        for m in &repo_cards().models {
            for k in gone {
                assert!(m["env"].get(k).is_none(), "{}: {k}", s(m, "id"));
            }
        }
    }
}
