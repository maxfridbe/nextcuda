//! Embeds the kernel libraries (libnextcuda-<kind>.so; nextcuda-<kind>.dll for Windows, from NS_LIB_DIST, else dist/)
//! into the binary: `LIBS`, each as (file name, bytes). nvcc is on the GPU host, not here: the libraries are there to
//! embed only when they were built first and brought back (tooling/deploy.sh with EMBED=1 does; the single-model
//! builds, tooling/solo.sh, build them first); without them the set is empty and the libraries are opened from files
//! (lib.rs). Silos stay files, but those NS_LIB_SILOS names ("qwen4 ...": a single-model binary's) are embedded too, as
//! "silo/<file>", each with its built variants (and their manifests). `EMBED_ID`: a hash of what is embedded (where Windows writes them out).
use std::fmt::Write;
use std::path::PathBuf;

const KINDS: &[&str] = &["llm", "image", "video", "audio", "model3d"];

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    println!("cargo:rerun-if-env-changed=NS_LIB_DIST");
    println!("cargo:rerun-if-env-changed=NS_LIB_SILOS");
    println!("cargo:rerun-if-env-changed=NS_LIB_KINDS");
    println!("cargo:rerun-if-changed={}", std::env::var("NS_LIB_DIST").map(PathBuf::from).unwrap_or_else(|_| manifest.join("../../dist")).join("silo").display());
    let windows = std::env::var_os("CARGO_CFG_WINDOWS").is_some();
    let file = |stem: &str| if windows { format!("{stem}.dll") } else { format!("lib{stem}.so") };
    let dist = std::env::var("NS_LIB_DIST").map(PathBuf::from).unwrap_or_else(|_| manifest.join("../../dist"));
    // NS_LIB_KINDS: only these kinds' libraries (a single-model binary: its kind's)
    let kinds: Vec<String> = std::env::var("NS_LIB_KINDS").ok().filter(|v| !v.trim().is_empty())
        .map(|v| v.split([' ', ',']).filter(|k| !k.is_empty()).map(String::from).collect())
        .unwrap_or_else(|| KINDS.iter().map(|k| k.to_string()).collect());
    let mut names: Vec<String> = kinds.iter().map(|k| file(&format!("nextcuda-{k}"))).collect();
    for s in std::env::var("NS_LIB_SILOS").unwrap_or_default().split([' ', ',']).filter(|s| !s.is_empty()) {
        names.push(format!("silo/{}", file(&format!("nextcuda-{s}"))));
        // its variants (silo/<stem>@<name>.<ext>, each with its manifest .yml beside it), found in the built set
        let stem = file(&format!("nextcuda-{s}"));
        let (stem, ext) = stem.rsplit_once('.').expect("a library's file name");
        let mut found: Vec<String> = std::fs::read_dir(dist.join("silo")).into_iter().flatten().flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.strip_prefix(stem).and_then(|r| r.strip_prefix('@')).is_some_and(|r| r.ends_with(&format!(".{ext}")) || r.ends_with(".yml")))
            .collect();
        found.sort();
        names.extend(found.into_iter().map(|n| format!("silo/{n}")));
    }
    let mut src = String::from("pub static LIBS: &[(&str, &[u8])] = &[\n");
    // FNV-1a over each embedded file's name, size and modification time
    let mut id: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |b: &[u8]| {
        for x in b {
            id = (id ^ *x as u64).wrapping_mul(0x100_0000_01b3);
        }
    };
    for name in &names {
        let p = dist.join(name);
        println!("cargo:rerun-if-changed={}", p.display());
        if p.is_file() {
            let abs = std::fs::canonicalize(&p).unwrap_or(p);
            let m = std::fs::metadata(&abs).expect("an embedded library's metadata");
            mix(name.as_bytes());
            mix(&m.len().to_le_bytes());
            if let Ok(t) = m.modified().map(|t| t.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos())) {
                mix(&t.to_le_bytes());
            }
            writeln!(src, "    ({name:?}, include_bytes!({:?})),", abs.display().to_string()).expect("string write");
        }
    }
    src.push_str("];\n");
    writeln!(src, "#[allow(dead_code)]\npub const EMBED_ID: &str = \"{id:016x}\";").expect("string write");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets it")).join("libs_embedded.rs");
    std::fs::write(out, src).expect("write libs_embedded.rs");
}
