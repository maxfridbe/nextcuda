//! The model card this binary serves (NS_SOLO_CARD: its path under model-cards/ without .yml, default
//! llm/qwen4-35b-a3b-nvfp4), embedded as JSON (OUT_DIR/card.json); its id as NS_SOLO_ID.
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=NS_SOLO_CARD");
    let card = std::env::var("NS_SOLO_CARD").unwrap_or_else(|_| "llm/qwen4-35b-a3b-nvfp4".into());
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let path = manifest.join("../../model-cards").join(format!("{card}.yml"));
    println!("cargo:rerun-if-changed={}", path.display());
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e} (NS_SOLO_CARD names a card under model-cards/)", path.display()));
    let v: serde_json::Value = serde_yaml::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let id = v["id"].as_str().unwrap_or_else(|| panic!("{}: no id", path.display())).to_string();
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets it"));
    std::fs::write(out.join("card.json"), serde_json::to_string(&v).expect("json")).expect("write card.json");
    println!("cargo:rustc-env=NS_SOLO_ID={id}");
}
