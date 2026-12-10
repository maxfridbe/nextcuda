//! Loading a language model's engine as the programs do (`nextcuda llm serve`, the single-model binaries): the engine
//! for the file's architecture, its `--opt-NAME`s, the model card's preset for the GPUs and the silo variant's settings
//! set before it loads.
use crate::{Engine, EngineKind, LoadOptions};
use nextcuda_core::{At, EngineOption};
use nextcuda_gguf::Gguf;
use std::sync::Arc;

/// An llm engine's options and the runtime's common ones
pub fn options_of(k: &EngineKind) -> Vec<EngineOption> {
    k.options.iter().chain(crate::COMMON_OPTIONS).copied().collect()
}

/// The engine of `kinds` for `f`'s architecture, loaded on `gpus`, with `given` (the command line's --opt-NAMEs)
pub fn load_engine<'g>(kinds: &[EngineKind], given: &nextcuda_core::options::Given, f: &'g Gguf, gpus: &[Arc<nextcuda_core::Gpu>], o: LoadOptions,
                       log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>, String> {
    let k = crate::kind_for(kinds, f)?;
    // the --opt-NAMEs: the variables the engine and its kernels read, set before it loads (no other thread reads the
    // environment yet: the server's start after the load)
    for (var, v) in nextcuda_core::options::resolve(given, &options_of(k), At::Load, k.name)? {
        log(format!("option {var}={v}"));
        std::env::set_var(var, v);
    }
    let on: Vec<usize> = gpus.iter().map(|g| g.index).collect();
    // the model card's preset for these GPUs (NS_PRESETS from the registry; NS_PRESET picks one): below the card's own
    // settings, --opt and the environment, above the silo variant's
    for line in card_preset(&on)? {
        log(line);
    }
    // the silo variant's settings for these GPUs: below everything set above (CONTRIBUTING rule 5)
    for line in nextcuda_core::apply_variant_settings(k.archs, &on, &options_of(k)).map_err(|e| e.0)? {
        log(line);
    }
    // (Windows: what was set above, into the kernels' C runtime)
    nextcuda_core::sync_env();
    (k.load)(f, gpus, &o, log).map_err(|e| e.0)
}

/// A model card's presets, as its registry entry passes them (NS_PRESETS, JSON: {"presets": {NAME: {"env": {VAR: VALUE},
/// "recommended_for": a silo variant's match rule - cc_min, cc_max, vram_mb_min, vram_mb_max, units_min, units_max,
/// name}}, "recommended": NAME}): the one NS_PRESET names, else the first recommended for every GPU of the load, else
/// "recommended"; each of its variables the environment does not already have set. The log's lines.
pub fn card_preset(gpus: &[usize]) -> Result<Vec<String>, String> {
    let Some(text) = std::env::var("NS_PRESETS").ok().filter(|t| !t.trim().is_empty()) else { return Ok(Vec::new()) };
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("NS_PRESETS: {e}"))?;
    let presets = v["presets"].as_object().cloned().unwrap_or_default();
    let devices: Vec<nextcuda_core::variant::DeviceInfo> = match nextcuda_core::api() {
        Ok(a) => gpus.iter().filter_map(|g| a.device_info(*g).ok()).collect(),
        Err(_) => Vec::new(),
    };
    let fits = |m: &serde_json::Value| -> bool {
        let Some(o) = m.as_object() else { return false };
        let n = |k: &str| o.get(k).and_then(|x| x.as_u64());
        let rule = nextcuda_core::variant::Match {
            vram_mb_min: n("vram_mb_min"), vram_mb_max: n("vram_mb_max"),
            units_min: n("units_min").map(|x| x as u32), units_max: n("units_max").map(|x| x as u32),
            mhz_min: n("mhz_min").map(|x| x as u32), mhz_max: n("mhz_max").map(|x| x as u32),
            cc_min: n("cc_min").map(|x| x as u32), cc_max: n("cc_max").map(|x| x as u32),
            name: o.get("name").and_then(|x| x.as_str()).map(str::to_string),
        };
        !devices.is_empty() && devices.iter().all(|d| rule.matches(d))
    };
    let (name, why) = if let Some(n) = std::env::var("NS_PRESET").ok().filter(|n| !n.trim().is_empty()) {
        (n, "chosen (NS_PRESET)".to_string())
    } else if let Some((n, _)) = presets.iter().find(|(_, p)| fits(&p["recommended_for"])) {
        let card = devices.first().map_or(String::new(), |d| d.card_id());
        (n.clone(), format!("recommended for {card}"))
    } else if let Some(n) = v["recommended"].as_str() {
        (n.to_string(), "the card's recommended".to_string())
    } else {
        return Ok(Vec::new());
    };
    let Some(p) = presets.get(&name) else {
        return Err(format!("preset {name}: not one of the card's ({})", presets.keys().cloned().collect::<Vec<_>>().join(", ")));
    };
    let mut log = vec![format!("preset {name}: {why}")];
    for (var, val) in p["env"].as_object().into_iter().flatten() {
        let val = val.as_str().map(str::to_string).unwrap_or_else(|| val.to_string());
        match std::env::var(var) {
            Ok(given) => log.push(format!("preset {name}: {var}={val} not applied - {var}={given} is given")),
            Err(_) => {
                log.push(format!("preset {name}: {var}={val}"));
                std::env::set_var(var, &val);
            }
        }
    }
    Ok(log)
}

/// `--ctx max`: what the cards hold, never past the model's own context (its GGUF's `context_length`, when it says)
pub fn ctx_max_capped(fit: usize, trained: Option<usize>) -> usize {
    trained.map_or(fit, |t| fit.min(t))
}
