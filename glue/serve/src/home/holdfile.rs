//! The holds kept across a restart: `holds.json` beside the registry, as nextsycl writes it (its `hold.rs`): model id ->
//! {rsvp_until (an rsvp_s hold, unix seconds), keep_until (a chat request's X-Keep-Up-S / keep_up_s), release (the last
//! rsvp_s was 0: it goes when idle)}. The door writes it whenever a hold changes and reads it at its start, so a restart
//! (restart-when-idle, a deploy) does not drop a model someone asked to keep; the ones already over are left out.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::rsvp::Hold;

/// The file beside the registry
pub(super) fn file_beside(registry: &Path) -> PathBuf {
    registry.with_file_name("holds.json")
}

/// What the file holds that is not over at `now`: the rsvp holds (with their release) and the chat keeps
pub(super) fn read(file: &Path, now: f64) -> (BTreeMap<String, Hold>, BTreeMap<String, f64>) {
    let v: Value = std::fs::read(file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(json!({}));
    let (mut holds, mut keeps) = (BTreeMap::new(), BTreeMap::new());
    for (id, h) in v.as_object().into_iter().flatten() {
        let (until, release) = (h["rsvp_until"].as_f64().unwrap_or(0.0), h["release"] == true);
        if until > now || release {
            holds.insert(id.clone(), Hold { until, release });
        }
        if let Some(k) = h["keep_until"].as_f64().filter(|k| *k > now) {
            keeps.insert(id.clone(), k);
        }
    }
    (holds, keeps)
}

/// The holds and keeps not over at `now`, written (readable by everyone: a switcher may run as another user)
pub(super) fn write(file: &Path, holds: &BTreeMap<String, Hold>, keeps: &BTreeMap<String, f64>, now: f64) -> Result<(), String> {
    let mut v = serde_json::Map::new();
    for (id, h) in holds.iter().filter(|(_, h)| h.until > now || h.release) {
        v.insert(id.clone(), json!({"rsvp_until": h.until, "keep_until": 0.0, "release": h.release}));
    }
    for (id, k) in keeps.iter().filter(|(_, k)| **k > now) {
        let e = v.entry(id.clone()).or_insert_with(|| json!({"rsvp_until": 0.0, "keep_until": 0.0, "release": false}));
        e["keep_until"] = json!(k);
    }
    let tmp = file.with_extension("json.tmp");
    std::fs::write(&tmp, Value::Object(v).to_string()).map_err(|e| format!("{}: {e}", tmp.display()))?;
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644));
    }
    std::fs::rename(&tmp, file).map_err(|e| format!("{}: {e}", file.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_and_keeps_survive_in_their_file_and_the_finished_are_left_out() {
        let dir = std::env::temp_dir().join(format!("nextcuda-holds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = file_beside(&dir.join("models.json"));
        let holds: BTreeMap<String, Hold> = [("alive".to_string(), Hold { until: 1600.0, release: false }), ("over".to_string(), Hold { until: 900.0, release: false }),
                                             ("going".to_string(), Hold { until: 900.0, release: true })].into();
        let keeps: BTreeMap<String, f64> = [("chat".to_string(), 1300.0), ("alive".to_string(), 1100.0), ("stale".to_string(), 10.0)].into();
        write(&f, &holds, &keeps, 1000.0).unwrap();
        let (h, k) = read(&f, 1000.0);
        assert_eq!(h.keys().collect::<Vec<_>>(), ["alive", "going"], "the one over is left out; a release stands");
        assert_eq!((h["alive"].until, h["going"].release), (1600.0, true));
        assert_eq!(k, [("alive".to_string(), 1100.0), ("chat".to_string(), 1300.0)].into());
        // nextsycl's own file reads the same
        std::fs::write(&f, r#"{"m": {"keep_until": 2000.0, "rsvp_until": 1500.0, "release": false}}"#).unwrap();
        let (h, k) = read(&f, 1000.0);
        assert_eq!((h["m"].until, k["m"]), (1500.0, 2000.0));
        assert_eq!(read(&dir.join("none.json"), 1000.0).0.len(), 0, "no file: no holds");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
