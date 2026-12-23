//! The backplane's lifecycle against a fake box, no GPU: the program it runs (`exe`) is a shell script that logs its
//! arguments and "starts" and "stops" servers by writing and removing a file; the image/audio servers and the video
//! studio are threads on 127.0.0.1 that answer from those files; the card sampler is a thread that reads them too.
//! What is asserted is what the front door ran (the log) and what it answered.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::registry::Store;
use super::{now, Home, Options, Ports};
use serde_json::{json, Value};

struct Mem {
    models: Mutex<Vec<Value>>,
    settings: Mutex<std::collections::BTreeMap<String, String>>,
    file: PathBuf,
}

struct Shared(Arc<Mem>);

impl Store for Shared {
    fn models(&self) -> Result<Vec<Value>, String> {
        Ok(self.0.models.lock().unwrap().clone())
    }
    fn update(&self, id: &str, f: &mut dyn FnMut(&mut Value)) -> Result<Value, String> {
        let mut v = self.0.models.lock().unwrap();
        let m = v.iter_mut().find(|m| m["id"] == id).ok_or("no model")?;
        f(m);
        Ok(m.clone())
    }
    fn registry_file(&self) -> PathBuf {
        self.0.file.clone()
    }
    fn get(&self, name: &str) -> Option<String> {
        self.0.settings.lock().unwrap().get(name).cloned()
    }
    fn in_env(&self, _: &str) -> bool {
        false
    }
    fn file(&self) -> PathBuf {
        PathBuf::new()
    }
    fn guide(&self, _: &Value) -> Option<String> {
        None
    }
}

struct World {
    dir: PathBuf,
    home: Arc<Home>,
    mem: Arc<Mem>,
    stop: Arc<AtomicBool>,
    audio: u16,
}

impl Drop for World {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn read_head(s: &mut std::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut b = [0u8; 1024];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        match s.read(&mut b) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&b[..n]),
        }
    }
    // (the body too, or closing on it resets the caller's connection)
    let head = String::from_utf8_lossy(&buf).into_owned();
    let len = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").and_then(|v| v.trim().parse::<usize>().ok())).unwrap_or(0);
    let have = buf.len() - buf.windows(4).position(|w| w == b"\r\n\r\n").map_or(0, |i| i + 4);
    let mut rest = vec![0u8; len.saturating_sub(have)];
    let _ = s.read_exact(&mut rest);
    head
}

fn reply(s: &mut std::net::TcpStream, status: &str, body: &Value) {
    let b = body.to_string();
    let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
}

/// A kind's server: answers /internal_api/info and /internal_api/progress from model-PORT and busy-PORT files; with no model file it
/// does not answer (nothing is loaded)
fn serve_kind(l: TcpListener, dir: PathBuf, port: u16) {
    std::thread::spawn(move || {
        for mut s in l.incoming().flatten() {
            let head = read_head(&mut s);
            let Ok(model) = std::fs::read_to_string(dir.join(format!("model-{port}"))) else { continue };
            // a live conversation (/v1/realtime): the 101, then what it reads upper-cased back until the client closes;
            // the request line kept in upgraded-PORT
            if head.to_ascii_lowercase().contains("upgrade: websocket") {
                let _ = std::fs::write(dir.join(format!("upgraded-{port}")), head.lines().next().unwrap_or(""));
                std::thread::spawn(move || {
                    let _ = s.write_all(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n");
                    let mut b = [0u8; 256];
                    while let Ok(n @ 1..) = s.read(&mut b) {
                        if s.write_all(&b[..n].to_ascii_uppercase()).is_err() {
                            break;
                        }
                    }
                });
                continue;
            }
            if head.starts_with("GET /internal_api/info") {
                reply(&mut s, "200 OK", &json!({"model": model.trim(), "loading": false}));
            } else {
                reply(&mut s, "200 OK", &json!({"busy": dir.join(format!("busy-{port}")).exists()}));
            }
        }
    });
}

/// The video studio: /internal_api/engine/status from the `engines` file (no file: the daemon is down), /rpc/status idle unless
/// a `renders` file is there
fn serve_studio(l: TcpListener, dir: PathBuf) {
    std::thread::spawn(move || {
        for mut s in l.incoming().flatten() {
            let head = read_head(&mut s);
            if head.contains("/internal_api/engine/status") {
                match std::fs::read_to_string(dir.join("engines")) {
                    Ok(e) => {
                        let engines: Vec<Value> = e.trim().split(',').filter(|x| !x.is_empty()).map(|n| json!({"name": n})).collect();
                        reply(&mut s, "200 OK", &json!({"engines": engines, "gpus": [], "unload_after_idle_seconds": 600}));
                    }
                    Err(_) => reply(&mut s, "502 Bad Gateway", &json!({"error": "the daemon does not answer"})),
                }
            } else if head.contains("/internal_api/engine/keep") {
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("keeps")).unwrap();
                let _ = writeln!(f, "keep");
                reply(&mut s, "200 OK", &json!({"keep_until": 0}));
            } else if let Some(i) = head.find("/internal_api/clip?label=") {
                let label: String = head[i + "/internal_api/clip?label=".len()..].chars().take_while(|c| c.is_ascii_alphanumeric() || "-_.".contains(*c)).collect();
                if dir.join(format!("clip-{label}")).exists() {
                    reply(&mut s, "200 OK", &json!({"label": label, "state": "running"}));
                } else {
                    reply(&mut s, "404 Not Found", &json!({"error": "no queued clip with that label"}));
                }
            } else if head.contains("/rpc/status") {
                reply(&mut s, "200 OK", &json!({"result": {"idle": !dir.join("renders").exists()}}));
            } else {
                reply(&mut s, "404 Not Found", &json!({"error": "no"}));
            }
        }
    });
}

const SCRIPT: &str = r#"#!/bin/sh
D=__DIR__
echo "$* |idle=$NS_VIDEO_IDLE" >> $D/log
kind=$1; cmd=$2; shift 2
case "$kind" in
 video)
  case "$cmd" in
   start) eng=""; while [ $# -gt 0 ]; do case "$1" in --model|--engine) eng="$eng,$2"; shift;; esac; shift; done; echo "${eng#,}" > $D/engines;;
   stop) rm -f $D/engines;;
  esac;;
 image|audio|model3d)
  case "$cmd" in
   start) id=$1; port=""; while [ $# -gt 0 ]; do [ "$1" = --port ] && port=$2; shift; done; echo "$id" > $D/model-$port;;
   stop) slot=0; while [ $# -gt 0 ]; do [ "$1" = --slot ] && slot=$2; shift; done; port=$(sed -n "$((slot+1))p" $D/ports-$kind); rm -f $D/model-$port;;
  esac;;
esac
exit 0
"#;

/// The chat server: /v1/models names the model in the `llm-model` file (no file: nothing answers)
fn serve_llm(l: TcpListener, dir: PathBuf) {
    std::thread::spawn(move || {
        for mut s in l.incoming().flatten() {
            let _ = read_head(&mut s);
            let Ok(m) = std::fs::read_to_string(dir.join("llm-model")) else { continue };
            reply(&mut s, "200 OK", &json!({"data": [{"id": m.trim()}]}));
        }
    });
}

/// A box with one audio server slot (one 12 GiB card) and a video studio; `idle_minutes` 10
fn world(name: &str, models: Vec<Value>) -> World {
    let dir = std::env::temp_dir().join(format!("nextcuda-fx-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let exe = dir.join("fake.sh");
    std::fs::write(&exe, SCRIPT.replace("__DIR__", &dir.to_string_lossy())).unwrap();
    std::process::Command::new("chmod").arg("755").arg(&exe).status().unwrap();
    let (la, ls) = (TcpListener::bind("127.0.0.1:0").unwrap(), TcpListener::bind("127.0.0.1:0").unwrap());
    let (audio, video) = (la.local_addr().unwrap().port(), ls.local_addr().unwrap().port());
    std::fs::write(dir.join("ports-audio"), format!("{audio}\n")).unwrap();
    serve_kind(la, dir.clone(), audio);
    serve_studio(ls, dir.clone());
    let ll = TcpListener::bind("127.0.0.1:0").unwrap();
    let llm = ll.local_addr().unwrap().port();
    serve_llm(ll, dir.clone());
    let mem = Arc::new(Mem { models: Mutex::new(models), settings: Mutex::new(Default::default()), file: dir.join("models.json") });
    let ports = Ports { llm, switch: 1, image: 0, audio, model3d: 0, image2: 0, audio2: 0, model3d2: 0, video, chat_ui: 0 };
    let o = Options { wfe: PathBuf::new(), exe, ports, serve_host: "127.0.0.1".into(), cfg: Box::new(Shared(mem.clone())), idle_minutes: 10 };
    let home = Home::build(o).unwrap();
    *home.cards.lock().unwrap() = cards_of(&dir, audio, &mem);
    // the sampler: the card as the files say it is
    let stop = Arc::new(AtomicBool::new(false));
    let (h, d, m, st) = (home.clone(), dir.clone(), mem.clone(), stop.clone());
    std::thread::spawn(move || {
        while !st.load(Ordering::Relaxed) {
            *h.cards.lock().unwrap() = cards_of(&d, audio, &m);
            std::thread::sleep(Duration::from_millis(40));
        }
    });
    World { dir, home, mem, stop, audio }
}

/// One 12 GiB card with the audio server's model on it when its file is there
fn cards_of(dir: &Path, audio: u16, mem: &Mem) -> Value {
    let mut procs = Vec::new();
    let mut used = 300;
    if let Ok(id) = std::fs::read_to_string(dir.join(format!("model-{audio}"))) {
        let id = id.trim().to_string();
        let mb = mem.models.lock().unwrap().iter().find(|m| m["id"] == id.as_str()).and_then(|m| m["vram_gib"].as_f64()).unwrap_or(1.0) * 1024.0;
        used += mb as u64;
        procs.push(json!({"kind": "audio", "port": audio.to_string(), "model_id": id, "model": id, "vram_mb": mb as u64}));
    }
    json!([{"index": 0, "vram_total_mb": 12288, "vram_used_mb": used, "procs": procs}])
}

fn model(id: &str, kind: &str, gib: f64) -> Value {
    json!({"id": id, "title": id, "kind": kind, "arch": "x", "enabled": true, "gpus": "0", "vram_gib": gib, "file": ""})
}

impl World {
    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.join("log")).unwrap_or_default()
    }
    fn count(&self, needle: &str) -> usize {
        self.log().lines().filter(|l| l.contains(needle)).count()
    }
    fn wait_log(&self, needle: &str) {
        let t0 = Instant::now();
        while self.count(needle) == 0 {
            assert!(t0.elapsed() < Duration::from_secs(10), "no `{needle}` in the log:\n{}", self.log());
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    fn entry(&self, id: &str) -> Value {
        self.mem.models.lock().unwrap().iter().find(|m| m["id"] == id).cloned().unwrap()
    }
    /// A model loaded as if a request had loaded it
    fn load_now(&self, id: &str) {
        std::fs::write(self.dir.join(format!("model-{}", self.audio)), id).unwrap();
        std::thread::sleep(Duration::from_millis(150));
    }
}

fn big(id: &str) -> Value {
    // 7 GiB on a 12 GiB card: two do not fit together
    model(id, "audio", 7.0)
}

#[test]
fn a_request_spins_the_model_up_and_it_ends_when_idle() {
    let w = world("spin", vec![big("a")]);
    let lease = w.home.ensure("a").unwrap();
    drop(lease);
    assert_eq!(w.count("audio start a"), 1);
    // the idle timer is the server's own --idle-exit, in minutes the setting says
    assert!(w.log().contains("--idle-exit 600"), "{}", w.log());
    // loaded now: the next request does not start it again
    drop(w.home.ensure("a").unwrap());
    assert_eq!(w.count("audio start a"), 1);
}

#[test]
fn a_disabled_model_never_loads() {
    let mut d = big("d");
    d["enabled"] = json!(false);
    d["pinned"] = json!(true);
    let w = world("disabled", vec![d]);
    assert_eq!(w.home.ensure("d").err().map(|e| e.0), Some(409));
    assert_eq!(w.home.load_async("d").err().map(|e| e.0), Some(409));
    assert_eq!(w.home.pin("d").err().map(|e| e.0), Some(409));
    // and a pin left on it is not loaded at serve start
    w.home.load_pinned();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(w.log(), "");
}

#[test]
fn a_pin_loads_now_keeps_the_server_without_an_idle_exit_and_survives_a_restart() {
    let w = world("pin", vec![big("a")]);
    w.home.pin("a").unwrap();
    w.wait_log("audio start a");
    assert!(!w.log().contains("--idle-exit"), "a pinned model's server does not end itself: {}", w.log());
    assert_eq!(w.entry("a")["pinned"], true);
    // a restart of serve: the same registry, the model gone from the card -> loaded again from the pin
    std::fs::remove_file(w.dir.join(format!("model-{}", w.audio))).unwrap();
    let again = Home::build(Options {
        wfe: PathBuf::new(), exe: w.dir.join("fake.sh"), serve_host: "127.0.0.1".into(), cfg: Box::new(Shared(w.mem.clone())), idle_minutes: 10,
        ports: Ports { llm: 1, switch: 1, image: 0, audio: w.audio, model3d: 0, image2: 0, audio2: 0, model3d2: 0, video: 1, chat_ui: 0 },
    }).unwrap();
    *again.cards.lock().unwrap() = cards_of(&w.dir, w.audio, &w.mem);
    again.load_pinned();
    let t0 = Instant::now();
    while w.count("audio start a") < 2 {
        assert!(t0.elapsed() < Duration::from_secs(10), "not loaded again:\n{}", w.log());
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn unpin_clears_the_flag_and_unloads_nothing_and_disable_unpins() {
    let w = world("unpin", vec![big("a"), big("b")]);
    w.home.pin("a").unwrap();
    w.wait_log("audio start a");
    w.home.unpin("a").unwrap();
    assert_eq!(w.entry("a")["pinned"], false);
    assert_eq!(w.count("audio stop"), 0, "unpin does not unload: {}", w.log());
    w.home.pin("b").unwrap();
    assert_eq!(w.entry("b")["pinned"], true);
    w.home.disable("b", false).unwrap();
    assert_eq!(w.entry("b")["pinned"], false);
    assert_eq!(w.entry("b")["enabled"], false);
}

#[test]
fn a_pinned_model_is_not_evicted_and_the_no_room_answer_names_the_pin() {
    let w = world("pinned-room", vec![big("a"), big("b")]);
    w.home.pin("a").unwrap();
    w.wait_log("audio start a");
    std::thread::sleep(Duration::from_millis(200));
    let b = w.entry("b");
    let why = match w.home.place(&b, "b", "audio", None).unwrap() {
        Ok(_) => panic!("b took the pinned model's room"),
        Err(super::life::Wait::Room(why)) => why,
        Err(super::life::Wait::Taken(why)) => panic!("no GPU run here: {why}"),
    };
    assert!(why.contains("pinned: a"), "{why}");
    assert!(why.contains("needs ~"), "{why}");
    assert_eq!(w.count("audio stop"), 0, "{}", w.log());
    // as the caller sees it: 503, code no_room
    let e = super::api::rpc_error("audio.speak", 503, None, &why);
    assert_eq!(e["code"], "no_room");
}

#[test]
fn an_idle_unpinned_holder_is_evicted_for_room_then_the_other_loads() {
    let w = world("evict", vec![big("a"), big("b")]);
    drop(w.home.ensure("a").unwrap());
    std::thread::sleep(Duration::from_millis(200));
    let b = w.entry("b");
    let lease = w.home.place(&b, "b", "audio", None).unwrap().ok().expect("room made by stopping the idle one");
    drop(lease);
    assert_eq!(w.count("audio stop"), 1);
    assert_eq!(w.count("audio start b"), 1);
    // after an unpin the pinned one is evictable too
    let w = world("evict2", vec![big("a"), big("b")]);
    w.home.pin("a").unwrap();
    w.wait_log("audio start a");
    std::thread::sleep(Duration::from_millis(200));
    w.home.unpin("a").unwrap();
    let b = w.entry("b");
    assert!(w.home.place(&b, "b", "audio", None).unwrap().is_ok());
    assert_eq!(w.count("audio stop"), 1);
}

#[test]
fn a_video_request_with_the_daemon_down_applies_it_first() {
    let w = world("video-down", vec![model("minimax-h3", "video", 20.0), model("ltx2", "video", 20.0)]);
    // no engines file: the daemon is down
    w.home.video_ensure_within(Duration::from_secs(10)).unwrap();
    assert_eq!(w.count("video start --model minimax-h3 --engine ltx2 --gpu 0"), 1, "{}", w.log());
    // up now: a second request starts nothing
    w.home.video_ensure_within(Duration::from_secs(10)).unwrap();
    assert_eq!(w.count("video start"), 1);
}

#[test]
fn a_video_daemon_without_an_enabled_engine_is_restarted_unless_a_clip_renders() {
    let w = world("video-engine", vec![model("minimax-h3", "video", 20.0), model("ltx2", "video", 20.0)]);
    std::fs::write(w.dir.join("engines"), "minimax-h3").unwrap();
    std::fs::write(w.dir.join("renders"), "").unwrap();
    // a clip renders: the daemon it has answers, nothing is stopped
    w.home.video_ensure_within(Duration::from_secs(5)).unwrap();
    assert_eq!(w.count("video stop"), 0, "{}", w.log());
    std::fs::remove_file(w.dir.join("renders")).unwrap();
    w.home.video_ensure_within(Duration::from_secs(10)).unwrap();
    assert_eq!(w.count("video stop"), 1);
    assert_eq!(w.count("video start --model minimax-h3 --engine ltx2"), 1);
}

#[test]
fn no_video_model_enabled_starts_no_daemon() {
    let mut off = model("ltx2", "video", 20.0);
    off["enabled"] = json!(false);
    let w = world("video-off", vec![off]);
    w.home.video_ensure_within(Duration::from_secs(2)).unwrap();
    assert_eq!(w.count("video start"), 0);
}

/// Serve one request for `id` under an rsvp_s of `ask` (as `work` does): the lease is held while `f` runs
fn request<T>(w: &World, id: &str, ask: Option<f64>, f: impl FnOnce() -> T) -> T {
    let body = ask.map_or(json!({}), |a| json!({"rsvp_s": a}));
    let _s = super::rsvp::scope(&body);
    let lease = w.home.ensure(id).unwrap();
    let r = f();
    drop(lease);
    r
}

fn refused(w: &World, id: &str) -> Result<String, ()> {
    let m = w.entry(id);
    match w.home.place(&m, id, "audio", None).unwrap() {
        Ok(_) => Err(()),
        Err(super::life::Wait::Room(why) | super::life::Wait::Taken(why)) => Ok(why),
    }
}

#[test]
fn a_hold_keeps_the_model_past_its_idle_time_and_blocks_room_eviction() {
    let w = world("hold", vec![big("a"), big("b")]);
    request(&w, "a", Some(600.0), || ());
    assert!(w.home.held_s("a") > 590.0, "{}", w.home.held_s("a"));
    assert!(w.home.kept_ids(&w.home.models()).contains("a"));
    std::thread::sleep(Duration::from_millis(200));
    let why = refused(&w, "b").expect("b cannot take a held model's room");
    assert!(why.contains("held by rsvp_s: a"), "{why}");
    assert_eq!(w.count("audio stop"), 0);
    // the keeper's tick touches the held server (its --idle-exit clock) and does not stop it
    w.home.keep_tick();
    assert_eq!(w.count("audio stop"), 0);
}

#[test]
fn a_hold_blocks_eviction_until_it_expires_then_allows_it() {
    let w = world("hold-expire", vec![big("a"), big("b")]);
    drop(w.home.ensure("a").unwrap());
    w.home.hold_after("a", 1.0);
    std::thread::sleep(Duration::from_millis(200));
    assert!(refused(&w, "b").is_ok());
    std::thread::sleep(Duration::from_millis(1100));
    assert!(w.home.kept_ids(&w.home.models()).is_empty());
    assert!(refused(&w, "b").is_err(), "the hold ran out: a is evicted for b");
    assert_eq!(w.count("audio stop"), 1);
}

#[test]
fn the_cap_clamps_a_larger_rsvp_and_an_absent_one_holds_nothing() {
    let w = world("hold-cap", vec![big("a")]);
    w.mem.settings.lock().unwrap().insert("NS_MAX_RSVP_S".into(), "60".into());
    request(&w, "a", Some(9000.0), || ());
    let h = w.home.held_s("a");
    assert!(h > 55.0 && h <= 60.0, "{h}");
    let w = world("hold-none", vec![big("a")]);
    request(&w, "a", None, || ());
    assert_eq!(w.home.held_s("a"), 0.0);
    assert!(w.home.kept_ids(&w.home.models()).is_empty(), "the normal idle rules");
}

#[test]
fn a_later_shorter_rsvp_does_not_shorten_a_hold() {
    let w = world("hold-longer", vec![big("a")]);
    request(&w, "a", Some(600.0), || ());
    request(&w, "a", Some(5.0), || ());
    assert!(w.home.held_s("a") > 590.0, "{}", w.home.held_s("a"));
}

#[test]
fn the_hold_starts_when_the_request_ends_not_when_it_came() {
    let w = world("hold-clock", vec![big("a")]);
    // a request that runs longer than its rsvp: still held for the full rsvp after it ends
    request(&w, "a", Some(1.5), || std::thread::sleep(Duration::from_millis(1800)));
    assert!(w.home.held_s("a") > 1.2, "{}", w.home.held_s("a"));
    // while it runs the server has work (never idle, never evictable) whatever the rsvp
    let w = world("hold-busy", vec![big("a"), big("b")]);
    request(&w, "a", Some(0.0), || {
        let (h, m) = (w.home.clone(), w.entry("b"));
        std::thread::spawn(move || {
            let _ = h.place(&m, "b", "audio", None);
        });
        std::thread::sleep(Duration::from_millis(500));
        assert_eq!(w.count("audio stop"), 0, "a model serving a request is not stopped for b: {}", w.log());
    });
    // a request that fails starts its hold at that moment
    let w = world("hold-fail", vec![big("a")]);
    let r: Result<(), String> = (|| {
        let _s = super::rsvp::scope(&json!({"rsvp_s": 300.0}));
        let _lease = w.home.ensure("a").map_err(|e| e.1)?;
        Err("the engine failed".to_string())
    })();
    assert!(r.is_err());
    assert!(w.home.held_s("a") > 290.0);
    // an in-flight request with a shorter rsvp does not shorten a finished one's hold
    request(&w, "a", Some(600.0), || ());
    request(&w, "a", Some(10.0), || std::thread::sleep(Duration::from_millis(100)));
    assert!(w.home.held_s("a") > 590.0);
}

#[test]
fn rsvp_zero_releases_the_model_as_soon_as_it_is_idle_unless_pinned_or_held() {
    let w = world("release", vec![big("a")]);
    request(&w, "a", Some(0.0), || ());
    assert_eq!(w.count("audio stop"), 0, "the tick is what releases it");
    w.home.keep_tick();
    assert_eq!(w.count("audio stop"), 1, "{}", w.log());
    // a pin overrides: nothing releases it
    let w = world("release-pin", vec![big("a")]);
    w.home.pin("a").unwrap();
    w.wait_log("audio start a");
    std::thread::sleep(Duration::from_millis(300));
    request(&w, "a", Some(0.0), || ());
    w.home.keep_tick();
    assert_eq!(w.count("audio stop"), 0);
    // an earlier, longer hold stands against a later 0
    let w = world("release-held", vec![big("a")]);
    request(&w, "a", Some(600.0), || ());
    request(&w, "a", Some(0.0), || ());
    w.home.keep_tick();
    assert_eq!(w.count("audio stop"), 0);
}

fn seed(w: &World, model: &str, wait_s: f64, run_s: f64) {
    let shape = backplane_scheduler::shape::shape_of("audio.speak", model, &json!({"model": model}));
    w.home.history.record(backplane_scheduler::history::Record { method: "audio.speak".into(), model: model.into(), shape, wait_s, run_s, outcome: "ok".into() });
}

fn code_of(e: &(u16, String)) -> Value {
    super::api::rpc_error("audio.speak", e.0, None, &e.1)
}

#[test]
fn a_request_past_max_willing_to_wait_is_declined_with_no_side_effects() {
    let w = world("wait-decline", vec![big("a"), big("b")]);
    seed(&w, "b", 60.0, 5.0);
    let body = json!({"model": "b", "max_willing_to_wait_s": 10.0});
    let e = w.home.check_wait("audio.speak", &body, 10.0).err().expect("b would take ~60 s to start");
    let err = code_of(&e);
    assert_eq!(err["code"], "wait_too_long");
    assert_eq!(err["retryable"], true);
    assert_eq!(err["max_willing_to_wait_s"], 10.0);
    assert_eq!(err["eta"]["basis"], "shape");
    assert_eq!(err["eta"]["wait_s"], 60.0);
    // nothing started, stopped or queued for it
    assert_eq!(w.log(), "");
    // below the limit it is accepted
    assert!(w.home.check_wait("audio.speak", &body, 120.0).is_ok());
}

#[test]
fn a_hot_model_is_never_declined_and_absent_keeps_the_default_waits() {
    let w = world("wait-hot", vec![big("a")]);
    seed(&w, "a", 60.0, 5.0);
    drop(w.home.ensure("a").unwrap());
    std::thread::sleep(Duration::from_millis(150));
    assert!(w.home.check_wait("audio.speak", &json!({"model": "a"}), 0.0).is_ok(), "hot: wait_s 0");
    assert_eq!(super::rsvp::max_wait(), None);
}

#[test]
fn system_eta_answers_without_doing_any_work() {
    let w = world("eta-only", vec![big("a"), big("b")]);
    seed(&w, "b", 60.0, 5.0);
    let r = w.home.work("system.eta", &json!({"method": "audio.speak", "model": "b", "max_willing_to_wait_s": 10.0})).unwrap();
    assert_eq!(r["would_accept"], false);
    assert_eq!(r["eta"]["wait_s"], 60.0);
    assert_eq!(r["eta"]["run_s"], 5.0);
    assert_eq!(r["max_willing_to_wait_s"], 10.0);
    let r = w.home.work("system.eta", &json!({"method": "audio.speak", "model": "b", "max_willing_to_wait_s": 100.0})).unwrap();
    assert_eq!(r["would_accept"], true);
    // a model with no history: the wait is unknown, so it would be accepted (and enforced by the clock)
    let r = w.home.work("system.eta", &json!({"method": "audio.speak", "model": "a", "max_willing_to_wait_s": 1.0})).unwrap();
    assert_eq!((r["eta"]["basis"].as_str(), r["would_accept"].as_bool()), (Some("none"), Some(true)));
    assert_eq!(w.log(), "", "nothing was loaded");
    assert!(w.home.work("system.eta", &json!({"method": "system.models"})).is_err());
}

#[test]
fn an_unknown_eta_is_enforced_by_the_clock_and_nothing_starts_for_it() {
    let w = world("wait-clock", vec![big("a"), big("c")]);
    w.home.pin("a").unwrap();
    w.wait_log("audio start a");
    std::thread::sleep(Duration::from_millis(200));
    let t0 = Instant::now();
    let e = {
        let _s = super::rsvp::scope(&json!({"max_willing_to_wait_s": 1.0}));
        w.home.ensure("c").err().expect("no room beside the pin")
    };
    assert!(t0.elapsed() < Duration::from_secs(6));
    let err = code_of(&e);
    assert_eq!(err["code"], "wait_too_long");
    assert!(err["waited_s"].as_f64().unwrap() >= 1.0, "{err}");
    assert_eq!(w.count("audio start c"), 0);
    assert_eq!(w.count("audio stop"), 0);
    // without the limit the same request is the room answer, naming the pin
    let why = refused(&w, "c").unwrap();
    assert!(why.contains("pinned: a"), "{why}");
}

#[test]
fn a_queued_job_that_cannot_start_in_time_is_withdrawn() {
    let w = world("wait-job", vec![big("a")]);
    let job = |id: &str, max: f64, age: f64| json!({"id": id, "kind": "audio", "method": "audio.speak", "label": id, "state": "queued", "created": now() - age,
                                                    "order": now(), "body": {"model": "a", "text": "hi", "max_willing_to_wait_s": max}});
    w.home.jobs.list.lock().unwrap().push(job("late", 2.0, 30.0));
    w.home.jobs.list.lock().unwrap().push(job("fine", 600.0, 30.0));
    w.home.withdraw_waiting();
    let l = w.home.jobs.list.lock().unwrap();
    let late = l.iter().find(|j| j["id"] == "late").unwrap();
    assert_eq!(late["state"], "failed");
    assert_eq!(late["error"]["code"], "wait_too_long");
    assert_eq!(l.iter().find(|j| j["id"] == "fine").unwrap()["state"], "queued");
}

#[test]
fn a_finished_request_goes_into_the_history_and_feeds_the_next_eta() {
    let w = world("history", vec![big("a")]);
    w.home.record_work("audio.speak", &json!({"model": "a", "text": "hi"}), "a", 12.0, 3.0, "ok", None);
    w.home.record_work("audio.speak", &json!({"model": "a", "text": "hi"}), "a", 40.0, 9.0, "failed", None);
    let eta = w.home.eta_for("audio.speak", &json!({"model": "a", "text": "hi"}), None);
    assert_eq!((eta["basis"].as_str(), eta["run_s"].as_f64()), (Some("shape"), Some(3.0)), "{eta}");
    w.home.history.sync();
    assert!(w.dir.join("history").read_dir().unwrap().count() >= 2);
}

#[test]
fn rsvp_s_is_in_the_methods_that_run_a_model() {
    let has = |n: &str| super::methods::find(n).unwrap().fields.iter().any(|f| f.name == "rsvp_s" && f.optional);
    assert!(has("audio.speak") && has("image.generate") && has("llm.chat") && has("video.generate"));
    assert!(!has("system.models"));
}

fn chat(id: &str) -> Value {
    json!({"id": id, "title": id, "kind": "llm", "arch": "x", "enabled": true, "gpus": "0", "vram_gib": 6.0, "file": ""})
}

#[test]
fn a_pinned_or_held_chat_model_is_not_swapped_out_for_another() {
    let w = world("chat", vec![chat("a"), chat("b")]);
    std::fs::write(w.dir.join("llm-model"), "a").unwrap();
    assert!(w.home.chat_loaded(&w.home.models()).as_deref() == Some("a"));
    assert!(!w.home.kept_ids(&w.home.models()).contains("a"));
    // pinned: b is answered no_room naming the pin
    w.mem.models.lock().unwrap()[0]["pinned"] = json!(true);
    let e = w.home.chat_room("b").err().expect("a is pinned");
    assert!(e.1.contains("pinned: a"), "{}", e.1);
    assert_eq!(code_of(&e)["code"], "no_room");
    // the pinned model itself is fine
    assert!(w.home.chat_room("a").is_ok());
    // held (an rsvp_s) instead of pinned
    w.mem.models.lock().unwrap()[0]["pinned"] = json!(false);
    w.home.hold_after("a", 300.0);
    let e = w.home.chat_room("b").err().expect("a is held");
    assert!(e.1.contains("held by rsvp_s: a"), "{}", e.1);
    assert!(w.home.chat_idle().is_none(), "a held chat model is not an idle holder");
}

#[test]
fn a_pinned_or_held_video_model_asks_the_daemon_to_keep_its_workers() {
    let w = world("video-keep", vec![model("ltx2", "video", 20.0), model("minimax-h3", "video", 20.0)]);
    w.home.keep_tick();
    assert!(!w.dir.join("keeps").exists(), "nothing pinned or held: the daemon's own idle rule");
    w.mem.models.lock().unwrap()[0]["pinned"] = json!(true);
    w.home.keep_tick();
    assert_eq!(std::fs::read_to_string(w.dir.join("keeps")).unwrap().lines().count(), 1);
    // unpinned: it stops asking (the daemon is back to its normal idle with no restart)
    w.mem.models.lock().unwrap()[0]["pinned"] = json!(false);
    w.home.keep_tick();
    assert_eq!(std::fs::read_to_string(w.dir.join("keeps")).unwrap().lines().count(), 1);
    assert_eq!(w.count("video stop"), 0);
    // a hold does the same
    w.home.hold_after("minimax-h3", 120.0);
    w.home.keep_tick();
    assert_eq!(std::fs::read_to_string(w.dir.join("keeps")).unwrap().lines().count(), 2);
}

#[test]
fn a_clips_hold_starts_when_the_clip_ends() {
    let w = world("clip", vec![model("ltx2", "video", 20.0)]);
    std::fs::write(w.dir.join("clip-x"), "").unwrap();
    w.home.watch_clip("x".into(), "ltx2".into(), 300.0, 0.1);
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(w.home.held_s("ltx2"), 0.0, "the clip is still running: no hold yet");
    std::fs::remove_file(w.dir.join("clip-x")).unwrap();
    let t0 = Instant::now();
    while w.home.held_s("ltx2") == 0.0 {
        assert!(t0.elapsed() < Duration::from_secs(5), "no hold after the clip ended");
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(w.home.held_s("ltx2") > 290.0);
}

#[test]
fn a_jobs_rsvp_starts_its_hold_when_the_job_ends() {
    let w = world("job-hold", vec![big("a")]);
    let job = w.home.submit("audio.speak", &json!({"model": "a", "input": "hello", "wait": false, "rsvp_s": 300.0})).unwrap();
    let id = job["id"].as_str().unwrap().to_string();
    let t0 = Instant::now();
    loop {
        if w.home.jobs.get(&id).is_some_and(|j| matches!(j["state"].as_str(), Some("done" | "failed" | "cancelled"))) {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(15), "the job did not end");
        std::thread::sleep(Duration::from_millis(50));
    }
    // (the fake server cannot speak: it ended, ok or failed - the hold starts at its end all the same)
    std::thread::sleep(Duration::from_millis(100));
    assert!(w.home.held_s("a") > 290.0, "{} {:?}", w.home.held_s("a"), w.home.jobs.get(&id));
    w.home.history.sync();
    assert_eq!(w.home.history.of("model|a").len(), 1);
}

#[test]
fn the_wait_answers_keep_their_outcome_in_the_body() {
    // the /rpc envelope is HTTP 200; error.status says 503 for both, the contract is code + retryable + the fields
    let nr = super::api::rpc_error("audio.speak", 503, None, "its card is held by work that is not idle - GPU 0; x needs ~8.0 GiB; pinned: a (unpin to free the room)");
    assert_eq!((nr["code"].as_str(), nr["retryable"].as_bool(), nr["status"].as_u64()), (Some("no_room"), Some(true), Some(503)));
    let wt = super::api::rpc_error("audio.speak", 503, None, &super::rsvp::wait_tag(json!({"eta": {"wait_s": 60.0}, "max_willing_to_wait_s": 10.0}), "later"));
    assert_eq!((wt["code"].as_str(), wt["retryable"].as_bool(), wt["status"].as_u64()), (Some("wait_too_long"), Some(true), Some(503)));
    assert_eq!(wt["eta"]["wait_s"], 60.0);
    assert_eq!(wt["max_willing_to_wait_s"], 10.0);
}

fn with(mut m: Value, k: &str, v: Value) -> Value {
    m[k] = v;
    m
}

fn small(id: &str) -> Value {
    model(id, "audio", 2.0)
}

fn exclusive() -> Value {
    json!({"mode": "exclusive", "exclusive_reason": "its working memory fills the card"})
}

#[test]
fn an_exclusive_model_gets_its_card_to_itself() {
    let w = world("excl", vec![small("a"), with(small("x"), "coexistence", exclusive())]);
    drop(w.home.ensure("a").unwrap());
    std::thread::sleep(Duration::from_millis(200));
    // a is idle: stopped for x although x would fit beside it by memory
    let x = w.entry("x");
    let lease = w.home.place(&x, "x", "audio", None).unwrap().ok().expect("x gets the card");
    drop(lease);
    assert_eq!(w.count("audio stop"), 1);
    assert_eq!(w.count("audio start x"), 1);
}

#[test]
fn nothing_else_is_started_on_an_exclusive_models_card_and_the_answer_names_it() {
    let w = world("excl2", vec![small("a"), with(small("x"), "coexistence", exclusive())]);
    w.home.pin("x").unwrap();
    w.wait_log("audio start x");
    std::thread::sleep(Duration::from_millis(200));
    let why = refused(&w, "a").expect("a cannot share x's card");
    assert!(why.contains("exclusive: x"), "{why}");
    assert!(why.contains("pinned: x"), "{why}");
    assert_eq!(w.count("audio stop"), 0);
    // unpinned and idle, x is just an idle holder: it goes for a
    w.home.unpin("x").unwrap();
    assert!(refused(&w, "a").is_err());
    assert_eq!(w.count("audio stop"), 1);
}

#[test]
fn shared_with_limits_who_may_be_a_resident_and_a_pin_makes_it_a_refusal() {
    // a runs beside images only; b is audio
    let a = with(small("a"), "coexistence", json!({"shared_with": ["kind:image"]}));
    let w = world("shared-with", vec![a, small("b")]);
    w.home.pin("a").unwrap();
    w.wait_log("audio start a");
    std::thread::sleep(Duration::from_millis(200));
    assert!(refused(&w, "b").is_ok(), "b is not on a's list and a is pinned: no room");
    assert_eq!(w.count("audio stop"), 0);
    // unpinned, a is an idle resident b may not stay beside: it is stopped for b
    w.home.unpin("a").unwrap();
    assert!(refused(&w, "b").is_err());
    assert_eq!(w.count("audio stop"), 1);
}

#[test]
fn the_profile_is_in_the_models_state_and_unmeasured_by_default() {
    let measured = with(small("m"), "concurrency", json!({"max_copies_per_card": 2, "recommended_copies": 2, "scaling": {"1": 1.0, "2": 1.6},
                                                         "measured": {"date": "2026-10-31", "card": "RTX 5070", "method": "bench"}}));
    let w = world("profile", vec![small("u"), measured]);
    let all = w.home.models();
    let rows = w.home.model_states(&all, &w.home.named_cards(&all));
    let row = |id: &str| rows.iter().find(|r| r["id"] == id).unwrap().clone();
    let u = row("u");
    assert_eq!((u["concurrency"]["status"].as_str(), u["recommended_copies"].as_u64(), u["max_copies_per_card"].as_u64(), u["copies_now"].as_u64()), (Some("unmeasured"), Some(1), Some(1), Some(0)));
    assert_eq!(u["coexistence"]["mode"], "shared");
    let m = row("m");
    assert_eq!((m["concurrency"]["status"].as_str(), m["recommended_copies"].as_u64(), m["max_copies_per_card"].as_u64()), (Some("measured"), Some(2), Some(2)));
    assert_eq!(m["concurrency"]["scaling"]["2"], 1.6);
    // the dispatcher's list: system.busy's engines
    let busy = w.home.busy(&all);
    let e = busy["engines"].as_array().unwrap();
    assert!(e.iter().any(|x| x["id"] == "m" && x["recommended_copies"] == 2 && x["status"] == "measured"));
    assert!(e.iter().any(|x| x["id"] == "u" && x["status"] == "unmeasured" && x["copies_now"] == 0));
    drop(w.home.ensure("u").unwrap());
    std::thread::sleep(Duration::from_millis(200));
    let rows = w.home.model_states(&all, &w.home.named_cards(&all));
    assert_eq!(rows.iter().find(|r| r["id"] == "u").unwrap()["copies_now"], 1);
}

#[test]
fn a_title_is_shown_with_the_job_and_never_matched_on() {
    let w = world("title", vec![big("a")]);
    let ask = |extra: Value| {
        let mut b = json!({"model": "a", "input": "hello", "wait": false, "held": true});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        w.home.submit("audio.speak", &b).unwrap()
    };
    // a title comes back on the answer, the status, the list and system.busy's open jobs; it is not part of the body
    let a = ask(json!({"label": "L1", "reentrant_id": "r1", "title": "  Blackbird - take 2 of 3  "}));
    assert_eq!(a["title"], "Blackbird - take 2 of 3");
    assert_eq!(a["label"], "L1");
    let id = a["id"].as_str().unwrap().to_string();
    assert!(w.home.jobs.get(&id).unwrap()["body"].get("title").is_none());
    assert_eq!(w.home.job_status("audio", &json!({"label": "L1"})).unwrap()["title"], "Blackbird - take 2 of 3");
    let listed = w.home.job_list("audio", &json!({})).unwrap();
    let queued = listed["queued"].as_array().unwrap();
    assert!(queued.iter().any(|j| j["label"] == "L1" && j["title"] == "Blackbird - take 2 of 3"), "{listed}");
    assert!(w.home.jobs_open().iter().any(|j| j["label"] == "L1" && j["title"] == "Blackbird - take 2 of 3"));
    // without one the job is as before: no title anywhere
    let b = ask(json!({"label": "L2"}));
    assert!(b.get("title").is_none(), "{b}");
    assert!(w.home.job_status("audio", &json!({"label": "L2"})).unwrap().get("title").is_none());
    // a blank one is none; a long one is cut to 120 characters
    assert!(ask(json!({"label": "L3", "title": "   "})).get("title").is_none());
    let long = ask(json!({"label": "L4", "title": "é".repeat(200)}));
    assert_eq!(long["title"].as_str().unwrap().chars().count(), 120);
    // a title names nothing: the label and the reentrant_id find the job, the title finds none; a new title on a
    // reentered request neither makes a second job nor changes the first
    assert!(w.home.job_status("audio", &json!({"label": "Blackbird - take 2 of 3"})).is_err());
    let again = ask(json!({"label": "L1", "reentrant_id": "r1", "title": "something else"}));
    assert_eq!((again["id"].as_str(), again["reentered"].clone(), again["title"].clone()), (Some(id.as_str()), json!(true), json!("Blackbird - take 2 of 3")));
    let other = ask(json!({"label": "L5", "title": "Blackbird - take 2 of 3"}));
    assert_ne!(other["id"], a["id"]);
    assert_eq!(w.home.job_status("audio", &json!({"label": "L1"})).unwrap()["id"], a["id"]);
}

#[test]
fn a_cards_process_names_the_job_it_is_making() {
    let mut by_port = std::collections::HashMap::new();
    by_port.insert("8101".to_string(), (json!("Blackbird - pass 1"), json!("hash:shots:0:001")));
    let img = json!({"pid": 1, "kind": "image", "port": "8101", "gpus": ["0"]});
    let vid = json!({"pid": 2, "kind": "video", "port": null, "gpus": ["1"]});
    let video = (json!(1), json!("Clip title"), json!("Clip 01/02"));
    let mut p = json!({"pid": 1});
    super::life::tag_job(&mut p, super::life::job_of_proc(&img, &by_port, Some(&video)).as_ref());
    assert_eq!((p["job_title"].clone(), p["job_label"].clone()), (json!("Blackbird - pass 1"), json!("hash:shots:0:001")));
    let mut p = json!({"pid": 2});
    super::life::tag_job(&mut p, super::life::job_of_proc(&vid, &by_port, Some(&video)).as_ref());
    assert_eq!((p["job_title"].clone(), p["job_label"].clone()), (json!("Clip title"), json!("Clip 01/02")));
    // not that card, or no job known: nothing is added
    let other = json!({"pid": 3, "kind": "video", "gpus": ["0"]});
    let mut p = json!({"pid": 3});
    super::life::tag_job(&mut p, super::life::job_of_proc(&other, &by_port, Some(&video)).as_ref());
    assert!(p.get("job_title").is_none() && p.get("job_label").is_none());
}

#[test]
fn a_done_job_whose_file_is_gone_is_not_reentered() {
    // b101a294, 2026-11-05: its result file was removed (another job's failure), and every retry under its reentrant_id
    // was answered "done" with a link that answered 404
    let w = world("gone", vec![big("a")]);
    let out = w.dir.join("audio-out");
    std::fs::create_dir_all(&out).unwrap();
    w.mem.settings.lock().unwrap().insert("NS_AUDIO_OUT".into(), out.to_string_lossy().into_owned());
    let ask = || w.home.submit("audio.speak", &json!({"model": "a", "input": "hello", "wait": false, "held": true, "reentrant_id": "r-gone", "label": "r-gone"})).unwrap();
    let first = ask();
    let id = first["id"].as_str().unwrap().to_string();
    // the job as if it had finished, its answer linking its file
    for j in w.home.jobs.list.lock().unwrap().iter_mut().filter(|j| j["id"] == id.as_str()) {
        j["state"] = json!("done");
        j["result"] = json!({"data": [{"name": "r-gone.wav", "url": "http://127.0.0.1:8000/v1/audio/files/r-gone.wav"}]});
    }
    let status = || w.home.job_status("audio", &json!({"reentrant_id": "r-gone"})).unwrap();
    // the file there: done, and a repeat is that job
    std::fs::write(out.join("r-gone.wav"), b"RIFF").unwrap();
    assert_eq!(status()["state"], "done");
    let again = ask();
    assert_eq!((again["id"].as_str(), again["reentered"].clone()), (Some(id.as_str()), json!(true)));
    // the file gone: the status says failed, retryable, why; a repeat makes the job again under the same id
    std::fs::remove_file(out.join("r-gone.wav")).unwrap();
    let st = status();
    assert_eq!(st["state"], "failed", "{st}");
    assert_eq!(st["error"]["code"], "result_gone", "{st}");
    assert_eq!(st["error"]["retryable"], true, "{st}");
    let made = ask();
    assert_ne!(made["id"].as_str(), Some(id.as_str()), "{made}");
    assert_eq!(made["reentered"], false, "{made}");
    // the status now follows the new job
    assert_eq!(status()["id"], made["id"]);
    // an answer by value (no file linked) is never "gone"
    for j in w.home.jobs.list.lock().unwrap().iter_mut().filter(|j| j["id"] == id.as_str()) {
        j["result"] = json!({"data": [{"b64_json": "AAAA"}]});
    }
    assert!(w.home.result_gone(&w.home.jobs.get(&id).unwrap()).is_none());
}

#[test]
fn a_run_short_of_card_memory_stops_the_idle_worker_and_is_sent_again_else_answers_no_room() {
    use std::sync::atomic::AtomicUsize;
    // an idle audio worker holds the card; the upscaler's run finds it short by more than is free
    let mut a = big("a");
    a["headroom_gib"] = json!(6.5);
    let w = world("run-room", vec![a]);
    drop(w.home.ensure("a").unwrap());
    std::thread::sleep(Duration::from_millis(200));
    let tagged = || Err::<Value, _>((503u16, nextcuda_image::no_room_error(0, 6000, "flashvsr: 1920 x 1080 needs 9.0 GiB more").0));
    let calls = AtomicUsize::new(0);
    let r = w.home.relay_with_room("a", &|| if calls.fetch_add(1, Ordering::Relaxed) == 0 { tagged() } else { Ok(json!({"ok": true})) });
    assert_eq!(r.unwrap()["ok"], true);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(w.count("audio stop"), 1, "{}", w.log());
    // still short after that: 503, the tag off the words, and the code the platform waits on
    let (st, m) = w.home.relay_with_room("a", &tagged).unwrap_err();
    assert_eq!(st, 503);
    assert!(m.starts_with("flashvsr: 1920 x 1080"), "{m}");
    let e = super::api::rpc_error("video.upscale", st, None, &m);
    assert_eq!((e["code"].as_str(), e["retryable"].as_bool()), (Some("no_room"), Some(true)));
    // any other failure passes through untouched
    let other = w.home.relay_with_room("a", &|| Err((400, "scale 9".into()))).unwrap_err();
    assert_eq!(other, (400, "scale 9".to_string()));
}

#[test]
fn a_server_short_of_room_for_its_own_cached_buffers_is_restarted_but_not_for_its_weights() {
    use std::sync::atomic::AtomicUsize;
    // the audio worker holds 7 GiB of a 12 GiB card, 3 GiB of it beyond its weights, and has no work of its own
    let mut a = big("a");
    a["headroom_gib"] = json!(3.0);
    let w = world("self-room", vec![a]);
    drop(w.home.ensure("a").unwrap());
    std::thread::sleep(Duration::from_millis(200));
    // short by less than the non-weight 3 GiB: it is stopped (restarted by the next attempt) and the request sent again
    let tag = |mb| Err::<Value, _>((503u16, nextcuda_image::no_room_error(0, mb, "flashvsr: 1280 x 704 needs 4.5 GiB more").0));
    let calls = AtomicUsize::new(0);
    let r = w.home.relay_with_room("a", &|| if calls.fetch_add(1, Ordering::Relaxed) == 0 { tag(2500) } else { Ok(json!({"ok": true})) });
    assert_eq!(r.unwrap()["ok"], true);
    assert_eq!(w.count("audio stop"), 1, "{}", w.log());
    // short by more than that (its weights would have to go and come back): not stopped for nothing, 503 no_room
    drop(w.home.ensure("a").unwrap());
    std::thread::sleep(Duration::from_millis(200));
    let (st, m) = w.home.relay_with_room("a", &|| tag(3500)).unwrap_err();
    assert_eq!(st, 503);
    assert!(m.starts_with("flashvsr: 1280 x 704"), "{m}");
    assert_eq!(w.count("audio stop"), 1, "{}", w.log());
}

#[test]
fn video_control_depth_needs_a_depth_model_and_is_an_image_job() {
    // a clip in the clips directory (skipped where there is no ffmpeg)
    let mut video = model("ltx2", "video", 20.0);
    video["arch"] = json!("ltx2");
    let mut drawer = model("sdxl", "image", 4.0);
    drawer["arch"] = json!("qwen-image");
    let w = world("control-depth", vec![video, drawer]);
    let clips = w.dir.join("clips");
    std::fs::create_dir_all(&clips).unwrap();
    let made = std::process::Command::new("ffmpeg").args(["-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=24:d=1.2", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(clips.join("take.mp4")).status().is_ok_and(|s| s.success());
    if !made {
        return;
    }
    w.mem.settings.lock().unwrap().insert("NS_VIDEO_OUT".into(), clips.to_string_lossy().into_owned());
    let ask = json!({"file": "take", "control": "depth", "width": 320, "height": 256, "frames": 22, "wait": false});
    // no depth model enabled: refused when submitted, nothing queued
    let (st, m) = w.home.rpc_inner("video.control", &ask).unwrap_err();
    assert_eq!(st, 409, "{m}");
    assert!(m.contains("no depth model is enabled"), "{m}");
    // and system.version does not offer depth control videos (canny and gray it does)
    let has = |f: &str| w.home.rpc_inner("system.version", &json!({})).unwrap()["features"].as_array().unwrap().iter().any(|x| x == f);
    assert!(has("video.control.canny") && !has("video.control.depth"));
    // a model named that does not estimate depth: 400
    let mut named = ask.clone();
    named["model"] = json!("sdxl");
    let (st, m) = w.home.rpc_inner("video.control", &named).unwrap_err();
    assert_eq!(st, 400, "{m}");
    assert!(m.contains("does not estimate depth"), "{m}");
    // the source and settings are checked first, as the studio checks them for canny
    let mut bad = ask.clone();
    bad["width"] = json!(300);
    assert_eq!(w.home.rpc_inner("video.control", &bad).unwrap_err().0, 400);
    let mut gone = ask.clone();
    gone["file"] = json!("nothing-here");
    assert_eq!(w.home.rpc_inner("video.control", &gone).unwrap_err().0, 404);
    // with a depth model: a job of the image queue (wait false answers with it)
    let mut depth = model("depth-anything-v2-small", "image", 1.0);
    depth["arch"] = json!("depth-anything-v2");
    w.mem.models.lock().unwrap().push(depth);
    assert!(has("video.control.depth"), "a depth model enabled: depth offered");
    let job = w.home.rpc_inner("video.control", &ask).unwrap();
    assert_eq!((job["kind"].as_str(), job["method"].as_str()), (Some("image"), Some("video.control")), "{job}");
    assert_eq!(super::jobs::kind_of_method("video.control"), "image");
    let caps = super::life::capabilities(&w.entry("depth-anything-v2-small"));
    assert_eq!((caps.0, caps.1), (vec!["depth"], vec!["video.control"]));
}

/// One request over https to the front door: TLS trusting only `pem` (so `localhost` is checked against its SANs),
/// the request written, the answer read to the connection's end - which must close cleanly (close_notify)
fn https(port: u16, pem: &[u8], req: &[u8]) -> String {
    use rustls::pki_types::pem::PemObject;
    let mut roots = rustls::RootCertStore::empty();
    for c in rustls::pki_types::CertificateDer::pem_slice_iter(pem) {
        roots.add(c.unwrap()).unwrap();
    }
    let cfg = rustls::ClientConfig::builder_with_provider(Arc::new(rustls_graviola::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let conn = rustls::ClientConnection::new(Arc::new(cfg), "localhost".try_into().unwrap()).unwrap();
    let mut s = rustls::StreamOwned::new(conn, std::net::TcpStream::connect(("127.0.0.1", port)).unwrap());
    s.write_all(req).unwrap();
    let mut out = Vec::new();
    s.read_to_end(&mut out).expect("the answer, ended by close_notify");
    String::from_utf8_lossy(&out).into_owned()
}

/// The https port end to end: the certificate made beside serve.json for the configured names, the front door's same
/// routes over TLS (a page route, the certificate, an API call with a large body), and a client that does not trust
/// the certificate refused.
#[test]
fn the_https_port_serves_the_same_routes_with_its_own_certificate() {
    let w = world("tls", vec![]);
    w.mem.settings.lock().unwrap().insert("NS_TLS_SANS".into(), "localhost,127.0.0.1".into());
    let (cert, key) = w.home.tls_files();
    assert_eq!(cert, w.dir.join("tls/cert.pem"));
    crate::tls::ensure_cert(&cert, &key, &["localhost".into(), "127.0.0.1".into()]).unwrap();
    let cfg = crate::tls::server_config(&cert, &key).unwrap();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let h = w.home.clone();
    std::thread::spawn(move || h.serve_tls(l, cfg));
    let pem = std::fs::read(&cert).unwrap();

    let a = https(port, &pem, b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert!(a.starts_with("HTTP/1.1 200") && a.contains("\"ok\""), "{a}");
    let a = https(port, &pem, b"GET /cert.pem HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(a.starts_with("HTTP/1.1 200") && a.ends_with(std::str::from_utf8(&pem).unwrap()), "{a}");
    // a 24 MB body read whole over TLS before the answer (no token: the API's own refusal, in its envelope)
    let body = vec![b'x'; 24 << 20];
    let mut req = format!("POST /rpc/system.version HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
    req.extend_from_slice(&body);
    let a = https(port, &pem, &req);
    assert!(a.contains("\"ok\":false") && a.contains("Bearer"), "{}", &a[..a.len().min(400)]);

    // a client that trusts something else is refused at the handshake
    let d2 = w.dir.join("other");
    crate::tls::ensure_cert(&d2.join("c.pem"), &d2.join("k.pem"), &["localhost".into()]).unwrap();
    let wrong = std::fs::read(d2.join("c.pem")).unwrap();
    let r = std::panic::catch_unwind(|| https(port, &wrong, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    assert!(r.is_err(), "an untrusted certificate is refused");
}

/// A live conversation through the front door (/v1/realtime, docs/api/realtime.md): the model asked for loaded as for
/// any request and the WebSocket spliced to its server - with the token as Authorization or as the sub-protocol, at
/// /open/<id>/v1/realtime, and over https; none without the token or the upgrade; the model in use (busy) while the
/// socket is open; its system.models row says realtime and lockstep
#[test]
fn a_live_conversation_is_spliced_to_the_model_it_names() {
    let mut haru = model("haru-4b", "audio", 2.0);
    haru["speech"] = json!(["realtime", "lockstep"]);
    let mut tts = model("tts", "audio", 2.0);
    tts["speech"] = json!(["voices"]);
    let w = world("realtime", vec![tts, haru]);
    let token = w.home.token.clone();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let h = w.home.clone();
    std::thread::spawn(move || h.serve_plain(l));
    let upgraded = || std::fs::read_to_string(w.dir.join(format!("upgraded-{}", w.audio))).unwrap_or_default();
    // a conversation: the head, then "hello" echoed back upper-cased through the splice
    let talk = |path: &str, auth: &str| -> (String, Option<std::net::TcpStream>) {
        let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        write!(c, "GET {path} HTTP/1.1\r\nHost: box\r\n{auth}Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n").unwrap();
        let mut head = Vec::new();
        let mut b = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            if c.read_exact(&mut b).is_err() {
                break;
            }
            head.push(b[0]);
        }
        let head = String::from_utf8_lossy(&head).into_owned();
        if !head.starts_with("HTTP/1.1 101") {
            let mut rest = String::new();
            let _ = c.read_to_string(&mut rest);
            return (head + &rest, None);
        }
        c.write_all(b"hello").unwrap();
        let mut got = [0u8; 5];
        c.read_exact(&mut got).unwrap();
        assert_eq!(&got, b"HELLO");
        (head, Some(c))
    };
    let bearer = format!("Authorization: Bearer {token}\r\n");

    // the model named: loaded (the backplane's start), then the socket passed on with the query
    let (head, c) = talk("/v1/realtime?model=haru-4b", &bearer);
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    assert_eq!(upgraded(), "GET /v1/realtime?model=haru-4b HTTP/1.1");
    assert!(w.count("audio start haru-4b") >= 1, "{}", w.log());
    // while it is open the model is in use: the lease counts it as work
    assert!(w.home.inflight.lock().unwrap().values().any(|n| *n > 0), "a conversation open is work");
    drop(c);
    let t0 = Instant::now();
    while w.home.inflight.lock().unwrap().values().any(|n| *n > 0) {
        assert!(t0.elapsed() < Duration::from_secs(5), "the lease ends with the socket");
        std::thread::sleep(Duration::from_millis(20));
    }

    // no model named, the token as a browser sends it (a sub-protocol): the full-duplex one, not the TTS
    let (head, _c) = talk("/v1/realtime", &format!("Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.{token}, openai-beta.realtime-v1\r\n"));
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    assert_eq!(upgraded(), "GET /v1/realtime HTTP/1.1");
    // the model's page's own conversation
    let (head, _c) = talk("/open/haru-4b/v1/realtime", "");
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    assert_eq!(upgraded(), "GET /v1/realtime HTTP/1.1");

    // refused: a wrong token; not an upgrade
    let (head, c) = talk("/v1/realtime?model=haru-4b", "Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.wrong\r\n");
    assert!(c.is_none() && head.starts_with("HTTP/1.1 401"), "{head}");
    let mut c = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(c, "GET /v1/realtime HTTP/1.1\r\nHost: box\r\n{bearer}\r\n").unwrap();
    let mut a = String::new();
    c.read_to_string(&mut a).unwrap();
    assert!(a.starts_with("HTTP/1.1 400") && a.contains("WebSocket"), "{a}");

    // its row: a live conversation in lockstep, no method
    let rows = w.home.rpc_inner("system.models", &json!({})).unwrap();
    let rows = rows["models"].as_array().or(rows.as_array()).cloned().unwrap_or_default();
    let row = rows.iter().find(|m| m["id"] == "haru-4b").expect("haru-4b's row");
    assert_eq!((row["capabilities"].clone(), row["methods"].clone(), row["lockstep"].clone()), (json!(["realtime", "lockstep"]), json!([]), json!(true)), "{row}");
    let row = rows.iter().find(|m| m["id"] == "tts").unwrap();
    assert_eq!(row["lockstep"], false);
    // the document lists it as the WebSocket it is
    let req = crate::http::read_request(&b"GET /openapi.yml HTTP/1.1\r\nHost: box\r\n\r\n"[..]).unwrap();
    let doc = w.home.openapi(&req, false);
    let op = &doc["paths"]["/v1/realtime"]["get"];
    assert!(op["responses"]["101"].is_object() && op["responses"].get("200").is_none(), "{op}");
}

/// The same over https (wss://box:8443/v1/realtime): the session pumped so the socket runs both ways at once
#[test]
fn a_live_conversation_over_https_is_spliced_too() {
    let mut haru = model("haru-4b", "audio", 2.0);
    haru["speech"] = json!(["realtime", "lockstep"]);
    let w = world("realtime-tls", vec![haru]);
    let token = w.home.token.clone();
    let (cert, key) = (w.dir.join("tls/cert.pem"), w.dir.join("tls/key.pem"));
    crate::tls::ensure_cert(&cert, &key, &["localhost".into()]).unwrap();
    let cfg = crate::tls::server_config(&cert, &key).unwrap();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let h = w.home.clone();
    std::thread::spawn(move || h.serve_tls(l, cfg));
    use rustls::pki_types::pem::PemObject;
    let mut roots = rustls::RootCertStore::empty();
    for c in rustls::pki_types::CertificateDer::pem_file_iter(&cert).unwrap() {
        roots.add(c.unwrap()).unwrap();
    }
    let ccfg = rustls::ClientConfig::builder_with_provider(Arc::new(rustls_graviola::default_provider()))
        .with_safe_default_protocol_versions().unwrap().with_root_certificates(roots).with_no_client_auth();
    let conn = rustls::ClientConnection::new(Arc::new(ccfg), "localhost".try_into().unwrap()).unwrap();
    let tcp = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut s = rustls::StreamOwned::new(conn, tcp);
    write!(s, "GET /v1/realtime?model=haru-4b HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n").unwrap();
    let mut head = Vec::new();
    let mut b = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        s.read_exact(&mut b).unwrap();
        head.push(b[0]);
    }
    assert!(head.starts_with(b"HTTP/1.1 101"), "{}", String::from_utf8_lossy(&head));
    for (say, back) in [(b"hello", b"HELLO"), (b"again", b"AGAIN")] {
        s.write_all(say).unwrap();
        let mut got = [0u8; 5];
        s.read_exact(&mut got).unwrap();
        assert_eq!(&got, back);
    }
    assert_eq!(std::fs::read_to_string(w.dir.join(format!("upgraded-{}", w.audio))).unwrap(), "GET /v1/realtime?model=haru-4b HTTP/1.1");
}

/// A loaded model says how long it has been loaded and how long since its last request: no request yet once loaded,
/// now while one runs, the end of the last one after; on the model's row, its copy (instances) and the card's line;
/// gone when it unloads
#[test]
fn a_loaded_model_says_since_when_and_since_its_last_request() {
    let w = world("ages", vec![big("a")]);
    let row = |w: &World| {
        let rows = w.home.rpc_inner("system.models", &json!({})).unwrap();
        rows["models"].as_array().unwrap().iter().find(|m| m["id"] == "a").cloned().unwrap()
    };
    assert!(row(&w)["loaded_at"].is_null() && row(&w)["instances"].as_array().unwrap().is_empty(), "not loaded: no ages");
    let t0 = super::now();
    let lease = w.home.ensure("a").unwrap();
    let r = row(&w);
    assert!(r["loaded_at"].as_f64().is_some_and(|t| t >= t0 - 1.0), "{r}");
    assert_eq!((r["idle_s"].as_u64(), r["instances"][0]["busy"].clone(), r["instances"][0]["port"].as_u64()), (Some(0), json!(true), Some(w.audio as u64)), "a request on it: in use now: {r}");
    drop(lease);
    let ended = super::now();
    std::thread::sleep(Duration::from_millis(1100));
    let r = row(&w);
    let last = r["last_request_at"].as_f64().unwrap();
    assert!((last - ended).abs() < 0.5 && r["idle_s"].as_u64().is_some_and(|s| (1..=2).contains(&s)), "the last request's end: {r}");
    assert!(r["loaded_s_ago"].as_u64().is_some_and(|s| s >= 1) && r["unload_in_s"].as_u64().is_some_and(|s| (597..=600).contains(&s)), "{r}");
    assert_eq!(r["instances"][0]["gpu"], 0);
    // the card's line says its copy's clocks; system.state the same row
    let st = w.home.rpc_inner("system.state", &json!({})).unwrap();
    let v = st["cards"][0]["vouched"].as_array().unwrap().iter().find(|v| v["model"] == "a").cloned().unwrap();
    assert_eq!((v["loaded_at"].clone(), v["last_request_at"].clone()), (r["loaded_at"].clone(), r["last_request_at"].clone()), "{v}");
    assert!(st["models"].as_array().unwrap().iter().any(|m| m["id"] == "a" && m["instances"][0]["idle_s"].is_number()));
    // system.busy's slot too
    let busy = w.home.rpc_inner("system.busy", &json!({})).unwrap();
    assert!(busy["slots"].as_array().unwrap().iter().any(|s| s["model"] == "a" && s["loaded_at"] == r["loaded_at"]), "{busy}");
    // a restart of the front door: the clocks come back from ages.json
    let again = super::ages::Ages::open(Some(w.home.state_file.with_file_name("ages.json")));
    assert_eq!(again.get(&super::ages::port_key(w.audio)).map(|a| a.last_request_at.is_some()), Some(true));
    // unloaded: the clock goes
    std::fs::remove_file(w.dir.join(format!("model-{}", w.audio))).unwrap();
    std::thread::sleep(Duration::from_millis(150));
    let r = row(&w);
    assert!(r["loaded_at"].is_null() && w.home.ages.get(&super::ages::port_key(w.audio)).is_none(), "{r}");
}
