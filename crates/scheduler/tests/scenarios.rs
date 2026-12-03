//! The scheduler's scenario suite: scripted timelines of requests, pins, holds, evictions, copies and exclusivity against
//! the fake host on its fake clock. Every scenario is a plain-language name. Run it after porting the scheduler to
//! another box with its own `FakeHost`-like harness (README.md: the checklist).

use std::collections::BTreeMap;
use std::time::Duration;

use backplane_scheduler::eta::{self, JobView};
use backplane_scheduler::fake::FakeHost;
use backplane_scheduler::history::{History, MemStorage};
use backplane_scheduler::host::Host;
use backplane_scheduler::place::{ensure, place, room_for_video, PlaceReq, VideoReq};
use backplane_scheduler::profile::Profile;
use backplane_scheduler::room::ModelInfo;
use backplane_scheduler::rsvp::{self, wait_untag};
use serde_json::{json, Value};

const CARD: u64 = 12288;

/// No split model's other cards
static NONE: BTreeMap<usize, u64> = BTreeMap::new();

fn profile(v: Value) -> Profile {
    Profile::from_card(&v).unwrap()
}

fn plain() -> Profile {
    Profile::default()
}

fn exclusive() -> Profile {
    profile(json!({"coexistence": {"mode": "exclusive", "exclusive_reason": "fills the card"}}))
}

/// One card, `slots` audio servers
fn box1(slots: usize) -> FakeHost {
    FakeHost::new(&[CARD], &[("audio", slots)])
}

/// The request for model `m` that needs `mb` on each of its cards
fn req<'a>(m: &'a ModelInfo, needs: &'a BTreeMap<usize, u64>) -> PlaceReq<'a> {
    PlaceReq { model: m, job: None, need_mb: needs, rest_mb: &NONE, asked_mb: 0, asked_rest_mb: 0 }
}

fn needs(m: &ModelInfo, mb: u64) -> BTreeMap<usize, u64> {
    m.gpus.iter().map(|g| (*g, mb)).collect()
}

fn ask(host: &FakeHost, m: &ModelInfo, mb: u64, wait_s: u64) -> Result<(usize, u16), (u16, String)> {
    let n = needs(m, mb);
    ensure(host, &req(m, &n), Duration::from_secs(wait_s), None, &json!({}))
}

#[test]
fn s01_a_cold_request_starts_the_model_on_its_card() {
    let h = box1(1);
    let a = h.add("a", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    assert_eq!(h.log(), vec!["start audio a slot 0 gpu 0"]);
    assert_eq!(h.loaded("audio"), vec![Some("a".to_string())]);
}

#[test]
fn s02_a_loaded_idle_model_is_used_without_starting_anything() {
    let h = box1(1);
    let a = h.add("a", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    ask(&h, &a, 7000, 90).unwrap();
    assert_eq!(h.count("start"), 1);
}

#[test]
fn s03_an_idle_unpinned_holder_is_stopped_for_the_room() {
    let h = box1(2);
    let a = h.add("a", "audio", 7000, &[0], plain());
    let b = h.add("b", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    ask(&h, &b, 7000, 90).unwrap();
    assert_eq!(h.count("stop audio slot 0"), 1);
    assert_eq!(h.loaded("audio"), vec![None, Some("b".to_string())]);
}

#[test]
fn s04_a_busy_holder_is_waited_for_on_the_clock_and_then_stopped() {
    let h = box1(2);
    let a = h.add("a", "audio", 7000, &[0], plain());
    let b = h.add("b", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    h.busy("a", 20.0, 0);
    let t0 = h.now();
    ask(&h, &b, 7000, 300).unwrap();
    assert!(h.now() - t0 >= 20.0, "it waited for a's 20 s of work: {}", h.now() - t0);
    assert_eq!(h.loaded("audio").into_iter().flatten().collect::<Vec<_>>(), vec!["b".to_string()]);
}

#[test]
fn s05_a_pinned_model_is_never_evicted_and_the_no_room_answer_names_the_pin() {
    let h = box1(2);
    let a = h.add("a", "audio", 7000, &[0], plain());
    let b = h.add("b", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    h.pin("a", true);
    let (st, why) = ask(&h, &b, 7000, 12).unwrap_err();
    assert_eq!(st, 503);
    assert!(why.contains("pinned: a") && why.contains("needs ~"), "{why}");
    assert_eq!(h.count("stop"), 0);
}

#[test]
fn s06_unpinning_makes_it_evictable_but_stops_nothing_by_itself() {
    let h = box1(2);
    let a = h.add("a", "audio", 7000, &[0], plain());
    let b = h.add("b", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    h.pin("a", true);
    assert!(ask(&h, &b, 7000, 6).is_err());
    h.pin("a", false);
    assert_eq!(h.count("stop"), 0, "unpin unloads nothing");
    ask(&h, &b, 7000, 90).unwrap();
    assert_eq!(h.count("stop"), 1);
}

#[test]
fn s07_a_hold_blocks_eviction_until_it_runs_out_on_the_clock() {
    let h = box1(2);
    let a = h.add("a", "audio", 7000, &[0], plain());
    let b = h.add("b", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    h.hold_after("a", 60.0);
    let (_, why) = ask(&h, &b, 7000, 20).unwrap_err();
    assert!(why.contains("held by rsvp_s: a"), "{why}");
    assert_eq!(h.count("stop"), 0);
    h.advance(61.0);
    ask(&h, &b, 7000, 90).unwrap();
    assert_eq!(h.count("stop"), 1);
}

#[test]
fn s08_a_hold_is_clamped_by_the_cap_never_shortened_and_zero_releases() {
    let h = box1(1);
    let a = h.add("a", "audio", 2000, &[0], plain());
    ask(&h, &a, 2000, 90).unwrap();
    // the caller asks a week; the server's cap is an hour
    let g = rsvp::granted(Some(604800.0), rsvp::cap_of(Some("3600".into()))).unwrap();
    assert_eq!(g, 3600.0);
    h.hold_after("a", g);
    h.hold_after("a", 10.0);
    assert!((h.held_s("a") - 3600.0).abs() < 1.0, "a later, shorter ask does not shorten it");
    // zero while held: the hold stands; once it has run out, zero releases
    h.hold_after("a", 0.0);
    assert!(h.held_s("a") > 3500.0);
    h.advance(3601.0);
    assert_eq!(h.held_s("a"), 0.0);
}

#[test]
fn s09_extra_copies_start_only_up_to_the_recommended_count_when_requests_wait() {
    let h = box1(3);
    let s = h.add("s", "audio", 2000, &[0], profile(json!({"concurrency": {"max_copies_per_card": 3, "recommended_copies": 2}})));
    ask(&h, &s, 2000, 90).unwrap();
    assert_eq!(h.count("start"), 1);
    // the first copy has work: a second starts on the same card
    h.busy("s", 600.0, 1);
    ask(&h, &s, 2000, 90).unwrap();
    assert_eq!(h.count("start"), 2);
    // both have work: the recommended 2 are there, a third is not started (it queues on one of them)
    h.busy("s", 600.0, 1);
    ask(&h, &s, 2000, 90).unwrap();
    assert_eq!(h.count("start"), 2, "{:?}", h.log());
}

#[test]
fn s10_by_default_there_is_one_copy_a_card_and_the_next_goes_to_the_other_card() {
    let h = FakeHost::new(&[CARD, CARD], &[("audio", 3)]);
    let s = h.add("s", "audio", 2000, &[0, 1], plain());
    ask(&h, &s, 2000, 90).unwrap();
    h.busy("s", 600.0, 1);
    ask(&h, &s, 2000, 90).unwrap();
    assert_eq!(h.log().last().unwrap(), "start audio s slot 1 gpu 1");
    h.busy("s", 600.0, 1);
    ask(&h, &s, 2000, 90).unwrap();
    assert_eq!(h.count("start"), 2, "one a card: no third copy");
}

#[test]
fn s10b_a_second_copy_goes_to_the_other_card_while_the_first_shows_on_none_yet() {
    // 2026-11-04: the first Qwen-Image 2.1 server had no process on a card yet (weights in host memory) when the second
    // request came; the second copy went to the same card and pictures failed for memory
    let h = FakeHost::new(&[CARD, CARD], &[("image", 2)]);
    let q = h.add("q", "image", 2000, &[0, 1], plain());
    h.start_unseen(true);
    ask(&h, &q, 2000, 90).unwrap();
    h.busy("q", 600.0, 1);
    ask(&h, &q, 2000, 90).unwrap();
    assert_eq!(h.log().last().unwrap(), "start image q slot 1 gpu 1", "{:?}", h.log());
}

#[test]
fn s11_an_exclusive_model_gets_its_card_to_itself_even_where_the_memory_would_fit() {
    let h = box1(2);
    let a = h.add("a", "audio", 2000, &[0], plain());
    let x = h.add("x", "audio", 2000, &[0], exclusive());
    ask(&h, &a, 2000, 90).unwrap();
    ask(&h, &x, 2000, 90).unwrap();
    assert_eq!(h.count("stop audio slot 0"), 1);
    assert_eq!(h.loaded("audio"), vec![None, Some("x".to_string())]);
}

#[test]
fn s12_nothing_else_starts_beside_a_loaded_exclusive_model_and_the_answer_names_it() {
    let h = box1(2);
    let a = h.add("a", "audio", 2000, &[0], plain());
    let x = h.add("x", "audio", 2000, &[0], exclusive());
    ask(&h, &x, 2000, 90).unwrap();
    h.pin("x", true);
    let (_, why) = ask(&h, &a, 2000, 10).unwrap_err();
    assert!(why.contains("exclusive: x") && why.contains("pinned: x"), "{why}");
    assert_eq!(h.count("start"), 1);
    // unpinned and idle, x is an idle holder like any: it goes for a
    h.pin("x", false);
    ask(&h, &a, 2000, 90).unwrap();
    assert_eq!(h.loaded("audio").iter().flatten().collect::<Vec<_>>(), vec!["a"]);
}

#[test]
fn s13_shared_with_limits_who_may_be_a_resident() {
    let h = box1(2);
    let a = h.add("a", "audio", 2000, &[0], profile(json!({"coexistence": {"shared_with": ["kind:image"]}})));
    let b = h.add("b", "audio", 2000, &[0], plain());
    ask(&h, &a, 2000, 90).unwrap();
    h.pin("a", true);
    assert!(ask(&h, &b, 2000, 10).is_err(), "b is not on a's list and a is pinned");
    h.pin("a", false);
    ask(&h, &b, 2000, 90).unwrap();
    assert_eq!(h.count("stop"), 1);
}

#[test]
fn s14_a_disabled_model_is_never_placed() {
    let h = box1(1);
    let a = h.add("a", "audio", 2000, &[0], plain());
    h.disable("a");
    let a = ModelInfo { enabled: false, ..a };
    let n = needs(&a, 2000);
    assert_eq!(place(&h, &req(&a, &n)).unwrap_err().0, 409);
    assert_eq!(h.log().len(), 0);
}

#[test]
fn s15_a_cancel_ends_a_jobs_wait() {
    let h = box1(2);
    let a = h.add("a", "audio", 7000, &[0], plain());
    let b = h.add("b", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    h.pin("a", true);
    h.cancel("job-1");
    let n = needs(&b, 7000);
    let r = PlaceReq { model: &b, job: Some("job-1"), need_mb: &n, rest_mb: &NONE, asked_mb: 0, asked_rest_mb: 0 };
    let e = ensure(&h, &r, Duration::from_secs(1800), None, &json!({})).unwrap_err();
    assert_eq!(e.0, 499);
}

#[test]
fn s16_an_idle_chat_model_is_unloaded_for_room_and_a_pinned_one_is_not() {
    let h = FakeHost::new(&[CARD], &[("audio", 1)]);
    let a = h.add("a", "audio", 7000, &[0], plain());
    h.chat("qwen", 6000, 0, true);
    // 12288 - 300 - 6000 = 5988 free < 8536: the idle chat model goes
    ask(&h, &a, 7000, 90).unwrap();
    assert_eq!(h.count("unload chat qwen"), 1);
    let h = FakeHost::new(&[CARD], &[("audio", 1)]);
    let a = h.add("a", "audio", 7000, &[0], plain());
    h.chat("qwen", 6000, 0, true);
    h.pin("qwen", true);
    assert!(ask(&h, &a, 7000, 10).is_err());
    assert_eq!(h.count("unload chat"), 0);
}

#[test]
fn s17_a_request_declined_by_its_wait_leaves_no_side_effects() {
    let h = box1(1);
    let a = h.add("a", "audio", 2000, &[0], plain());
    let hist = History::open(Box::new(MemStorage::default()));
    hist.record_work("audio.speak", &json!({"model": "a"}), "a", 60.0, 5.0, "ok");
    let e = hist.eta("audio.speak", "a", &json!({"model": "a"}), false, Some(0.0));
    assert_eq!(e["wait_s"], 60.0);
    let (_, msg) = eta::check_wait(&e, 10.0).unwrap_err();
    let (fields, _) = wait_untag(&msg).unwrap();
    assert_eq!(fields["eta"]["basis"], "shape");
    assert!(h.log().is_empty(), "nothing started, stopped or queued");
    assert!(eta::check_wait(&e, 120.0).is_ok());
    assert!(!eta::would_accept(&e, Some(10.0)) && eta::would_accept(&e, Some(120.0)));
    let _ = a;
}

#[test]
fn s18_an_unknown_eta_is_enforced_by_the_clock_and_starts_nothing() {
    let h = box1(2);
    let a = h.add("a", "audio", 7000, &[0], plain());
    let b = h.add("b", "audio", 7000, &[0], plain());
    ask(&h, &a, 7000, 90).unwrap();
    h.pin("a", true);
    let n = needs(&b, 7000);
    let e = ensure(&h, &req(&b, &n), Duration::from_secs(1800), Some(8.0), &json!({"wait_s": null})).unwrap_err();
    let (f, _) = wait_untag(&e.1).expect("wait_too_long");
    assert!(f["waited_s"].as_f64().unwrap() >= 8.0);
    assert_eq!(h.count("start"), 1);
    assert_eq!(h.count("stop"), 0);
}

#[test]
fn s19_a_hot_model_always_starts_at_once_whatever_the_wait_limit() {
    let h = box1(1);
    let a = h.add("a", "audio", 2000, &[0], plain());
    ask(&h, &a, 2000, 90).unwrap();
    let n = needs(&a, 2000);
    let t0 = h.now();
    ensure(&h, &req(&a, &n), Duration::from_secs(90), Some(0.0), &json!({"wait_s": 0.0})).unwrap();
    assert_eq!(h.now(), t0);
    assert_eq!(h.count("start"), 1);
}

#[test]
fn s20_a_queued_job_whose_eta_grows_past_its_limit_is_withdrawn_and_one_within_it_stays() {
    let hist = History::open(Box::new(MemStorage::default()));
    hist.record_work("audio.speak", &json!({"model": "a"}), "a", 0.0, 30.0, "ok");
    let job = |id: &str, state: &str, order: f64, started: Option<f64>| JobView {
        id: id.into(), kind: "audio".into(), method: "audio.speak".into(), model: "a".into(), body: json!({"model": "a"}), state: state.into(), started, order };
    // the queue moved: now three jobs ahead of the last, 30 s each, on one server
    let jobs = vec![job("r", "running", 1.0, Some(100.0)), job("q1", "queued", 2.0, None), job("q2", "queued", 3.0, None), job("q3", "queued", 4.0, None)];
    let ahead = eta::ahead_s(&hist, 100.0, &jobs, "audio", Some("q3"), 1);
    assert_eq!(ahead, Some(90.0), "the running one's full 30 plus two queued");
    let e = hist.eta("audio.speak", "a", &json!({"model": "a"}), false, ahead);
    // (a never started cold: no spin-up samples; the wait is the work ahead alone only when the model needs no start)
    let hot_e = hist.eta("audio.speak", "a", &json!({"model": "a"}), true, ahead);
    assert_eq!(hot_e["wait_s"], 0.0);
    assert!(e["wait_s"].is_null(), "no spin-up history: unknown, never invented");
    let mut known = e.clone();
    known["wait_s"] = json!(120.0);
    assert!(eta::late(&known, 100.0, 10.0), "10 s gone + 120 s ahead is past 100");
    assert!(!eta::late(&known, 600.0, 10.0));
}

#[test]
fn s21_the_history_keeps_the_last_hundred_and_survives_a_restart() {
    let st = MemStorage::default();
    let hist = History::open(Box::new(st.clone()));
    for i in 0..130 {
        hist.record_work("audio.speak", &json!({"model": "a"}), "a", 0.0, i as f64, "ok");
    }
    let again = History::open(Box::new(st));
    let e = again.eta("audio.speak", "a", &json!({"model": "a"}), true, Some(0.0));
    assert_eq!(e["samples"], 100);
    assert_eq!(e["run_s"], 80.0, "the median of runs 30..129");
}

#[test]
fn s22_the_eta_falls_back_from_the_shape_to_the_model_to_none_and_failures_feed_no_run_time() {
    let hist = History::open(Box::new(MemStorage::default()));
    let p = json!({"model": "m", "input": "x".repeat(300)});
    assert_eq!(hist.eta("audio.speak", "m", &p, true, Some(0.0))["basis"], "none");
    hist.record_work("audio.speak", &json!({"model": "m", "input": "x".repeat(900)}), "m", 0.0, 9.0, "ok");
    let e = hist.eta("audio.speak", "m", &p, true, Some(0.0));
    assert_eq!((e["basis"].as_str(), e["run_s"].as_f64()), (Some("model"), Some(9.0)));
    hist.record_work("audio.speak", &p, "m", 0.0, 500.0, "failed");
    assert_eq!(hist.eta("audio.speak", "m", &p, true, Some(0.0))["basis"], "model", "a failed run is no run time");
    hist.record_work("audio.speak", &p, "m", 0.0, 4.0, "ok");
    let e = hist.eta("audio.speak", "m", &p, true, Some(0.0));
    assert_eq!((e["basis"].as_str(), e["run_s"].as_f64()), (Some("shape"), Some(4.0)));
}

/// A box with one card, two idle picture servers on it (338 MiB each) and a video model
fn video_box() -> (FakeHost, ModelInfo) {
    let h = FakeHost::new(&[CARD], &[("image", 2)]);
    let q1 = h.add("q1", "image", 338, &[0], plain());
    let q2 = h.add("q2", "image", 338, &[0], plain());
    ask(&h, &q1, 338, 90).unwrap();
    ask(&h, &q2, 338, 90).unwrap();
    let v = h.add("v", "video", 0, &[0], plain());
    (h, v)
}

fn clip(h: &FakeHost, v: &ModelInfo, mb: u64) -> Result<Option<usize>, (u16, String)> {
    let n = needs(v, mb);
    room_for_video(h, &VideoReq { model: v, gpu: None, need_mb: &n })
}

#[test]
fn s23_idle_picture_servers_are_stopped_before_a_clip_starts_on_their_card() {
    // 2026-11-04: a clip was accepted on a card with room on paper (11.3 GiB free, 8.5 GiB wanted), two idle Qwen-Image
    // servers stayed on it, and the clip failed 45 s in for 927 MiB it could have had
    let (h, v) = video_box();
    assert_eq!(clip(&h, &v, 7000), Ok(Some(0)));
    assert_eq!(h.count("stop image"), 2, "{:?}", h.log());
    assert_eq!(h.loaded("image"), vec![None, None]);
}

#[test]
fn s24_a_busy_or_pinned_server_is_left_and_a_clip_that_could_fit_later_is_not_refused() {
    let (h, v) = video_box();
    h.busy("q1", 600.0, 1);
    h.pin("q2", true);
    assert_eq!(clip(&h, &v, 7000), Ok(None));
    assert_eq!(h.count("stop"), 0);
    // 11312 free: 10000 + 1536 fits only with the busy server gone, which it will be: waited for, not refused
    assert_eq!(clip(&h, &v, 10000), Ok(None));
    assert_eq!(h.count("stop"), 0);
}

#[test]
fn s25_a_clip_that_cannot_fit_even_with_every_server_gone_is_refused_at_once() {
    let (h, v) = video_box();
    let (code, msg) = clip(&h, &v, 11000).unwrap_err();
    assert_eq!(code, 409);
    assert!(msg.contains("will not fit"), "{msg}");
    assert_eq!(h.count("stop"), 0, "nothing is stopped for a clip that cannot run");
    // a pinned server counts against it: 12288 - 300 - 338 (pinned) = 11650 free once the other goes; 11200 + 1536 does not fit
    let (h, v) = video_box();
    h.pin("q1", true);
    assert_eq!(clip(&h, &v, 11000).unwrap_err().0, 409);
    // no estimate: nothing is refused for size, idle servers still go
    let n = BTreeMap::new();
    assert_eq!(room_for_video(&h, &VideoReq { model: &v, gpu: None, need_mb: &n }), Ok(Some(0)));
}

/// brainiac-nvidia on 2026-11-11: the 5070 (card 0) with Breeze TTS idle on it, the 3060 (card 1) with ACE-Step rendering a
/// song, two audio servers, and MiniMax Music 3 int8 - split: its language model on the card it is started on, its flow
/// stage on the other. Planned for 10179 MiB vouched (+ the margin) first and 7372 (7.2 GiB) on the other card.
fn the_eleventh() -> (FakeHost, ModelInfo, BTreeMap<usize, u64>, BTreeMap<usize, u64>) {
    let h = FakeHost::new(&[12227, CARD], &[("audio", 2)]);
    let breeze = h.add("breeze-tts-2", "audio", 5900, &[0], plain());
    let ace = h.add("acestep-1.5", "audio", 10854, &[1], plain());
    ask(&h, &breeze, 5900, 90).unwrap();
    ask(&h, &ace, 10000, 90).unwrap();
    h.busy("acestep-1.5", 600.0, 0);
    let mm = h.add_split("minimax-music3-int8", "audio", 7000, 6963, &[0, 1]);
    (h, mm, BTreeMap::from([(0, 10179), (1, 10179)]), BTreeMap::from([(0, 7372), (1, 7372)]))
}

fn split_req<'a>(m: &'a ModelInfo, need: &'a BTreeMap<usize, u64>, rest: &'a BTreeMap<usize, u64>) -> PlaceReq<'a> {
    PlaceReq { model: m, job: None, need_mb: need, rest_mb: rest, asked_mb: 0, asked_rest_mb: 0 }
}

#[test]
fn s26_a_split_model_waits_for_the_song_on_its_other_card_and_starts_nothing_meanwhile() {
    // the song's server pinned (it cannot be made to go): card 0 would have the room with Breeze stopped, but the flow
    // stage's card is held - not yet, nothing stopped, nothing started (on the box: Breeze stopped, then 36 starts that
    // died on the 3060), and a request's wait ends in no_room (503, retryable) with nothing stopped
    let (h, mm, need, rest) = the_eleventh();
    h.pin("acestep-1.5", true);
    match place(&h, &split_req(&mm, &need, &rest)).unwrap() {
        backplane_scheduler::place::Outcome::NotYet(why) => assert!(why.contains("each other"), "{why}"),
        o => panic!("{o:?}"),
    }
    assert_eq!(ensure(&h, &split_req(&mm, &need, &rest), Duration::from_secs(90), None, &json!({})).unwrap_err().0, 503);
    assert_eq!(h.count("stop"), 0, "{:?}", h.log());
    assert_eq!(h.count("minimax"), 0, "{:?}", h.log());
    // not pinned: the song is waited for (the kind's busy server on its card goes after its requests), then the idle
    // ones go and it loads, the first time
    let (h, mm, need, rest) = the_eleventh();
    let t0 = h.now();
    ensure(&h, &split_req(&mm, &need, &rest), Duration::from_secs(1800), None, &json!({})).unwrap();
    assert!(h.now() - t0 >= 600.0, "it waited for the song");
    assert_eq!(h.count("refused"), 0, "{:?}", h.log());
    assert_eq!(h.count("start audio minimax-music3-int8"), 1, "{:?}", h.log());
    assert!(h.loaded("audio").contains(&Some("minimax-music3-int8".to_string())));
}

#[test]
fn s27_a_split_model_loads_at_once_when_both_cards_have_the_room() {
    let h = FakeHost::new(&[12227, CARD], &[("audio", 2)]);
    let mm = h.add_split("mm", "audio", 7000, 6963, &[0, 1]);
    let (need, rest) = (BTreeMap::from([(0, 10179), (1, 10179)]), BTreeMap::from([(0, 7372), (1, 7372)]));
    ensure(&h, &split_req(&mm, &need, &rest), Duration::from_secs(90), None, &json!({})).unwrap();
    assert_eq!(h.log(), vec!["start audio mm slot 0 gpu 0"]);
    // and an idle model of another kind's card on its other card goes for it (the plan covers every card it takes)
    let h = FakeHost::new(&[12227, CARD], &[("audio", 1), ("image", 1)]);
    let mm = h.add_split("mm", "audio", 7000, 6963, &[0, 1]);
    let q = h.add("q", "image", 9000, &[1], plain());
    ask(&h, &q, 9000, 90).unwrap();
    ensure(&h, &split_req(&mm, &need, &rest), Duration::from_secs(90), None, &json!({})).unwrap();
    assert_eq!(h.count("stop image slot 0"), 1, "{:?}", h.log());
    assert_eq!(h.count("refused"), 0, "{:?}", h.log());
}

#[test]
fn s28_a_start_refused_for_memory_the_snapshot_did_not_show_waits_and_loads_after() {
    let h = box1(1);
    let a = h.add("a", "audio", 7000, &[0], plain());
    // another program took 6 GiB a moment ago; the sample does not show it yet, and it lets go 20 s on
    h.hide(0, 6000, 20.0);
    ask(&h, &a, 7000, 90).unwrap();
    // (the fake learns nothing from a refusal, so it tries again every 3 s until the memory is back; the box's host raises
    // its plan by the ask and waits without starting)
    assert!(h.count("refused audio a") >= 1, "{:?}", h.log());
    assert_eq!(h.count("refused audio a"), h.count("learn a gpu 0"), "{:?}", h.log());
    assert_eq!(h.loaded("audio"), vec![Some("a".to_string())]);
    // longer than the wait: no_room (503, retryable), never the start's failure
    let h = box1(1);
    let a = h.add("a", "audio", 7000, &[0], plain());
    h.hide(0, 6000, 600.0);
    assert_eq!(ask(&h, &a, 7000, 30).unwrap_err().0, 503);
}

#[test]
fn s29_a_refusal_on_a_split_models_other_card_is_learned_for_that_card() {
    let h = FakeHost::new(&[12227, CARD], &[("audio", 1)]);
    let mm = h.add_split("mm", "audio", 7000, 6963, &[0, 1]);
    h.hide(1, 8000, 10.0);
    let (need, rest) = (BTreeMap::from([(0, 7000), (1, 7000)]), BTreeMap::from([(0, 7000), (1, 7000)]));
    ensure(&h, &split_req(&mm, &need, &rest), Duration::from_secs(90), None, &json!({})).unwrap();
    assert!(h.count("learn mm gpu 1 (rest)") >= 1, "{:?}", h.log());
    assert_eq!(h.count("learn mm gpu 0"), 0, "the first card was not short: {:?}", h.log());
}

#[test]
fn s30_a_model_bigger_than_its_card_is_still_a_failure_at_once() {
    let h = box1(1);
    let a = h.add("a", "audio", 20000, &[0], plain());
    // vouched too low: planned, started, refused for more than the card holds - waiting would never help
    let (code, msg) = ask(&h, &a, 4000, 1800).unwrap_err();
    assert_eq!(code, 502, "{msg}");
    assert_eq!(h.count("refused"), 1);
}

#[test]
fn s31_an_idle_copy_on_a_card_another_job_saturates_gets_a_copy_on_the_idle_card() {
    // hardac1, 2026-11-13 (nextsycl cd4da5c): YuE2 stayed loaded on card 0 from an earlier song; a FlashVSR upscale took
    // card 0's compute, and the next song shared it (no progress for 15 minutes) while card 1 sat idle
    let h = FakeHost::new(&[CARD, CARD], &[("audio", 2), ("image", 1)]);
    let y = h.add("yue", "audio", 4000, &[0, 1], plain());
    let v = h.add("flashvsr", "image", 4000, &[0], plain());
    ask(&h, &y, 4000, 90).unwrap();
    assert_eq!(h.log(), vec!["start audio yue slot 0 gpu 0"]);
    ask(&h, &v, 4000, 90).unwrap();
    // card 0 quiet: the song reuses its idle copy there
    ask(&h, &y, 4000, 90).unwrap();
    assert_eq!(h.count("start"), 2, "{:?}", h.log());
    // the upscale busy on card 0: the next song starts a copy on card 1 instead of sharing card 0
    h.busy("flashvsr", 3600.0, 1);
    let (_, port) = ask(&h, &y, 4000, 90).unwrap();
    assert_eq!(h.log().last().unwrap(), "start audio yue slot 1 gpu 1", "{:?}", h.log());
    // and the one after goes to that copy (no third start; the card 0 copy waits out its idle time)
    let (_, again) = ask(&h, &y, 4000, 90).unwrap();
    assert_eq!((h.count("start audio"), again), (2, port), "{:?}", h.log());
}

#[test]
fn s32_a_saturated_card_still_serves_when_the_model_has_no_other_card() {
    // the same, but the model may use card 0 alone: it shares the busy card (no copy possible), as before
    let h = FakeHost::new(&[CARD, CARD], &[("audio", 2), ("image", 1)]);
    let y = h.add("yue", "audio", 4000, &[0], plain());
    let v = h.add("flashvsr", "image", 4000, &[0], plain());
    ask(&h, &y, 4000, 90).unwrap();
    ask(&h, &v, 4000, 90).unwrap();
    h.busy("flashvsr", 3600.0, 1);
    ask(&h, &y, 4000, 90).unwrap();
    assert_eq!(h.count("start audio"), 1, "{:?}", h.log());
}

#[test]
fn s33_a_saturated_card_still_serves_when_the_models_other_card_is_saturated_too() {
    // the copy on card 1 would only move the song beside other work: no quiet card, so it shares card 0 as before
    let h = FakeHost::new(&[CARD, CARD], &[("audio", 2), ("image", 2)]);
    let y = h.add("yue", "audio", 4000, &[0, 1], plain());
    let v = h.add("flashvsr", "image", 4000, &[0], plain());
    let p = h.add("pic", "image", 4000, &[1], plain());
    ask(&h, &y, 4000, 90).unwrap();
    ask(&h, &v, 4000, 90).unwrap();
    ask(&h, &p, 4000, 90).unwrap();
    h.busy("flashvsr", 3600.0, 1);
    h.busy("pic", 3600.0, 1);
    ask(&h, &y, 4000, 90).unwrap();
    assert_eq!(h.count("start audio"), 1, "{:?}", h.log());
}

#[test]
fn s34_a_saturated_card_still_serves_when_the_quiet_card_has_no_room_for_a_copy() {
    // card 1 is quiet but a pinned model fills it: no copy fits there, so the song shares card 0 and nothing is stopped
    let h = FakeHost::new(&[CARD, CARD], &[("audio", 2), ("image", 2)]);
    let y = h.add("yue", "audio", 4000, &[0, 1], plain());
    let v = h.add("flashvsr", "image", 4000, &[0], plain());
    let big = h.add("big", "image", 9000, &[1], plain());
    ask(&h, &y, 4000, 90).unwrap();
    ask(&h, &v, 4000, 90).unwrap();
    ask(&h, &big, 9000, 90).unwrap();
    h.pin("big", true);
    h.busy("flashvsr", 3600.0, 1);
    ask(&h, &y, 4000, 90).unwrap();
    assert_eq!((h.count("start audio"), h.count("stop")), (1, 0), "{:?}", h.log());
}

#[test]
fn s90_a_gpu_run_on_every_card_refuses_a_cold_request_and_spares_a_loaded_one() {
    let h = FakeHost::new(&[CARD, CARD], &[("audio", 2)]);
    let a = h.add("a", "audio", 7000, &[0, 1], plain());
    let b = h.add("b", "audio", 3000, &[0, 1], plain());
    ask(&h, &a, 7000, 90).unwrap();
    h.gpu_run(None, 600.0);
    // what is loaded still answers
    ask(&h, &a, 7000, 90).unwrap();
    // a request for a model not loaded is refused at once, retryable (503), naming the run
    let e = ask(&h, &b, 3000, 90).unwrap_err();
    assert_eq!(e.0, 503);
    assert!(e.1.starts_with("cards taken"), "{}", e.1);
    assert_eq!(h.count("start audio b"), 0);
}

#[test]
fn s91_a_gpu_run_on_one_card_sends_the_load_to_the_other() {
    let h = FakeHost::new(&[CARD, CARD], &[("audio", 2)]);
    let a = h.add("a", "audio", 7000, &[0, 1], plain());
    h.gpu_run(Some(&[0]), 600.0);
    ask(&h, &a, 7000, 90).unwrap();
    assert_eq!(h.log(), vec!["start audio a slot 0 gpu 1"]);
    // a model only allowed on the taken card is refused
    let c = h.add("c", "audio", 2000, &[0], plain());
    assert!(ask(&h, &c, 2000, 90).unwrap_err().1.starts_with("cards taken"));
}

#[test]
fn s92_a_job_waits_for_the_gpu_run_then_loads() {
    let h = box1(1);
    let a = h.add("a", "audio", 7000, &[0], plain());
    h.gpu_run(None, 30.0);
    let n = needs(&a, 7000);
    let r = PlaceReq { model: &a, job: Some("j1"), need_mb: &n, rest_mb: &NONE, asked_mb: 0, asked_rest_mb: 0 };
    ensure(&h, &r, Duration::from_secs(90), None, &json!({})).unwrap();
    assert!(h.notes().iter().any(|(st, _)| st == "j1:cards_taken"), "{:?}", h.notes());
    assert_eq!(h.log(), vec!["start audio a slot 0 gpu 0"]);
}
