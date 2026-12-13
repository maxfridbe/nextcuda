use super::*;
use nextcuda_gguf::writer::Writer;
use nextcuda_gguf::Value;

const LAYERS: usize = 6;
const EXPERTS: usize = 24;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// A model file of small experts: layer 0 dense, the last layer's matrices of another size, nothing aligned to a page
fn model(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("ergo-store-{}-{name}.gguf", std::process::id()));
    let mut t = vec![("blk.0.x".to_string(), GType::F32, vec![9u64])];
    for l in 1..LAYERS {
        let cols = if l == LAYERS - 1 { 768 } else { 512 };
        t.push((format!("blk.{l}.ffn_down_exps.weight"), GType::Q8_0, vec![EXPERTS as u64, 96, cols]));
        t.push((format!("blk.{l}.pad"), GType::F32, vec![(l * 24) as u64]));
        t.push((format!("blk.{l}.ffn_up_exps.weight"), GType::Q8_0, vec![EXPERTS as u64, 64, cols]));
    }
    let meta = [("general.architecture", Value::Str("ergo".into())), ("ergo.block_count", Value::U(LAYERS as u64))];
    let mut w = Writer::create(&p, &meta, &t).unwrap();
    let mut r = Rng(0x1234_5678_9abc_def1);
    for (_, ty, shape) in &t {
        let n = ty.bytes(shape.iter().product()).unwrap() as usize;
        w.data(&(0..n).map(|_| r.below(256) as u8).collect::<Vec<_>>()).unwrap();
    }
    w.finish().unwrap();
    p
}

fn truth(f: &Gguf) -> Vec<Vec<(Vec<u8>, Vec<u8>)>> {
    (0..LAYERS)
        .map(|l| {
            let (Some(u), Some(d)) = (f.tensor(&format!("blk.{l}.ffn_up_exps.weight")), f.tensor(&format!("blk.{l}.ffn_down_exps.weight"))) else { return Vec::new() };
            let (u, d) = (f.read(u).unwrap(), f.read(d).unwrap());
            u.chunks(u.len() / EXPERTS).zip(d.chunks(d.len() / EXPERTS)).map(|(a, b)| (a.to_vec(), b.to_vec())).collect()
        })
        .collect()
}

fn same(p: Place, want: &(Vec<u8>, Vec<u8>)) -> bool {
    let (Place::Ram { up, down } | Place::Vram { up, down }) = p;
    [(up, &want.0), (down, &want.1)].into_iter().all(|(p, w)| {
        // SAFETY: the detached GPU's memory is the host's; the guard holds the expert.
        (unsafe { std::slice::from_raw_parts(p, w.len()) }) == &w[..]
    })
}

/// RAM for about `n` experts
fn small(n: usize) -> Plan {
    Plan { ram_bytes: n as u64 * 110_000, keep_free: 0, share: 1.0, readers: 6, piece: 12 << 10, ..Plan::default() }
}

#[test]
fn bytes_are_the_files_under_concurrent_passes() {
    let p = model("bytes");
    let f = Gguf::open(&p).unwrap();
    let want = truth(&f);
    let gpu = Gpu::detached("test");
    for k in 0..2 {
        let plan = Plan { vram_bytes: 500_000, ..small(75) };
        let s = Store::open(&f, &gpu, plan, &mut |_| {}).unwrap();
        std::thread::scope(|sc| {
            for t in 0..3 {
                let (s, want) = (&s, &want);
                sc.spawn(move || {
                    let mut r = Rng(77 + t as u64 * 1000 + k);
                    for round in 0..400 {
                        let l = 1 + r.below(LAYERS - 1);
                        let ids: Vec<usize> = (0..6).map(|_| r.below(EXPERTS)).collect();
                        let ahead: Vec<usize> = (0..4).map(|_| r.below(EXPERTS)).collect();
                        let mut g = s.ensure(l, &ids).unwrap();
                        s.prefetch(1 + l % (LAYERS - 1), &ahead, 9.0).unwrap();
                        let mut seen = Vec::new();
                        while let Some((x, at)) = g.next().unwrap() {
                            assert!(same(at, &want[l][x]), "layer {l} expert {x} round {round}");
                            seen.push(x);
                        }
                        seen.sort_unstable();
                        let mut d = ids.clone();
                        d.sort_unstable();
                        d.dedup();
                        assert_eq!(seen, d);
                        // one crosses to the card, sometimes not all of it: then nobody may ever see it there
                        seen.retain(|x| matches!(g.place(*x).unwrap(), Place::Ram { .. }));
                        if let Some(&x) = g.hottest(&seen).unwrap().first() {
                            if let Some((up, down)) = g.keep(x).unwrap() {
                                let (u, d) = &want[l][x];
                                let whole = round % 4 != 0;
                                // SAFETY: the place is this guard's alone, and has room for the layer's matrices.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(u.as_ptr(), up, if whole { u.len() } else { 9 });
                                    std::ptr::copy_nonoverlapping(d.as_ptr(), down, if whole { d.len() } else { 9 });
                                }
                                if whole {
                                    g.kept(x).unwrap();
                                }
                            }
                        }
                        if round % 7 == 0 {
                            s.forget_early();
                        }
                        // still there after the others' passes
                        for &x in &ids {
                            assert!(same(g.place(x).unwrap(), &want[l][x]), "held: layer {l} expert {x}");
                        }
                        s.count(l, &d).unwrap();
                    }
                });
            }
        });
        let st = s.stats();
        assert!(st.missed > 100 && st.ram > 100 && st.vram > 100 && st.kept > 100 && st.early_used > 0, "{st:?}");
        let c = s.lock();
        assert!(c.slots.iter().all(|s| s.pins == 0) && c.hot.iter().all(|h| h.pins == 0));
        assert!((0..c.hot_at.len()).all(|i| c.hot_at[i] == NONE || c.hot[c.hot_at[i] as usize].owner == i as u32));
    }
    std::fs::remove_file(p).unwrap();
}

#[test]
fn a_whole_layer_at_once_and_too_little_ram() {
    let p = model("layer");
    let f = Gguf::open(&p).unwrap();
    let want = truth(&f);
    let gpu = Gpu::detached("test");
    let s = Store::open(&f, &gpu, small(130), &mut |_| {}).unwrap();
    let all: Vec<usize> = (0..EXPERTS).collect();
    for l in 1..LAYERS {
        let g = s.ensure(l, &all).unwrap();
        assert!(all.iter().all(|&x| same(g.place(x).unwrap(), &want[l][x])));
    }
    assert!(s.ensure(0, &[0]).is_err() && s.ensure(1, &[EXPERTS]).is_err());
    drop(s);
    assert!(Store::open(&f, &gpu, small(8), &mut |_| {}).is_err());
    std::fs::remove_file(p).unwrap();
}

#[test]
fn a_held_fill_delays_no_pass() {
    let p = model("hold");
    let f = Gguf::open(&p).unwrap();
    let gpu = Gpu::detached("test");
    let want = truth(&f);
    let s = Store::open(&f, &gpu, small(75), &mut |_| {}).unwrap();
    s.hold_fill(true);
    for (l, w) in want.iter().enumerate().skip(1) {
        let ids: Vec<usize> = (0..EXPERTS).step_by(3).collect();
        let mut g = s.ensure(l, &ids).unwrap();
        while let Some((e, p)) = g.next().unwrap() {
            assert!(same(p, &w[e]));
        }
    }
    s.hold_fill(false);
    while s.filling() > 0 {
        std::thread::yield_now();
    }
    drop(s);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn vram_keeps_the_hotter_expert() {
    let p = model("hot");
    let f = Gguf::open(&p).unwrap();
    let want = truth(&f);
    let gpu = Gpu::detached("test");
    // two places, with the first experts of layers 1 and 2 in them
    let s = Store::open(&f, &gpu, Plan { vram_bytes: 200_000, ..small(75) }, &mut |_| {}).unwrap();
    assert_eq!(s.lock().hot.len(), 2);
    let cross = |l: usize, x: usize| {
        let mut g = s.ensure(l, &[x]).unwrap();
        g.place(x).unwrap();
        let Some((up, down)) = g.keep(x).unwrap() else { return false };
        // SAFETY: as above.
        unsafe {
            std::ptr::copy_nonoverlapping(want[l][x].0.as_ptr(), up, want[l][x].0.len());
            std::ptr::copy_nonoverlapping(want[l][x].1.as_ptr(), down, want[l][x].1.len());
        }
        g.kept(x).unwrap();
        // not to be found there before the guard is gone
        assert!(s.tier(l, x) == Tier::Ram);
        true
    };
    (0..9).for_each(|_| [1, 2].into_iter().for_each(|l| s.count(l, &[0]).unwrap()));
    s.count(3, &[5]).unwrap();
    assert!(!cross(3, 5));
    (0..30).for_each(|_| s.count(3, &[5]).unwrap());
    (0..30).for_each(|_| s.count(1, &[7]).unwrap());
    assert!(cross(3, 5));
    assert!(s.tier(3, 5) == Tier::Vram && s.tier(1, 0) != Tier::Vram);
    assert!(same(s.ensure(3, &[5]).unwrap().place(5).unwrap(), &want[3][5]));
    // the last layer's matrices are too big for a place
    (0..90).for_each(|_| s.count(LAYERS - 1, &[5]).unwrap());
    assert!(!cross(LAYERS - 1, 5));
    drop(s);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn a_prompt_takes_from_the_layers_behind_it() {
    let p = model("prompt");
    let f = Gguf::open(&p).unwrap();
    let gpu = Gpu::detached("test");
    let s = Store::open(&f, &gpu, small(75), &mut |_| {}).unwrap();
    while s.filling() > 0 {
        std::thread::yield_now();
    }
    // layers 1 to 4 share slots; layer 3's are the coldest, layer 1's in use
    for _ in 0..50 {
        for l in [1, 2, 4] {
            s.count(l, &(0..EXPERTS).collect::<Vec<_>>()).unwrap();
        }
    }
    let cold = |c: &Cache, prompt| s.layer_of[c.slots[s.victim(c, 2, f64::INFINITY, prompt).unwrap()].owner as usize];
    let c = s.lock();
    assert_eq!(cold(&c, false), 3);
    assert!(cold(&c, true) <= 2);
    drop(c);
    drop(s);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn the_wanted_stay_and_the_profile_returns() {
    let p = model("profile");
    let f = Gguf::open(&p).unwrap();
    let gpu = Gpu::detached("test");
    let prof = p.with_extension("profile");
    {
        let s = Store::open(&f, &gpu, small(75), &mut |_| {}).unwrap();
        let mut r = Rng(5);
        for _ in 0..300 {
            for l in 1..LAYERS {
                // experts 20..24 always, two others at random
                let ids = [20, 21, 22, 23, r.below(20), r.below(20)];
                drop(s.ensure(l, &ids).unwrap());
                s.count(l, &ids).unwrap();
            }
        }
        assert!((1..LAYERS).all(|l| (20..24).all(|x| s.tier(l, x) == Tier::Ram)));
        let st = s.stats();
        assert!(st.missed as f64 / ((st.ram + st.missed) as f64) < 0.3, "{st:?}");
        s.save_profile(&prof).unwrap();
    }
    let plan = Plan { profile: Some(prof.clone()), vram_bytes: 20 * 110_000, ..small(75) };
    let s = Store::open(&f, &gpu, plan, &mut |_| {}).unwrap();
    assert!((1..LAYERS).all(|l| (20..24).all(|x| s.tier(l, x) != Tier::File)));
    assert!((20..24).all(|x| s.tier(1, x) == Tier::Vram));
    drop(s);
    // another file's profile is not taken
    std::fs::write(&prof, "nextcuda ergo routing 1\n0\n5\n").unwrap();
    let mut said = String::new();
    Store::open(&f, &gpu, Plan { profile: Some(prof.clone()), ..small(75) }, &mut |x| said += &x).unwrap();
    assert!(said.contains("another model file"), "{said}");
    std::fs::remove_file(prof).unwrap();
    std::fs::remove_file(p).unwrap();
}

#[test]
fn a_file_cut_short_is_an_error_not_a_hang() {
    let p = model("cut");
    let f = Gguf::open(&p).unwrap();
    let gpu = Gpu::detached("test");
    let t = f.tensor(&format!("blk.{}.ffn_up_exps.weight", LAYERS - 1)).unwrap();
    std::fs::OpenOptions::new().write(true).open(&p).unwrap().set_len(t.offset + t.bytes / 2).unwrap();
    let s = Store::open(&f, &gpu, small(130), &mut |_| {}).unwrap();
    let ids: Vec<usize> = (0..EXPERTS).collect();
    let g = s.ensure(LAYERS - 1, &ids).unwrap();
    assert!(g.place(0).is_ok() && g.place(EXPERTS - 1).is_err());
    drop(g);
    // and again: the failed slot is read anew
    assert!(s.ensure(LAYERS - 1, &[EXPERTS - 1]).unwrap().place(EXPERTS - 1).is_err());
    std::fs::remove_file(p).unwrap();
}

#[test]
fn heat_halves() {
    let mut h = heat::Heat::new(Policy { half_life: 10.0, prior: 4.0 }, vec![0, 0, 1], &[0.0, 0.5, 0.0]);
    h.token(0, 0, 2, [0].into_iter());
    let one = h.of(0);
    assert!((h.of(1) / one - 2.0).abs() < 1e-9);
    for _ in 0..10_000 {
        h.token(0, 0, 2, std::iter::empty());
    }
    h.token(0, 0, 2, [1].into_iter());
    for _ in 0..10 {
        h.token(0, 0, 2, std::iter::empty());
    }
    assert!(h.of(0) < 1e-9 && (h.of(1) / one - 2.5).abs() < 1e-6);
    // used by every token: once a token, as far as the prior allows
    for _ in 0..1000 {
        h.token(1, 2, 1, [2].into_iter());
    }
    assert!(h.of(2) > 0.7 && h.of(2) < 1.0);
}

#[test]
fn a_cache_cut_short_by_a_stall_grows_back() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    static LOOKS: AtomicUsize = AtomicUsize::new(0);
    static UNTIL: AtomicUsize = AtomicUsize::new(usize::MAX);
    fn stalled(_: u64) -> Option<String> {
        (LOOKS.fetch_add(1, SeqCst) >= UNTIL.load(SeqCst)).then(|| "a stall".into())
    }
    let p = model("grow");
    let f = Gguf::open(&p).unwrap();
    let want = truth(&f);
    let gpu = Gpu::detached("test");
    let plan = || Plan { strain: stalled, patience: std::time::Duration::ZERO, slab: 400_000, ..small(120) };
    let (_, all) = Store::open(&f, &gpu, plan(), &mut |_| {}).unwrap().slots();
    let looks = LOOKS.swap(0, SeqCst);
    // the stall starts before the last two slabs
    UNTIL.store(looks - 2, SeqCst);
    let s = Store::open(&f, &gpu, plan(), &mut |_| {}).unwrap();
    let (have, of) = s.slots();
    assert!(have < all && of == all, "{have} of {of}, {all} when calm");
    let check = || {
        for l in 1..LAYERS {
            let ids: Vec<usize> = (0..24).collect();
            let mut g = s.ensure(l, &ids).unwrap();
            while let Some((x, p)) = g.next().unwrap() {
                assert!(same(p, &want[l][x]), "layer {l}, expert {x}");
            }
        }
    };
    check();
    assert_eq!(s.slots().0, have);
    // it passes: the rest comes while passes go on, and holds the file's bytes
    UNTIL.store(usize::MAX, SeqCst);
    let t = std::time::Instant::now();
    while s.filling() > 0 {
        assert!(t.elapsed().as_secs() < 30, "{:?}", s.slots());
        check();
    }
    assert_eq!(s.slots(), (all, all));
    check();
    // and a store goes away while its grower still waits
    drop(s);
    LOOKS.store(0, SeqCst);
    UNTIL.store(looks - 2, SeqCst);
    let s = Store::open(&f, &gpu, plan(), &mut |_| {}).unwrap();
    assert!(s.filling() > 0);
    drop(s);
    std::fs::remove_file(p).unwrap();
}
