//! NS_MG_PROF=1: where a step's time goes, reported after a run (`Engine::report`).
//! - The host's phases of a decode step (the drafter's block, the tree's planning, the pass, the acceptance, the
//!   compaction), wall time, the GPU waited for where a phase reads its results.
//! - With NS_PROFILE=gpu as well: each pass's calls by kind, from stamps on the GPU's stream. An interval runs from a
//!   call's stamp to the next call's, so a gap where the GPU waited for the host's next launch counts to the call
//!   before it. The stamps cost a little themselves (a launch-bound stretch reads slower than it runs unstamped).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;

pub(crate) struct Prof {
    pub on: bool,
    pub gpu: bool,
    st: Mutex<St>,
}

#[derive(Default)]
struct St {
    marks: Vec<(i64, &'static str)>,
    /// the product's label while a quantize interrupts it
    cur: &'static str,
    kind: &'static str,
    rows: usize,
    /// (pass kind, rows) -> passes, total ns, ns by call kind
    gpu: BTreeMap<(&'static str, usize), (u64, f64, BTreeMap<&'static str, f64>)>,
    /// host phase -> count, seconds
    host: BTreeMap<&'static str, (u64, f64)>,
}

impl Prof {
    pub fn new() -> Prof {
        let on = std::env::var("NS_MG_PROF").is_ok_and(|v| v == "1");
        let gpu = on && std::env::var("NS_PROFILE").is_ok_and(|v| v == "gpu");
        Prof { on, gpu, st: Mutex::new(St::default()) }
    }

    fn stamp(raw: *mut c_void) -> Option<i64> {
        let a = nextcuda_core::api().ok()?;
        let mut t = 0i64;
        // SAFETY: an event on this GPU's stream.
        (unsafe { (a.stamp)(raw, &mut t) } == 0).then_some(t)
    }

    /// A pass of `rows` begins (kind: "target", "draft")
    pub fn begin(&self, kind: &'static str, rows: usize) {
        if !self.gpu {
            return;
        }
        let mut s = self.st.lock().unwrap();
        s.marks.clear();
        s.kind = kind;
        s.rows = rows;
        s.cur = "";
    }

    /// The calls queued from here are `what`'s
    pub fn mark(&self, raw: *mut c_void, what: &'static str) {
        if !self.gpu {
            return;
        }
        if let Some(t) = Self::stamp(raw) {
            let mut s = self.st.lock().unwrap();
            s.marks.push((t, what));
            if what != "quant" {
                s.cur = what;
            }
        }
    }

    /// After a quantize: the product's label again
    pub fn resume(&self, raw: *mut c_void) {
        if !self.gpu {
            return;
        }
        let cur = self.st.lock().unwrap().cur;
        if !cur.is_empty() {
            self.mark(raw, cur);
        }
    }

    /// The pass's last call queued: its intervals read (waits for the GPU) and added up
    pub fn end(&self, raw: *mut c_void) {
        if !self.gpu {
            return;
        }
        let Some(t1) = Self::stamp(raw) else { return };
        let Ok(a) = nextcuda_core::api() else { return };
        let mut s = self.st.lock().unwrap();
        s.marks.push((t1, "end"));
        let marks = std::mem::take(&mut s.marks);
        let key = (s.kind, s.rows);
        let e = s.gpu.entry(key).or_default();
        e.0 += 1;
        for w in marks.windows(2) {
            let mut ns = 0f64;
            // SAFETY: two stamps of this GPU's stream.
            if unsafe { (a.elapsed)(raw, w[0].0, w[1].0, &mut ns) } == 0 {
                e.1 += ns;
                *e.2.entry(w[0].1).or_default() += ns;
            }
        }
    }

    /// A host phase took `secs`
    pub fn host(&self, what: &'static str, secs: f64) {
        if !self.on {
            return;
        }
        let mut s = self.st.lock().unwrap();
        let e = s.host.entry(what).or_default();
        e.0 += 1;
        e.1 += secs;
    }

    pub fn report(&self) -> Vec<String> {
        if !self.on {
            return Vec::new();
        }
        let s = self.st.lock().unwrap();
        let mut out = Vec::new();
        if !s.host.is_empty() {
            out.push("[museglimmer prof] host phases (count, mean ms, total s):".to_string());
            for (k, (n, t)) in &s.host {
                out.push(format!("  {k:<14} {n:>6} {:>9.3} {:>8.2}", t * 1e3 / (*n).max(1) as f64, t));
            }
        }
        for ((kind, rows), (n, tot, by)) in &s.gpu {
            let mean = tot / (*n).max(1) as f64 / 1e6;
            out.push(format!("[museglimmer prof] {kind} passes of {rows} rows: {n}, {mean:.3} ms a pass on the GPU; by call (ms a pass, share):"));
            let mut v: Vec<(&&str, &f64)> = by.iter().collect();
            v.sort_by(|a, b| b.1.total_cmp(a.1));
            for (k, t) in v {
                out.push(format!("  {k:<14} {:>8.3} {:>5.1}%", t / (*n).max(1) as f64 / 1e6, 100.0 * t / tot.max(1.0)));
            }
        }
        out
    }
}
