//! The safe layer over `libnextcuda-<kind>.so` (kernels/ns: CUDA behind nextsycl's ns.h ABI): GPUs, device and pinned
//! host buffers that free themselves, copies with their sizes checked. Everything the kernels run on comes from here.
//!
//! Without the library (the phase 1 python engine needs no kernels of ours) the GPUs are read with `nvidia-smi` and a
//! `DevBuf` is plain host memory with the same methods: the contracts and the glue behave as they did, and nothing in
//! them needs to know which GPU runtime is behind an engine.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::{c_char, c_void};
use std::process::Command;
use std::sync::{Arc, OnceLock};

pub mod options;

pub use nextcuda_sys::variant;
pub use nextcuda_sys::Api;
pub use nextcuda_sys::Silo;
pub use nextcuda_sys::sync_env;
pub use options::{At, EngineOption};

#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<&str> for Error {
    fn from(s: &str) -> Error {
        Error(s.into())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
static KIND: OnceLock<&'static str> = OnceLock::new();

/// The kind whose kernel library this process uses ("image", "llm", "video", "audio"; `libnextcuda-<kind>.so`), set
/// before the first GPU call - a process runs one kind. The default is "image". False when it was chosen already.
pub fn use_kind(kind: &'static str) -> bool {
    KIND.set(kind).is_ok() && API.get().is_none()
}

/// The kernel library, loaded once: the kind's (`use_kind`), or `NEXTCUDA_LIB`. None when there is none.
fn lib() -> Option<&'static Api> {
    API.get_or_init(|| Api::load(KIND.get().copied().unwrap_or("image"))).as_ref().ok()
}

/// The kernel library, or why it did not load
pub fn api() -> Result<&'static Api> {
    API.get_or_init(|| Api::load(KIND.get().copied().unwrap_or("image"))).as_ref().map_err(|e| Error(e.clone()))
}

/// A model's silo (`kernels/<kind>/<arch>/silo/`: its tuned kernels, `dist/silo/libnextcuda-<arch>.so`, one library
/// for every card), opened on the first ask and kept: None when there is none (or NS_SILO=0) - the engine then uses the
/// shared kernels. With a variant every GPU of the process matches (`silo/variants/<name>`: a box of one kind of card),
/// that variant's ops over it; an engine that binds per GPU takes each GPU's with `silo_for`.
pub fn silo(arch: &str) -> Result<Option<&'static nextcuda_sys::Silo>> {
    silo_over(arch, None)
}

/// The silo for GPU `gpu` (its index): the variant that GPU matches over the default silo
/// (`silo/variants/<name>/variant.yml`'s rule; NS_SILO_VARIANT=<name> forces one, `none` none), else the default silo;
/// resolved once and kept, so an engine binds each GPU's ops at load and calls them without a lookup
pub fn silo_for(arch: &str, gpu: usize) -> Result<Option<&'static nextcuda_sys::Silo>> {
    silo_over(arch, Some(gpu))
}

/// The default silo of `arch`, opened once
fn base_silo(arch: &str) -> Result<Option<&'static nextcuda_sys::Silo>> {
    static SILOS: std::sync::Mutex<Vec<(String, Option<&'static nextcuda_sys::Silo>)>> = std::sync::Mutex::new(Vec::new());
    let mut m = SILOS.lock().unwrap();
    if let Some((_, s)) = m.iter().find(|(a, _)| a == arch) {
        return Ok(*s);
    }
    let s = api()?.silo(arch).map_err(Error)?.map(|s| &*Box::leak(Box::new(s)));
    m.push((arch.to_string(), s));
    Ok(s)
}

/// The variants built of `arch`'s silo (`Api::silo_variants`), listed once and kept
fn variants_of(arch: &str) -> Result<Vec<variant::VariantFile>> {
    type Variants = Vec<(String, std::result::Result<Vec<variant::VariantFile>, String>)>;
    static VARIANTS: std::sync::Mutex<Variants> = std::sync::Mutex::new(Vec::new());
    let a = api()?;
    let mut m = VARIANTS.lock().unwrap();
    if !m.iter().any(|(x, _)| x == arch) {
        m.push((arch.to_string(), a.silo_variants(&a.silo_name(arch))));
    }
    m.iter().find(|(x, _)| x == arch).map(|(_, v)| v.clone()).unwrap_or_else(|| Ok(Vec::new())).map_err(Error)
}

/// The variant of `arch`'s silo for `gpus` (every one of them must match it; empty: every GPU of the process), or
/// the forced one (NS_SILO_VARIANT): None with no silo (or NS_SILO=0), `none`, or no variant matching. Two matching
/// say so once (`variant::ambiguity`); the first by name is taken.
fn chosen_variant(arch: &str, gpus: &[usize]) -> Result<Option<(variant::VariantFile, Vec<variant::DeviceInfo>)>> {
    static WARNED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    if base_silo(arch)?.is_none() {
        return Ok(None);
    }
    let force = std::env::var("NS_SILO_VARIANT").ok().filter(|v| !v.trim().is_empty());
    if force.as_deref() == Some("none") {
        return Ok(None);
    }
    let variants = variants_of(arch)?;
    if variants.is_empty() && force.is_none() {
        return Ok(None);
    }
    let a = api()?;
    let gpus: Vec<usize> = if gpus.is_empty() { self::gpus()?.into_iter().map(|g| g.0).collect() } else { gpus.to_vec() };
    let devices: Vec<variant::DeviceInfo> = gpus.iter().map(|g| a.device_info(*g).map_err(Error)).collect::<Result<_>>()?;
    if let Some(w) = variant::ambiguity(&variants, &devices, force.as_deref()) {
        let mut said = WARNED.lock().unwrap();
        let key = format!("{arch} {gpus:?}");
        if !said.contains(&key) {
            eprintln!("silo {arch}: {w}");
            said.push(key);
        }
    }
    let v = variant::choose(&variants, &devices, force.as_deref()).map_err(Error)?.cloned();
    Ok(v.map(|v| (v, devices)))
}

/// The silo of `arch` for GPU `gpu`, or every GPU of the process (`silo`, `silo_for`): a variant all of them match,
/// else the default
fn silo_over(arch: &str, gpu: Option<usize>) -> Result<Option<&'static nextcuda_sys::Silo>> {
    static OVER: std::sync::Mutex<Vec<(String, String, &'static nextcuda_sys::Silo)>> = std::sync::Mutex::new(Vec::new());
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Some(base) = base_silo(arch)? else { return Ok(None) };
    let gpus: Vec<usize> = gpu.into_iter().collect();
    let Some((v, devices)) = chosen_variant(arch, &gpus)? else { return Ok(Some(base)) };
    let s = {
        let mut m = OVER.lock().unwrap();
        match m.iter().find(|(x, n, _)| x == arch && *n == v.name) {
            Some((_, _, s)) => *s,
            None => {
                let s: &'static nextcuda_sys::Silo = Box::leak(Box::new(api()?.with_variant(base, &v).map_err(Error)?));
                m.push((arch.to_string(), v.name.clone(), s));
                s
            }
        }
    };
    let on: Vec<String> = devices.iter().map(|d| format!("GPU {} ({})", d.index, d.name)).collect();
    let said = format!("{arch} {} {}", on.join(","), v.name);
    let mut sd = SAID.lock().unwrap();
    if !sd.contains(&said) {
        eprintln!("silo {arch}: variant {} on {} - {} ({})", v.name, on.join(", "), v.manifest.description, v.path.display());
        sd.push(said);
    }
    Ok(Some(s))
}

/// A silo variant's settings for an engine about to load (CONTRIBUTING rule 5, `options::variant_settings`): the
/// variant of the first of `archs` with a silo (an arch as it is, or without its punctuation), chosen for `gpus` (every one must match it, as `silo(arch)` asks of
/// every GPU of the process; empty: every GPU of the process), its `settings` checked against the engine's options
/// `declared`. The variant's name and the assignments (variable, value, option name) - the caller sets those the
/// environment (or the load's settings) does not have, so a model card, `--opt` and the user's own environment win.
/// None: no silo, no variant applying, or one without settings. Err: a setting the engine does not take.
pub fn variant_settings(archs: &[&str], gpus: &[usize], declared: &[EngineOption]) -> Result<Option<(String, Vec<options::Setting>)>> {
    // only once the command has opened its kind's library (a GPU open): never choose the library, nor touch the GPUs
    // before the variables an engine's kernels read when they open are set
    if API.get().is_none() {
        return Ok(None);
    }
    let a = api()?;
    // a registry architecture's silo: its name as it is, or without its punctuation (moss-image: kernels/image/mossimage)
    let names: Vec<String> = archs.iter().flat_map(|x| [x.to_string(), x.chars().filter(|c| c.is_ascii_alphanumeric()).collect()]).collect();
    for arch in &names {
        // an architecture's other names have no silo file: never asked to open one (NS_SILO_REQUIRED would refuse it)
        if !a.has_silo(&a.silo_name(arch)) || base_silo(arch)?.is_none() {
            continue;
        }
        let Some((v, _)) = chosen_variant(arch, gpus)? else { return Ok(None) };
        if v.manifest.settings.is_empty() {
            return Ok(None);
        }
        let set = options::variant_settings(&v.manifest.settings, declared, &v.name).map_err(Error)?;
        return Ok(Some((v.name, set)));
    }
    Ok(None)
}

/// `variant_settings` applied to this process's environment: each variable the environment does not have set, and a
/// line each for the load's log - what was set, and what was not because something above the variant gave it
pub fn apply_variant_settings(archs: &[&str], gpus: &[usize], declared: &[EngineOption]) -> Result<Vec<String>> {
    let Some((name, set)) = variant_settings(archs, gpus, declared)? else { return Ok(Vec::new()) };
    let mut log = Vec::new();
    for (var, v, opt) in set {
        match std::env::var(&var) {
            Ok(given) => log.push(format!("silo variant {name}: {opt}={v} not applied - {var}={given} is given (a model card, --opt or the environment)")),
            Err(_) => {
                log.push(format!("silo variant {name}: {opt}={v} ({var})"));
                std::env::set_var(&var, &v);
            }
        }
    }
    Ok(log)
}

/// `variant_settings` into a load's settings (an image, video, audio or 3D engine's `LoadOptions::settings`, by
/// variable): each the settings and the environment do not have; the log lines as `apply_variant_settings`'s
pub fn variant_settings_into(archs: &[&str], gpus: &[usize], declared: &[EngineOption], settings: &mut std::collections::BTreeMap<String, String>) -> Result<Vec<String>> {
    let Some((name, set)) = variant_settings(archs, gpus, declared)? else { return Ok(Vec::new()) };
    let mut log = Vec::new();
    for (var, v, opt) in set {
        match settings.get(&var).cloned().or_else(|| std::env::var(&var).ok()) {
            Some(given) => log.push(format!("silo variant {name}: {opt}={v} not applied - {var}={given} is given (a model card, --opt or the environment)")),
            None => {
                log.push(format!("silo variant {name}: {opt}={v} ({var})"));
                settings.insert(var, v);
            }
        }
    }
    Ok(log)
}

/// The words of a card-memory refusal: `no_room[gpu=G,short_mb=N]: ...` (the contract's `no_room_error` and `untag_no_room`
/// make and read it; the front door answers 503 no_room, stops idle workers on that card and tries once more)
pub fn no_room_message(gpu: usize, short_mb: u64, msg: &str) -> String {
    format!("no_room[gpu={gpu},short_mb={short_mb}]: {msg}")
}

/// Whether a driver message says the card is out of memory: CUDA's, cuBLAS's (its workspace), or a kernel's own
/// scratch that "did not fit in memory" (the shared kernels' words for it)
pub fn is_oom_message(msg: &str) -> bool {
    msg.contains("out of memory") || msg.contains("device allocation of") || msg.contains("did not fit in memory") || msg.contains("CUBLAS_STATUS_ALLOC_FAILED")
}

/// An allocation of `len` bytes on `gpu` that failed with `msg`: tagged no_room (the card and the MiB it lacks, at least
/// the allocation's size) when the card is out of memory, else the plain message
fn alloc_error(gpu: &Gpu, len: usize, msg: String) -> Error {
    if is_oom_message(&msg) {
        Error(no_room_message(gpu.index, (len as u64 >> 20) + 1, &msg))
    } else {
        Error(msg)
    }
}

fn check(api: &Api, rc: i32, what: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error(format!("{what}: {}", api.error())))
    }
}

/// One row of `nvidia-smi`: (index, name, pci bus id, total MiB, free MiB)
type Row = (usize, String, String, u64, u64);

fn smi() -> Result<Vec<Row>> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=index,name,pci.bus_id,memory.total,memory.free", "--format=csv,noheader,nounits"])
        .output()
        .map_err(|e| Error(format!("listing the GPUs: nvidia-smi: {e}")))?;
    if !out.status.success() {
        return Err(Error(format!("listing the GPUs: nvidia-smi: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    let mut rows = Vec::new();
    for l in String::from_utf8_lossy(&out.stdout).lines() {
        let f: Vec<&str> = l.split(',').map(str::trim).collect();
        if f.len() < 5 {
            continue;
        }
        let n = |s: &str| s.parse::<u64>().unwrap_or(0);
        // nvidia-smi writes the bus id as 00000000:01:00.0; sysfs wants 0000:01:00.0
        let pci = f[2].to_lowercase();
        let pci = pci.strip_prefix("0000").filter(|_| pci.len() > 12).map(str::to_string).unwrap_or(pci);
        rows.push((n(f[0]) as usize, f[1].to_string(), pci, n(f[3]), n(f[4])));
    }
    Ok(rows)
}

/// The GPUs: (index, name).
pub fn gpus() -> Result<Vec<(usize, String)>> {
    if let Some(a) = lib() {
        // SAFETY: no arguments.
        let n = unsafe { (a.gpu_count)() };
        if n < 0 {
            return Err(Error(format!("listing the GPUs: {}", a.error())));
        }
        return (0..n)
            .map(|i| {
                let mut buf = [0 as c_char; 256];
                // SAFETY: buf is 256 bytes, its length passed.
                check(a, unsafe { (a.gpu_name)(i, buf.as_mut_ptr(), buf.len()) }, "the GPU's name")?;
                // SAFETY: the library wrote a NUL-terminated string into buf.
                Ok((i as usize, unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()))
            })
            .collect();
    }
    Ok(smi()?.into_iter().map(|r| (r.0, r.1)).collect())
}

/// GPU `index`'s compute units and clock. The driver gives neither through nvidia-smi's plain query; (0, 0) = unknown.
pub fn gpu_units(index: usize) -> Result<(u32, u32)> {
    let Some(a) = lib() else { return Ok((0, 0)) };
    let (mut u, mut m) = (0, 0);
    // SAFETY: out-pointers to locals.
    check(a, unsafe { (a.gpu_units)(index as i32, &mut u, &mut m) }, "the GPU's compute units")?;
    Ok((u as u32, m as u32))
}

/// Every GPU's index, the one that computes least first (SMs x clock, what the device reports): a multi-card plan's order
/// - the faster card last takes the head (and the draft block); ties keep the driver's order (`order_by_speed`)
pub fn gpus_weakest_first() -> Result<Vec<usize>> {
    let ids: Vec<usize> = gpus()?.into_iter().map(|g| g.0).collect();
    let speeds: Vec<(usize, u64)> = ids.iter().map(|&i| (i, gpu_units(i).map_or(0, |(u, m)| u as u64 * m as u64))).collect();
    Ok(order_by_speed(&speeds))
}

/// Cards (index, SMs x clock) in the order a multi-card plan takes them: the one that computes least first, the fastest
/// last; ties (and cards whose speed is not known, 0) keep the order given. Pure: never a card's name or its memory.
pub fn order_by_speed(cards: &[(usize, u64)]) -> Vec<usize> {
    let mut v = cards.to_vec();
    v.sort_by_key(|c| c.1);
    v.into_iter().map(|c| c.0).collect()
}

/// GPU `index`'s PCIe link as nvidia-smi gives it: "gen4 x16 (max gen4 x16)". The link drops a generation when the
/// card is idle (power saving): read it under load for what a copy gets.
pub fn pcie_link(index: usize) -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=index,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        let f: Vec<&str> = l.split(',').map(str::trim).collect();
        (f.len() >= 5 && f[0].parse::<usize>().ok() == Some(index)).then(|| format!("gen{} x{} (max gen{} x{})", f[1], f[2], f[3], f[4]))
    })
}

/// One GPU.
pub struct Gpu {
    /// the kernel library and this GPU's handle in it; None: no library (host memory, nvidia-smi)
    dev: Option<(&'static Api, nextcuda_sys::Gpu)>,
    pub index: usize,
    pub name: String,
    /// its PCI address ("0000:03:00.0"), where its sensors are (sysfs hwmon)
    pub pci: Option<String>,
    /// its compute capability as one number (86: an RTX 3060, 120: an RTX 5070); 0 without the library
    pub cc: u32,
}

// SAFETY: the library's GPU handle is a context and streams; CUDA's are thread-safe.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Drop for Gpu {
    fn drop(&mut self) {
        if let Some((api, raw)) = self.dev {
            // SAFETY: the handle came from gpu_open; buffers keep an Arc<Gpu>, so none outlives it.
            unsafe {
                let _ = (api.sync)(raw);
                (api.gpu_close)(raw)
            }
        }
    }
}

impl Gpu {
    pub fn open(index: usize) -> Result<Arc<Gpu>> {
        if let Some(api) = lib() {
            let name = gpus()?.into_iter().find(|g| g.0 == index).map(|g| g.1).ok_or_else(|| Error(format!("no GPU {index}")))?;
            let mut raw: nextcuda_sys::Gpu = std::ptr::null_mut();
            // SAFETY: an out-pointer to a local.
            check(api, unsafe { (api.gpu_open)(index as i32, &mut raw) }, &format!("opening GPU {index}"))?;
            let mut pb = [0 as c_char; 64];
            // SAFETY: pb is 64 bytes, its length passed; the library NUL-terminates.
            let pci = (unsafe { (api.gpu_pci)(index as i32, pb.as_mut_ptr(), pb.len()) } == 0)
                .then(|| unsafe { std::ffi::CStr::from_ptr(pb.as_ptr()) }.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty());
            let mut cc: std::ffi::c_int = 0;
            // SAFETY: an out-pointer to a local.
            check(api, unsafe { (api.gpu_cc)(index as i32, &mut cc) }, &format!("GPU {index}'s compute capability"))?;
            return Ok(Arc::new(Gpu { dev: Some((api, raw)), index, name, pci, cc: cc as u32 }));
        }
        let r = smi()?.into_iter().find(|r| r.0 == index).ok_or_else(|| Error(format!("no GPU {index}")))?;
        Ok(Arc::new(Gpu { dev: None, index, name: r.1, pci: Some(r.2).filter(|s| !s.is_empty()), cc: 0 }))
    }

    /// A GPU with no device behind it (no library, no sensors): what a server's tests run a fake engine on
    pub fn detached(name: &str) -> Arc<Gpu> {
        Arc::new(Gpu { dev: None, index: 0, name: name.into(), pci: None, cc: 0 })
    }

    /// The library's handle of this GPU (`ns_gpu*`), for an engine's own ABI; null without the library
    pub fn raw(&self) -> *mut c_void {
        self.dev.map_or(std::ptr::null_mut(), |d| d.1)
    }

    /// The stream, for a kernel launch (the pointer is a cudaStream_t)
    pub fn queue(&self) -> *mut c_void {
        // SAFETY: a live handle.
        self.dev.map_or(std::ptr::null_mut(), |(a, r)| unsafe { (a.gpu_queue)(r) })
    }

    /// Free bytes: what the driver says, else a quarter of the card's total - a guess that stays within a card of any
    /// size and never plans past what is there (CUDA's cudaMemGetInfo always says; a memory plan asks this, never a
    /// card's name or an assumed size)
    pub fn free_or_guess(&self) -> Result<u64> {
        let (total, free) = self.memory()?;
        Ok(free_or_quarter(total, free))
    }

    /// (total bytes, free bytes)
    pub fn memory(&self) -> Result<(u64, Option<u64>)> {
        if let Some((a, r)) = self.dev {
            let (mut t, mut f) = (0u64, 0i64);
            // SAFETY: out-pointers to locals.
            check(a, unsafe { (a.gpu_memory)(r, &mut t, &mut f) }, "the GPU's memory")?;
            return Ok((t, (f >= 0).then_some(f as u64)));
        }
        let r = smi()?.into_iter().find(|r| r.0 == self.index).ok_or_else(|| Error(format!("no GPU {}", self.index)))?;
        Ok((r.3 << 20, Some(r.4 << 20)))
    }

    /// A ticket for the work queued on the GPU so far (None without a device)
    pub fn ticket(&self) -> Result<Option<i64>> {
        match self.dev {
            Some((a, r)) => {
                let mut t = 0i64;
                // SAFETY: a live handle, an out-pointer to a local.
                check(a, unsafe { (a.mark)(r, &mut t) }, "marking the GPU's queue")?;
                Ok(Some(t))
            }
            None => Ok(None),
        }
    }
    /// `f`'s work on the GPU's stream recorded and launched as one graph (ns_capture_*): None without a device or when
    /// the capture fails (the work dropped - `f` is then run again by the caller, uncaptured)
    pub fn graph<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<std::result::Result<T, String>> {
        let Some((a, r)) = self.dev else { return Ok(f().map_err(|e| e.0)) };
        // SAFETY: a live handle.
        check(a, unsafe { (a.capture_begin)(r) }, "starting a capture")?;
        match f() {
            // SAFETY: a live handle, capturing.
            Ok(v) => match check(a, unsafe { (a.capture_launch)(r) }, "launching a graph") {
                Ok(()) => Ok(Ok(v)),
                Err(e) => {
                    // SAFETY: a live handle.
                    unsafe { (a.capture_abort)(r) };
                    Ok(Err(e.0))
                }
            },
            Err(e) => {
                // SAFETY: a live handle.
                unsafe { (a.capture_abort)(r) };
                Ok(Err(e.0))
            }
        }
    }
    /// The GPU's stream waits (on the device; the host goes on) for the work before `ticket` - a copy lane's
    pub fn await_ticket(&self, ticket: i64) -> Result<()> {
        match self.dev {
            // SAFETY: a live handle.
            Some((a, r)) => check(a, unsafe { (a.await_)(r, ticket) }, "ordering the GPU's queue after a copy"),
            None => Ok(()),
        }
    }
    /// The host waits for the work before `ticket`
    pub fn wait_ticket(&self, ticket: i64) -> Result<()> {
        match self.dev {
            // SAFETY: a live handle.
            Some((a, r)) => check(a, unsafe { (a.ticket_wait)(r, ticket) }, "waiting for the GPU"),
            None => Ok(()),
        }
    }
    pub fn sync(&self) -> Result<()> {
        match self.dev {
            // SAFETY: a live handle.
            Some((a, r)) => check(a, unsafe { (a.sync)(r) }, "waiting for the GPU"),
            None => Ok(()),
        }
    }
}

/// A buffer the contracts pass around. Host memory, 64-byte aligned.
pub struct DevBuf {
    gpu: Arc<Gpu>,
    ptr: *mut c_void,
    pub len: usize,
    /// false for a view: the owner frees the memory
    owned: bool,
}

// SAFETY: plain memory, accessed through &self by callers that keep their own order.
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

fn layout(len: usize) -> Layout {
    Layout::from_size_align(len.max(1), 64).expect("a buffer layout")
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.owned {
            match self.gpu.dev {
                // SAFETY: allocated by this GPU; the stream is in order, so work queued on it runs first.
                Some((a, r)) => unsafe {
                    (a.free)(r, self.ptr);
                },
                // SAFETY: allocated in `new` with this layout.
                None => unsafe { dealloc(self.ptr.cast(), layout(self.len)) },
            }
        }
    }
}

impl DevBuf {
    pub fn new(gpu: &Arc<Gpu>, len: usize) -> Result<DevBuf> {
        if let Some((a, r)) = gpu.dev {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: an out-pointer to a local.
            check(a, unsafe { (a.alloc)(r, len.max(1), &mut ptr) }, &format!("allocating {len} bytes on {}", gpu.name))
                .map_err(|e| alloc_error(gpu, len, e.0))?;
            return Ok(DevBuf { gpu: gpu.clone(), ptr, len, owned: true });
        }
        // SAFETY: a non-zero layout.
        let ptr = unsafe { alloc_zeroed(layout(len)) };
        if ptr.is_null() {
            return Err(Error(format!("allocating {len} bytes")));
        }
        Ok(DevBuf { gpu: gpu.clone(), ptr: ptr.cast(), len, owned: true })
    }
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }
    pub fn write(&self, at: usize, src: &[u8]) -> Result<()> {
        self.bounds(at, src.len())?;
        if let Some((a, r)) = self.gpu.dev {
            // SAFETY: in bounds (checked); synced before `src` can go.
            check(a, unsafe { (a.copy_to)(r, self.ptr.cast::<u8>().add(at).cast(), src.as_ptr().cast(), src.len()) }, "copying to the GPU")?;
            return self.gpu.sync();
        }
        // SAFETY: in bounds (checked).
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.cast::<u8>().add(at), src.len()) };
        Ok(())
    }
    /// `len` bytes of pinned `src` into this buffer at `at`, on the GPU's stream (its later work reads them): the host
    /// goes on at once. `src` stays alive and unchanged until the stream has passed the copy (the caller's: a ticket)
    pub fn write_pinned(&self, at: usize, src: &HostBuf, len: usize) -> Result<()> {
        self.bounds(at, len)?;
        if len > src.len {
            return Err(Error(format!("write_pinned: {len} bytes from a buffer of {}", src.len)));
        }
        if let (Some((a, r)), Some(p)) = (self.gpu.dev, src.pin) {
            // SAFETY: in bounds (checked); the source pinned and kept by the caller until the stream is past it.
            return check(a, unsafe { (a.copy_to)(r, self.ptr.cast::<u8>().add(at).cast(), p.cast(), len) }, "copying to the GPU");
        }
        self.write(at, &src.as_slice()[..len])
    }
    pub fn write_async(&self, at: usize, src: &[u8]) -> Result<()> {
        // a pageable source is staged by the driver before the call returns: no ring needed
        self.write(at, src)
    }
    /// `len` bytes of pinned `src` (from `src_at`) into this buffer at `at`, on the GPU's copy lane after the tickets
    /// `after`: the host goes on; the ticket it returns is the copy's (`Gpu::await_ticket` orders the stream after it).
    /// `src` stays alive and unchanged until the copy is done (the caller's).
    pub fn copy_from_host_async(&self, at: usize, src: &HostBuf, src_at: usize, len: usize, after: &[i64]) -> Result<i64> {
        self.bounds(at, len)?;
        if src_at.checked_add(len).is_none_or(|e| e > src.len) {
            return Err(Error(format!("host bytes {src_at}..{} of {}", src_at.saturating_add(len), src.len)));
        }
        if let (Some((a, r)), Some(p)) = (self.gpu.dev, src.pin) {
            let mut t = 0i64;
            // SAFETY: both ranges in bounds (checked); the source pinned and kept by the caller; tickets from this GPU.
            check(a, unsafe { (a.stream_copy)(r, self.ptr.cast::<u8>().add(at).cast(), p.add(src_at).cast(), len, after.as_ptr(), after.len() as std::ffi::c_int, 0, &mut t) },
                  "copying to the GPU")?;
            return Ok(t);
        }
        self.write(at, &src.as_slice()[src_at..src_at + len])?;
        Ok(0)
    }
    pub fn read(&self, at: usize, dst: &mut [u8]) -> Result<()> {
        self.bounds(at, dst.len())?;
        if let Some((a, r)) = self.gpu.dev {
            // SAFETY: in bounds (checked); synced before returning.
            check(a, unsafe { (a.copy_from)(r, dst.as_mut_ptr().cast(), self.ptr.cast::<u8>().add(at).cast(), dst.len()) }, "copying from the GPU")?;
            return self.gpu.sync();
        }
        // SAFETY: in bounds (checked).
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.cast::<u8>().add(at), dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }
    pub fn fill(&self, v: u8) -> Result<()> {
        if let Some((a, r)) = self.gpu.dev {
            // SAFETY: the whole buffer.
            return check(a, unsafe { (a.fill)(r, self.ptr, v, self.len) }, "filling");
        }
        // SAFETY: the whole buffer.
        unsafe { std::ptr::write_bytes(self.ptr.cast::<u8>(), v, self.len) };
        Ok(())
    }
    /// `[at, at + n)` inside this buffer, or an error
    pub fn bounds(&self, at: usize, n: usize) -> Result<()> {
        if at.checked_add(n).is_none_or(|e| e > self.len) {
            return Err(Error(format!("bytes {at}..{} of a {}-byte buffer", at.saturating_add(n), self.len)));
        }
        Ok(())
    }
    /// All of `src` into the front of this buffer (the staging area is not needed here).
    pub fn copy_from_peer(&self, src: &DevBuf, staging: &mut [u8]) -> Result<()> {
        self.bounds(0, src.len)?;
        if let (Some((a, to)), Some((_, from))) = (self.gpu.dev, src.gpu.dev) {
            if staging.len() < src.len {
                return Err(Error(format!("a staging area of {} bytes for {}", staging.len(), src.len)));
            }
            // SAFETY: both buffers live, sizes checked; the call waits for both copies.
            return check(a, unsafe { (a.copy_peer)(to, self.ptr, from, src.ptr, src.len, staging.as_mut_ptr().cast()) }, "copying between GPUs");
        }
        // SAFETY: both in bounds; distinct allocations.
        unsafe { std::ptr::copy_nonoverlapping(src.ptr.cast::<u8>(), self.ptr.cast::<u8>(), src.len) };
        Ok(())
    }
    /// As `copy_from_peer` through pinned staging, ordered on the GPUs only (ns_copy_peer_async): the host goes on,
    /// both GPUs' later work is ordered after it. The staging stays alive while the copy can be in flight (the owner's)
    pub fn copy_from_peer_async(&self, src: &DevBuf, staging: &mut HostBuf) -> Result<()> {
        self.bounds(0, src.len)?;
        if let (Some((a, to)), Some((_, from))) = (self.gpu.dev, src.gpu.dev) {
            if staging.len < src.len || staging.pin.is_none() {
                return Err(Error(format!("a pinned staging area of {} bytes for {}", staging.len, src.len)));
            }
            let st = staging.base();
            // SAFETY: both buffers live, sizes checked; the staging pinned and kept by the caller.
            return check(a, unsafe { (a.copy_peer_async)(to, self.ptr, from, src.ptr, src.len, st.cast()) }, "copying between GPUs");
        }
        // SAFETY: both in bounds; distinct allocations.
        unsafe { std::ptr::copy_nonoverlapping(src.ptr.cast::<u8>(), self.ptr.cast::<u8>(), src.len) };
        Ok(())
    }
    pub fn f32(gpu: &Arc<Gpu>, n: usize) -> Result<DevBuf> {
        DevBuf::new(gpu, n * 4)
    }
    pub fn from_f32(gpu: &Arc<Gpu>, v: &[f32]) -> Result<DevBuf> {
        let b = DevBuf::f32(gpu, v.len())?;
        // SAFETY: plain floats as bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        b.write(0, bytes)?;
        Ok(b)
    }
    pub fn floats(&self) -> usize {
        self.len / 4
    }
    pub fn fp(&self) -> *mut f32 {
        self.ptr.cast()
    }
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.floats()];
        // SAFETY: v is floats() floats, viewed as their bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), v.len() * 4) };
        self.read(0, bytes)?;
        Ok(v)
    }
    pub fn copy_within(&self, at: usize, src: &DevBuf, src_at: usize, n: usize) -> Result<()> {
        self.bounds(at, n)?;
        src.bounds(src_at, n)?;
        if let Some((a, r)) = self.gpu.dev {
            // SAFETY: both ranges in bounds (checked), same GPU.
            return check(a, unsafe { (a.copy_dev)(r, self.ptr.cast::<u8>().add(at).cast(), src.ptr.cast::<u8>().add(src_at).cast(), n) }, "copying on the GPU");
        }
        // SAFETY: both ranges in bounds; `copy` allows overlap.
        unsafe { std::ptr::copy(src.ptr.cast::<u8>().add(src_at), self.ptr.cast::<u8>().add(at), n) };
        Ok(())
    }
    /// `height` rows of `width` bytes from `src` (at `src_at`, rows `src_pitch` apart) into this buffer (at `at`, rows
    /// `dst_pitch` apart): a block of columns into a wider matrix, queued like any copy
    pub fn copy_2d(&self, at: usize, dst_pitch: usize, src: &DevBuf, src_at: usize, src_pitch: usize, width: usize, height: usize) -> Result<()> {
        if height == 0 || width == 0 {
            return Ok(());
        }
        self.bounds(at, (height - 1) * dst_pitch + width)?;
        src.bounds(src_at, (height - 1) * src_pitch + width)?;
        if let Some((a, r)) = self.gpu.dev {
            // SAFETY: both ranges in bounds (checked), same GPU.
            return check(a, unsafe { (a.copy_2d)(r, self.ptr.cast::<u8>().add(at).cast(), dst_pitch, src.ptr.cast::<u8>().add(src_at).cast(), src_pitch, width, height) },
                         "copying rows on the GPU");
        }
        for row in 0..height {
            // SAFETY: both rows in bounds (checked); `copy` allows overlap.
            unsafe { std::ptr::copy(src.ptr.cast::<u8>().add(src_at + row * src_pitch), self.ptr.cast::<u8>().add(at + row * dst_pitch), width) };
        }
        Ok(())
    }

    /// Bytes `[at, at + len)` as a buffer of its own that does not free them.
    pub fn view(&self, at: usize, len: usize) -> Result<DevBuf> {
        self.bounds(at, len)?;
        // SAFETY: in bounds (checked).
        Ok(DevBuf { gpu: self.gpu.clone(), ptr: unsafe { self.ptr.cast::<u8>().add(at).cast() }, len, owned: false })
    }
}

/// Host memory the GPU can read in place (page-locked, CUDA's unified addressing: `device_view` is a pointer a kernel
/// takes as it is, over PCIe); an ordinary allocation when there is no device.
pub struct HostBuf {
    /// pinned memory from the library (None: `data` is the memory)
    pin: Option<*mut u8>,
    data: Vec<u8>,
    pub len: usize,
    gpu: Arc<Gpu>,
}

// SAFETY: plain memory owned by the buffer.
unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if let (Some(p), Some((a, r))) = (self.pin, self.gpu.dev) {
            // SAFETY: allocated by ns_alloc_host on this GPU.
            unsafe {
                (a.free_host)(r, p.cast());
            }
        }
    }
}

impl HostBuf {
    pub fn new(gpu: &Arc<Gpu>, len: usize) -> Result<HostBuf> {
        if let Some((a, r)) = gpu.dev {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: an out-pointer to a local.
            check(a, unsafe { (a.alloc_host)(r, len.max(1), &mut ptr) }, &format!("pinning {len} bytes of host memory"))?;
            return Ok(HostBuf { pin: Some(ptr.cast()), data: Vec::new(), len, gpu: gpu.clone() });
        }
        Ok(HostBuf { pin: None, data: vec![0; len.max(1)], len, gpu: gpu.clone() })
    }
    /// Ordinary (pageable) host memory in the shape of a HostBuf: when pinning is refused (copies from it are the
    /// driver's staged ones)
    pub fn pageable(gpu: &Arc<Gpu>, len: usize) -> HostBuf {
        HostBuf { pin: None, data: vec![0; len.max(1)], len, gpu: gpu.clone() }
    }
    /// Whether the memory is page-locked (a copy from it runs beside the GPU's work)
    pub fn pinned(&self) -> bool {
        self.pin.is_some()
    }
    fn base(&mut self) -> *mut u8 {
        self.pin.unwrap_or_else(|| self.data.as_mut_ptr())
    }
    pub fn device_view(&mut self, at: usize, len: usize) -> Result<DevBuf> {
        if at.checked_add(len).is_none_or(|e| e > self.len) {
            return Err(Error(format!("device_view: [{at}, {}) outside {} bytes", at.saturating_add(len), self.len)));
        }
        // SAFETY: in bounds (checked); the buffer outlives the view by the caller's contract.
        Ok(DevBuf { gpu: self.gpu.clone(), ptr: unsafe { self.base().add(at).cast() }, len, owned: false })
    }
    pub fn as_slice(&self) -> &[u8] {
        match self.pin {
            // SAFETY: len bytes were allocated.
            Some(p) => unsafe { std::slice::from_raw_parts(p, self.len) },
            None => &self.data[..self.len],
        }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let n = self.len;
        match self.pin {
            // SAFETY: len bytes were allocated, and &mut self is exclusive.
            Some(p) => unsafe { std::slice::from_raw_parts_mut(p, n) },
            None => &mut self.data[..n],
        }
    }
}

/// A bump allocator over one allocation, as the engines on a device use it.
pub struct Arena {
    buf: std::sync::Mutex<DevBuf>,
    off: std::sync::Mutex<usize>,
    pub peak: std::sync::atomic::AtomicUsize,
    pub spills: std::sync::atomic::AtomicUsize,
    held: std::sync::atomic::AtomicBool,
}

impl Arena {
    pub fn new(gpu: &Arc<Gpu>, bytes: usize) -> Result<Arena> {
        Ok(Arena::on(DevBuf::new(gpu, bytes)?))
    }
    pub fn on(buf: DevBuf) -> Arena {
        Arena { buf: std::sync::Mutex::new(buf), off: std::sync::Mutex::new(0), peak: 0.into(), spills: 0.into(), held: false.into() }
    }
    pub fn set(&self, buf: DevBuf) {
        *self.buf.lock().unwrap() = buf;
        *self.off.lock().unwrap() = 0;
    }
    /// another buffer under the arena (emptied), the one it had given back
    pub fn swap(&self, buf: DevBuf) -> DevBuf {
        *self.off.lock().unwrap() = 0;
        std::mem::replace(&mut *self.buf.lock().unwrap(), buf)
    }
    pub fn len(&self) -> usize {
        self.buf.lock().unwrap().len
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn bytes(&self, n: usize) -> Result<DevBuf> {
        let mut off = self.off.lock().unwrap();
        let buf = self.buf.lock().unwrap();
        let at = off.next_multiple_of(256);
        if at + n > buf.len {
            self.spills.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // NS_ARENA_TRACE: where a buffer past the arena comes from
            if std::env::var("NS_ARENA_TRACE").is_ok() {
                eprintln!("[arena spill: {n} bytes at offset {at} of {}]\n{}", buf.len, std::backtrace::Backtrace::force_capture());
            }
            return DevBuf::new(&buf.gpu, n);
        }
        *off = at + n;
        self.peak.fetch_max(*off, std::sync::atomic::Ordering::Relaxed);
        buf.view(at, n.max(1).min(buf.len - at))
    }
    pub fn f32(&self, n: usize) -> Result<DevBuf> {
        self.bytes(n * 4)
    }
    pub fn reset(&self) {
        self.hold(false);
        *self.off.lock().unwrap() = 0;
    }
    /// While held, `rewind` gives nothing back. On one stream a scratch buffer can be handed out again at once (the next
    /// launch runs after the last one that read it); what a second stream still reads must not be, until the streams join
    pub fn hold(&self, on: bool) {
        self.held.store(on, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn mark(&self) -> usize {
        *self.off.lock().unwrap()
    }
    pub fn rewind(&self, mark: usize) {
        if self.held.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let mut off = self.off.lock().unwrap();
        if mark < *off {
            *off = mark;
        }
    }
}

#[cfg(test)]
mod no_room_tests {
    use super::*;

    #[test]
    fn a_driver_out_of_memory_is_told_apart_from_other_failures() {
        assert!(is_oom_message("allocating 132120576 bytes on NVIDIA GeForce RTX 5070: device allocation of 132120576 bytes failed: out of memory"));
        assert!(!is_oom_message("copying to the GPU: invalid argument"));
        assert!(is_oom_message("conv2d: nsd_conv2d: the im2col buffer did not fit in memory (210 MiB for 1x2048x2048x144 -> 144, k3)"));
        assert!(is_oom_message("linear: CUBLAS_STATUS_ALLOC_FAILED"));
        assert_eq!(no_room_message(1, 126, "x"), "no_room[gpu=1,short_mb=126]: x");
    }
}

#[cfg(test)]
mod host_copy_tests {
    use super::*;

    #[test]
    fn a_copy_from_pageable_host_memory_lands_at_once_and_is_ticket_zero() {
        // the text encoder's layer copy when the driver will not pin (and on a GPU with no device behind it): the
        // bytes are there when the call returns, and ticket 0 orders nothing
        let gpu = Gpu::detached("test");
        let mut h = HostBuf::pageable(&gpu, 16);
        assert!(!h.pinned());
        h.as_mut_slice().copy_from_slice(&(0u8..16).collect::<Vec<_>>());
        let d = DevBuf::new(&gpu, 32).unwrap();
        assert_eq!(d.copy_from_host_async(8, &h, 4, 10, &[7]).unwrap(), 0);
        gpu.await_ticket(0).unwrap();
        let mut back = vec![0u8; 32];
        d.read(0, &mut back).unwrap();
        assert_eq!(&back[8..18], &(4u8..14).collect::<Vec<_>>()[..]);
        assert!(back[..8].iter().chain(&back[18..]).all(|&b| b == 0), "nothing outside the range is written");
    }

    #[test]
    fn a_copy_past_either_buffer_is_refused_before_anything_moves() {
        let gpu = Gpu::detached("test");
        let h = HostBuf::pageable(&gpu, 16);
        let d = DevBuf::new(&gpu, 16).unwrap();
        // past the host bytes (an offset that would overflow too)
        assert!(d.copy_from_host_async(0, &h, 10, 8, &[]).unwrap_err().0.contains("host bytes 10..18 of 16"));
        assert!(d.copy_from_host_async(0, &h, usize::MAX, 2, &[]).is_err());
        // past the card's buffer
        assert!(d.copy_from_host_async(12, &h, 0, 8, &[]).is_err());
        // a whole-buffer copy is fine
        assert_eq!(d.copy_from_host_async(0, &h, 0, 16, &[]).unwrap(), 0);
    }
}

/// What `Gpu::free_or_guess` plans with: the free bytes reported, else a quarter of the total
pub fn free_or_quarter(total: u64, free: Option<u64>) -> u64 {
    free.unwrap_or(total / 4)
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn free_memory_is_what_the_card_reports_else_a_quarter_of_it() {
        assert_eq!(free_or_quarter(12 << 30, Some(5 << 30)), 5 << 30);
        assert_eq!(free_or_quarter(12 << 30, None), 3 << 30);
        assert_eq!(free_or_quarter(8 << 30, None), 2 << 30);
        assert_eq!(free_or_quarter(0, None), 0);
    }

    #[test]
    fn a_multi_card_plan_takes_the_weaker_card_first() {
        // what the RTX 5070 (48 SMs at 2542 MHz) and the RTX 3060 (28 at 1807) report
        let (c5070, c3060) = ((0, 48 * 2542), (1, 28 * 1807));
        assert_eq!(order_by_speed(&[c5070, c3060]), vec![1, 0]);
        assert_eq!(order_by_speed(&[c3060, c5070]), vec![1, 0]);
        // two of one card, or speeds not known: the order given
        assert_eq!(order_by_speed(&[(0, 100), (1, 100)]), vec![0, 1]);
        assert_eq!(order_by_speed(&[(0, 0), (1, 0), (2, 0)]), vec![0, 1, 2]);
        // a third, faster card goes last
        assert_eq!(order_by_speed(&[c5070, (2, 84 * 2600), c3060]), vec![1, 0, 2]);
        assert_eq!(order_by_speed(&[c5070]), vec![0]);
    }
}
