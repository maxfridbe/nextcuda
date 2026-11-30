//! The kernels this engine runs beside the core's (the frozen Qwen3.8 layers are `nextcuda-qwen35`'s): its own, bound
//! from the language kind's kernel library by name (`kernels/llm/qwen35loop/ql.h`: the adapter in float32), and its
//! silo's (`kernels/llm/qwen35loop/silo/silo.h`, dist/silo/libnextcuda-qwen35loop.so: the decode rows' fused forms).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type F = *const f32;
type FM = *mut f32;

#[allow(clippy::type_complexity)]
pub struct Api {
    /// (x, w nullable, y, T, n, ldy, eps)
    pub rms: unsafe extern "C" fn(G, F, F, FM, i64, i64, i64, f32) -> c_int,
    /// (x, ldx, w, y, T, N, K, acc)
    pub mm: unsafe extern "C" fn(G, F, i64, F, FM, i64, i64, i64, c_int) -> c_int,
    /// (anchor, ns, ldns, delta, gs, gm, x, T, n)
    pub entry: unsafe extern "C" fn(G, F, F, i64, F, F, F, FM, i64, i64) -> c_int,
    /// (x, delta, dk, gam, T, n)
    pub mix: unsafe extern "C" fn(G, FM, F, F, F, i64, i64) -> c_int,
    /// (x, prev, T, n, omega, match)
    pub loopcd: unsafe extern "C" fn(G, FM, F, i64, i64, f32, c_int) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

pub fn api() -> nextcuda_core::Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextcuda_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (rebuild it: kernels/build.sh)", $name));
                }
                // SAFETY: the symbol is declared in ql.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api { rms: sym!("ns_ql_rms"), mm: sym!("ns_ql_mm"), entry: sym!("ns_ql_entry"), mix: sym!("ns_ql_mix"), loopcd: sym!("ns_ql_loopcd") })
    })
    .as_ref()
    .map_err(|e| nextcuda_core::Error(e.clone()))
}

/// The silo's kernels (kernels/llm/qwen35loop/silo/silo.h), when it is there
#[allow(clippy::type_complexity)]
pub struct Silo {
    pub path: std::path::PathBuf,
    /// the rows it fuses at most (a verify pass's)
    pub rows_max: unsafe extern "C" fn() -> i64,
    /// up to 4 LoRAs that read one input, in two launches: (m, x, ldx, a[m] [r, k], b[m] [n_i, r], y[m], n[m], T, k, r, scratch
    /// [T, m r]) - y_i += (x . A_i^T) . B_i^T
    pub lora_many: unsafe extern "C" fn(G, c_int, F, i64, *const F, *const F, *const FM, *const i64, i64, i64, i64, FM) -> c_int,
    /// the cross-pass mixer in two launches: (x, prev, norm w, a [r, n], b [n, r], dk, gam, T, n, r, eps, scratch [T, r])
    pub mixer: unsafe extern "C" fn(G, FM, F, F, F, F, F, F, i64, i64, i64, f32, FM) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo's library (named after the engine's directory)
pub const SILO: &str = "qwen35loop";

/// GPU `gpu`'s silo: the variant of it that GPU matches over the default one (None: this engine's own kernels for everything)
pub fn silo_on(gpu: usize) -> nextcuda_core::Result<Option<&'static Silo>> {
    static BOUND: std::sync::Mutex<Vec<(usize, &'static Silo)>> = std::sync::Mutex::new(Vec::new());
    let Some(lib) = nextcuda_core::silo_for(SILO, gpu)? else { return Ok(None) };
    // one binding a library (a variant's or the default silo's), whichever GPUs take it
    let key = lib as *const _ as usize;
    let mut m = BOUND.lock().unwrap();
    if let Some((_, s)) = m.iter().find(|(k, _)| *k == key) {
        return Ok(Some(*s));
    }
    let s: &'static Silo = Box::leak(Box::new(bind(&lib.path, |n| lib.symbol(n)).map_err(nextcuda_core::Error)?));
    m.push((key, s));
    Ok(Some(s))
}

fn bind(path: &std::path::Path, symbol: impl Fn(&str) -> *mut c_void) -> std::result::Result<Silo, String> {
    macro_rules! sym {
        ($name:literal) => {{
            let p = symbol($name);
            if p.is_null() {
                return Err(format!("{}: no {} (rebuild it: kernels/build.sh)", path.display(), $name));
            }
            // SAFETY: the symbol is declared in silo.h with the field's signature.
            #[allow(clippy::missing_transmute_annotations)]
            unsafe {
                std::mem::transmute::<*mut c_void, _>(p)
            }
        }};
    }
    Ok(Silo { path: path.to_path_buf(), rows_max: sym!("ns_qls_rows_max"), lora_many: sym!("ns_qls_lora_many"),
              mixer: sym!("ns_qls_mixer") })
}

/// A call's return code as a result (the reason from the library)
pub fn check(rc: c_int, what: &str) -> nextcuda_core::Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let why = nextcuda_core::api().map(|a| a.error()).unwrap_or_default();
    Err(nextcuda_core::Error(format!("{what}: {why}")))
}
