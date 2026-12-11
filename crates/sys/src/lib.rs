//! Raw bindings to `libnextcuda.so`: one function pointer per shared declaration of `kernels/ns/ns.h` (an engine
//! binds its own kernels by name: `Api::symbol`).
//!
//! The library is opened at run time (`dlopen`; `LoadLibrary` on Windows), not linked: the Rust side builds anywhere
//! without the CUDA toolchain, and the kernels rebuild without relinking the runtime. Nothing here is safe to call
//! directly; `nextcuda-core` wraps it. A binary built with the libraries beside it (build.rs) carries them - and a
//! single-model binary its model's silo - and opens them from anonymous memory files (Windows: files written once under
//! the user's local application data); NS_LIB_FROM_DISK=1 or NEXTCUDA_LIB opens the files instead.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

pub mod variant;

include!(concat!(env!("OUT_DIR"), "/libs_embedded.rs"));

/// A library's file name on this platform: `libnextcuda-llm.so`, `nextcuda-llm.dll`
pub fn lib_file(stem: &str) -> String {
    if cfg!(windows) {
        format!("{stem}.dll")
    } else {
        format!("lib{stem}.so")
    }
}

/// The platform's loader: open a library (`global`: its symbols for the libraries opened after it - a silo's undefined
/// ones; Windows resolves those through the import of the kind's library, already loaded by its name), look a symbol
/// up, the last failure
#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }
    const RTLD_NOW: c_int = 2;
    const RTLD_GLOBAL: c_int = 0x100;
    const RTLD_LOCAL: c_int = 0;
    pub fn open(path: &std::path::Path, global: bool) -> Result<*mut c_void, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: dlopen with a valid C string; the handle is checked.
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | if global { RTLD_GLOBAL } else { RTLD_LOCAL }) };
        if h.is_null() {
            return Err(format!("{}: {}", path.display(), error()));
        }
        Ok(h)
    }
    pub fn sym(h: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: a lookup in a handle that stays open for the process.
        unsafe { dlsym(h, name.as_ptr()) }
    }
    fn error() -> String {
        // SAFETY: dlerror returns null or a C string valid until the next dl* call on this thread.
        let p = unsafe { dlerror() };
        if p.is_null() {
            "unknown dlopen error".into()
        } else {
            // SAFETY: non-null, NUL-terminated (above).
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }
}

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void, CStr};
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(h: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    /// the DLL's own folder searched for what it imports (the kind's library beside a silo, the CUDA libraries beside
    /// the executable), then the usual places (PATH: the CUDA toolkit's bin)
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;
    pub fn open(path: &std::path::Path, _global: bool) -> Result<*mut c_void, String> {
        let w: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: a NUL-terminated wide path; the handle is checked.
        let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
        if h.is_null() {
            let e = std::io::Error::last_os_error();
            return Err(format!("{}: {e} (its CUDA libraries - cudart, cublas, cublasLt 12.8 or newer - beside the executable or on PATH)", path.display()));
        }
        Ok(h)
    }
    pub fn sym(h: *mut c_void, name: &CStr) -> *mut c_void {
        // SAFETY: a lookup in a module that stays loaded for the process.
        unsafe { GetProcAddress(h, name.as_ptr()) }
    }
}

/// An opened GPU (`ns_gpu*`).
pub type Gpu = *mut c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    /// the library's handle: an engine binds its own ABI from it (`symbol`)
    handle: *mut c_void,
    /// where it was opened from (a name, for a library out of the binary)
    path: PathBuf,
    /// the directory the silos are in (`silo/`): beside the library, or beside the executable for one out of the binary
    dir: PathBuf,
    pub last_error: unsafe extern "C" fn() -> *const c_char,
    pub version: unsafe extern "C" fn() -> *const c_char,
    pub gpu_count: unsafe extern "C" fn() -> c_int,
    pub gpu_name: unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int,
    pub gpu_pci: unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int,
    pub gpu_units: unsafe extern "C" fn(c_int, *mut c_int, *mut c_int) -> c_int,
    pub gpu_cc: unsafe extern "C" fn(c_int, *mut c_int) -> c_int,
    /// a GPU's memory in all and compute capability with no context opened (None: a library built before it)
    pub gpu_props: Option<unsafe extern "C" fn(c_int, *mut u64, *mut c_int) -> c_int>,
    pub gpu_open: unsafe extern "C" fn(c_int, *mut Gpu) -> c_int,
    pub gpu_close: unsafe extern "C" fn(Gpu),
    pub gpu_queue: unsafe extern "C" fn(Gpu) -> *mut c_void,
    pub gpu_memory: unsafe extern "C" fn(Gpu, *mut u64, *mut i64) -> c_int,
    pub alloc: unsafe extern "C" fn(Gpu, usize, *mut *mut c_void) -> c_int,
    pub free: unsafe extern "C" fn(Gpu, *mut c_void) -> c_int,
    pub alloc_host: unsafe extern "C" fn(Gpu, usize, *mut *mut c_void) -> c_int,
    pub free_host: unsafe extern "C" fn(Gpu, *mut c_void) -> c_int,
    pub copy_to: unsafe extern "C" fn(Gpu, *mut c_void, *const c_void, usize) -> c_int,
    pub copy_from: unsafe extern "C" fn(Gpu, *mut c_void, *const c_void, usize) -> c_int,
    pub copy_dev: unsafe extern "C" fn(Gpu, *mut c_void, *const c_void, usize) -> c_int,
    pub copy_2d: unsafe extern "C" fn(Gpu, *mut c_void, usize, *const c_void, usize, usize, usize) -> c_int,
    pub mark: unsafe extern "C" fn(Gpu, *mut i64) -> c_int,
    pub stream_copy: unsafe extern "C" fn(Gpu, *mut c_void, *const c_void, usize, *const i64, c_int, c_int, *mut i64) -> c_int,
    pub await_: unsafe extern "C" fn(Gpu, i64) -> c_int,
    pub ticket_wait: unsafe extern "C" fn(Gpu, i64) -> c_int,
    pub capture_begin: unsafe extern "C" fn(Gpu) -> c_int,
    pub capture_launch: unsafe extern "C" fn(Gpu) -> c_int,
    pub capture_abort: unsafe extern "C" fn(Gpu) -> c_int,
    pub stamp: unsafe extern "C" fn(Gpu, *mut i64) -> c_int,
    pub elapsed: unsafe extern "C" fn(Gpu, i64, i64, *mut f64) -> c_int,
    pub fill: unsafe extern "C" fn(Gpu, *mut c_void, u8, usize) -> c_int,
    pub sync: unsafe extern "C" fn(Gpu) -> c_int,
    pub copy_peer: unsafe extern "C" fn(Gpu, *mut c_void, Gpu, *const c_void, usize, *mut c_void) -> c_int,
    pub copy_peer_async: unsafe extern "C" fn(Gpu, *mut c_void, Gpu, *const c_void, usize, *mut c_void) -> c_int,
}

// SAFETY: plain function pointers into a library that stays loaded for the process's life.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// NS_LIB_FROM_DISK=1: the kernel libraries from files, not from the binary (rebuild a kernel without relinking)
fn from_disk() -> bool {
    std::env::var("NS_LIB_FROM_DISK").is_ok_and(|v| v == "1")
}

/// A library of the binary by file name
fn embedded(name: &str) -> Option<&'static [u8]> {
    LIBS.iter().find(|(n, _)| *n == name).map(|(_, b)| *b)
}

/// An embedded library as a file the loader can open, once a name: an anonymous memory file (the descriptor stays
/// open), its /proc/self/fd path; on Windows a file under %LOCALAPPDATA%\nextcuda\lib\<the binary's libraries' hash>
/// (written once: the next start opens it as it is)
fn materialize(name: &str) -> Result<PathBuf, String> {
    static MADE: std::sync::Mutex<Vec<(String, PathBuf)>> = std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((_, p)) = made.iter().find(|(n, _)| n == name) {
        return Ok(p.clone());
    }
    let bytes = embedded(name).ok_or_else(|| format!("{name}: not in this binary"))?;
    let p = write_out(name, bytes)?;
    made.push((name.to_string(), p.clone()));
    Ok(p)
}

#[cfg(unix)]
fn write_out(name: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    use std::io::Write;
    use std::os::fd::FromRawFd;
    extern "C" {
        fn memfd_create(name: *const c_char, flags: u32) -> c_int;
    }
    let c = CString::new(name.replace('/', "_")).map_err(|e| e.to_string())?;
    // SAFETY: memfd_create with a valid C string; the descriptor is checked.
    let fd = unsafe { memfd_create(c.as_ptr(), 0) };
    if fd < 0 {
        return Err(format!("{name}: memfd_create: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: a descriptor just made and owned here.
    let mut f = unsafe { std::fs::File::from_raw_fd(fd) };
    f.write_all(bytes).map_err(|e| format!("{name}: {e}"))?;
    std::mem::forget(f);
    Ok(PathBuf::from(format!("/proc/self/fd/{fd}")))
}

#[cfg(windows)]
fn write_out(name: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    // every library of the binary in one folder: a silo's import of the kind's library finds it beside it
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let dir = base.join("nextcuda").join("lib").join(EMBED_ID);
    let file = Path::new(name).file_name().map(PathBuf::from).unwrap_or_else(|| PathBuf::from(name));
    let p = dir.join(file);
    if std::fs::metadata(&p).is_ok_and(|m| m.len() == bytes.len() as u64) {
        return Ok(p);
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let tmp = p.with_extension(format!("part{}", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
    if std::fs::rename(&tmp, &p).is_err() {
        // another process wrote it first (and has it open): theirs is the same bytes
        let _ = std::fs::remove_file(&tmp);
    }
    Ok(p)
}

/// Whether this binary carries the kind's library (and NS_LIB_FROM_DISK=1 does not turn it off): a check for the file
/// beside the executable is then moot
pub fn has_embedded(kind: &str) -> bool {
    !from_disk() && embedded(&lib_file(&format!("nextcuda-{kind}"))).is_some()
}

/// The kind's library out of the binary as a path (`/proc/self/fd/N`, which a child process that inherits the
/// descriptor opens too: `ldd` can check it), None when this binary has none or NS_LIB_FROM_DISK=1
pub fn embedded_path(kind: &str) -> Option<PathBuf> {
    if !has_embedded(kind) {
        return None;
    }
    materialize(&lib_file(&format!("nextcuda-{kind}"))).ok()
}

/// The process's environment into the C runtime's copy, which the kernels' `getenv` reads. On Windows the C runtime
/// keeps its own table, filled at start: a variable the program sets later (a card's preset, an --opt-NAME) is not in
/// it until put there (`_wputenv_s`; the kernels are built against the shared C runtime, /MD, so this one table is
/// theirs). Elsewhere `getenv` reads the process's environment itself: nothing to do.
pub fn sync_env() {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        extern "C" {
            fn _wputenv_s(name: *const u16, value: *const u16) -> c_int;
        }
        for (k, v) in std::env::vars_os() {
            let k: Vec<u16> = k.encode_wide().chain(Some(0)).collect();
            let v: Vec<u16> = v.encode_wide().chain(Some(0)).collect();
            // SAFETY: two NUL-terminated wide strings.
            unsafe { _wputenv_s(k.as_ptr(), v.as_ptr()) };
        }
    }
}

/// The CUDA libraries a packaged program brings (`cuda/` beside the executable: cuBLAS's - cublasLt first, cublas
/// after it), loaded before the kernel library so that its imports of them are found already loaded; nothing when
/// there is no such folder (the system's then: the CUDA toolkit's, on the library path / PATH)
fn preload_cuda() {
    let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("cuda"))) else { return };
    let Ok(rd) = std::fs::read_dir(&dir) else { return };
    let mut libs: Vec<PathBuf> = rd.flatten().map(|e| e.path())
        .filter(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.contains(".so") || n.ends_with(".dll") })).collect();
    // cublasLt before cublas (cublas imports it), the rest by name
    libs.sort_by_key(|p| { let n = p.file_name().unwrap().to_string_lossy().to_lowercase(); (!n.contains("cublaslt"), n) });
    for p in libs {
        if let Err(e) = dl::open(&p, true) {
            eprintln!("[nextcuda: {e}]");
        }
    }
}

impl Api {
    /// A kind's kernel library (`libnextcuda-<kind>.so`: "llm", "image", "video"): `NEXTCUDA_LIB` when set, else the
    /// copy inside the binary (unless NS_LIB_FROM_DISK=1), else the library beside the executable, else in `dist/` of
    /// the working directory.
    pub fn load(kind: &str) -> Result<Api, String> {
        sync_env();
        preload_cuda();
        let name = lib_file(&format!("nextcuda-{kind}"));
        if std::env::var_os("NEXTCUDA_LIB").is_none() && !from_disk() {
            if let Some(api) = Api::load_embedded(&name)? {
                return Ok(api);
            }
        }
        let p = std::env::var_os("NEXTCUDA_LIB").map(PathBuf::from).or_else(|| {
            let exe = std::env::current_exe().ok()?;
            let beside = exe.parent()?.join(&name);
            beside.exists().then_some(beside)
        });
        Api::load_from(&p.unwrap_or_else(|| PathBuf::from("dist").join(&name)))
    }

    /// The kind's library out of the binary (None when this binary has none), as an anonymous memory file opened by its
    /// /proc/self/fd path
    fn load_embedded(name: &str) -> Result<Option<Api>, String> {
        if embedded(name).is_none() {
            return Ok(None);
        }
        let p = materialize(name)?;
        let dir = std::env::var_os("NS_SILO_DIR").map(PathBuf::from).and_then(|d| d.parent().map(Path::to_path_buf))
            .or_else(|| std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))).unwrap_or_else(|| PathBuf::from("dist"));
        Api::load_at(&p, PathBuf::from(format!("{name} (in the binary)")), dir).map(Some)
    }

    pub fn load_from(path: &Path) -> Result<Api, String> {
        let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        Api::load_at(path, path.to_path_buf(), dir)
    }

    #[allow(clippy::missing_transmute_annotations)] // the target type is each field's, from ns.h
    fn load_at(path: &Path, shown: PathBuf, dir: PathBuf) -> Result<Api, String> {
        let h = dl::open(path, true)?;
        macro_rules! sym {
            ($n:literal) => {{
                let n = CString::new($n).unwrap();
                // a symbol lookup in the handle above; the pointer is checked and has ns.h's signature.
                let p = dl::sym(h, &n);
                if p.is_null() {
                    return Err(format!("{}: no symbol {}", path.display(), $n));
                }
                // SAFETY: the declaration in ns.h is the field's type.
                unsafe { std::mem::transmute::<*mut c_void, _>(p) }
            }};
        }
        Ok(Api {
            handle: h,
            path: shown,
            dir,
            last_error: sym!("ns_last_error"),
            version: sym!("ns_version"),
            gpu_count: sym!("ns_gpu_count"),
            gpu_name: sym!("ns_gpu_name"),
            gpu_pci: sym!("ns_gpu_pci"),
            gpu_units: sym!("ns_gpu_units"),
            gpu_cc: sym!("ns_gpu_cc"),
            gpu_props: {
                let n = CString::new("ns_gpu_props").unwrap();
                // a symbol lookup in the handle above; null (an older library) is kept as None.
                let p = dl::sym(h, &n);
                // SAFETY: the declaration in ns.h is the field's type.
                (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int, *mut u64, *mut c_int) -> c_int>(p) })
            },
            gpu_open: sym!("ns_gpu_open"),
            gpu_close: sym!("ns_gpu_close"),
            gpu_queue: sym!("ns_gpu_queue"),
            gpu_memory: sym!("ns_gpu_memory"),
            alloc: sym!("ns_alloc"),
            free: sym!("ns_free"),
            alloc_host: sym!("ns_alloc_host"),
            free_host: sym!("ns_free_host"),
            copy_to: sym!("ns_copy_to"),
            copy_from: sym!("ns_copy_from"),
            copy_dev: sym!("ns_copy_dev"),
            copy_2d: sym!("ns_copy_2d"),
            mark: sym!("ns_mark"),
            stream_copy: sym!("ns_stream_copy"),
            await_: sym!("ns_await"),
            ticket_wait: sym!("ns_ticket_wait"),
            capture_begin: sym!("ns_capture_begin"),
            capture_launch: sym!("ns_capture_launch"),
            capture_abort: sym!("ns_capture_abort"),
            stamp: sym!("ns_stamp"),
            elapsed: sym!("ns_elapsed"),
            fill: sym!("ns_fill"),
            sync: sym!("ns_sync"),
            copy_peer: sym!("ns_copy_peer"),
            copy_peer_async: sym!("ns_copy_peer_async"),
        })
    }

    /// Where the library was opened from (a name and "in the binary" for an embedded one)
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// A symbol of the library by name (null when it has none): an engine's own ABI (`kernels/<kind>/<arch>`) is
    /// bound by its crate, not here.
    pub fn symbol(&self, name: &str) -> *mut c_void {
        let Ok(n) = CString::new(name) else { return std::ptr::null_mut() };
        dl::sym(self.handle, &n)
    }

    /// A model's silo (`<the library's directory>/silo/libnextcuda-<arch>.so` - beside the executable for a library
    /// out of the binary -, or `NS_SILO_DIR`): kernels tuned for that one model, built from
    /// `kernels/<kind>/<arch>/silo/`, opened on demand. None when there is none or `NS_SILO=0` (the shared kernels
    /// then); an error when the file is there but does not open.
    pub fn silo(&self, arch: &str) -> Result<Option<Silo>, String> {
        if std::env::var("NS_SILO").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        // a model card's silo: NS_SILO_NAME another silo of this engine's ABI (default: the architecture's own),
        // NS_SILO_REQUIRED=1 no load without it (not the shared kernels)
        let name = self.silo_name(arch);
        let required = std::env::var("NS_SILO_REQUIRED").is_ok_and(|v| v == "1");
        // the binary's own copy (a single-model binary carries its silo), unless NS_SILO_DIR or NS_LIB_FROM_DISK=1
        let inside = format!("silo/{}", lib_file(&format!("nextcuda-{name}")));
        if !from_disk() && std::env::var_os("NS_SILO_DIR").is_none() && embedded(&inside).is_some() {
            let p = materialize(&inside)?;
            // its undefined symbols (the shared part's ns_fail ...) resolve against the kind's library, opened before it
            let h = dl::open(&p, true)?;
            return Ok(Some(Silo { handle: h, path: PathBuf::from(format!("{inside} (in the binary)")), variant: None }));
        }
        let dir = self.silo_dir();
        let path = dir.join(lib_file(&format!("nextcuda-{name}")));
        if !path.exists() {
            if required {
                return Err(format!("{}: the model's silo is not built (NS_SILO_REQUIRED=1; kernels/build.sh builds the silos)", path.display()));
            }
            return Ok(None);
        }
        // its undefined symbols (the shared part's ns_fail ...) resolve against the kind's library, opened before it
        let h = dl::open(&path, true)?;
        Ok(Some(Silo { handle: h, path, variant: None }))
    }

    /// Whether silo `name` is there to open: inside the binary (as `silo` takes it), else its file in the silo directory
    pub fn has_silo(&self, name: &str) -> bool {
        let file = lib_file(&format!("nextcuda-{name}"));
        (!from_disk() && std::env::var_os("NS_SILO_DIR").is_none() && embedded(&format!("silo/{file}")).is_some()) || self.silo_dir().join(file).exists()
    }

    /// The silo an architecture runs on: NS_SILO_NAME, else its own
    pub fn silo_name(&self, arch: &str) -> String {
        std::env::var("NS_SILO_NAME").ok().filter(|n| !n.is_empty()).unwrap_or_else(|| arch.to_string())
    }

    /// Where the silos and their variants are: NS_SILO_DIR, else silo/ beside the kind's library (or the executable)
    pub fn silo_dir(&self) -> PathBuf {
        std::env::var_os("NS_SILO_DIR").map(PathBuf::from).unwrap_or_else(|| self.dir.join("silo"))
    }

    /// The variants built of silo `name` (`<silo dir>/libnextcuda-<name>@<variant>.so`, each with its manifest
    /// `libnextcuda-<name>@<variant>.yml` beside it, `variant.rs`), by name. A library without its manifest, or with
    /// one that does not read, is an error: a variant never applies on a guess.
    pub fn silo_variants(&self, name: &str) -> Result<Vec<variant::VariantFile>, String> {
        let prefix = format!("{}@", lib_file(&format!("nextcuda-{name}")).trim_end_matches(".so").trim_end_matches(".dll"));
        let ext = if cfg!(windows) { ".dll" } else { ".so" };
        let mut out = Vec::new();
        // the binary's own (a single-model binary carries its silo's variants), as its silo: unless NS_SILO_DIR or
        // NS_LIB_FROM_DISK=1
        if !from_disk() && std::env::var_os("NS_SILO_DIR").is_none() && embedded(&format!("silo/{}", lib_file(&format!("nextcuda-{name}")))).is_some() {
            for (n, _) in LIBS.iter() {
                let Some(v) = n.strip_prefix("silo/").and_then(|r| r.strip_prefix(&prefix)).and_then(|r| r.strip_suffix(ext)) else { continue };
                let yml = format!("{}.yml", n.strip_suffix(ext).unwrap_or(n));
                let text = embedded(&yml).ok_or_else(|| format!("{n} (in the binary): no manifest {yml} beside it"))?;
                let manifest = variant::parse_manifest(&String::from_utf8_lossy(text)).map_err(|x| format!("{yml} (in the binary): {x}"))?;
                out.push(variant::VariantFile { name: v.to_string(), path: materialize(n)?, manifest });
            }
            out.sort_by(|a, b| a.name.cmp(&b.name));
            return Ok(out);
        }
        for e in std::fs::read_dir(self.silo_dir()).into_iter().flatten().flatten() {
            let f = e.file_name().to_string_lossy().into_owned();
            let Some(v) = f.strip_prefix(&prefix).and_then(|r| r.strip_suffix(ext)) else { continue };
            let yml = e.path().with_extension("yml");
            let text = std::fs::read_to_string(&yml).map_err(|x| format!("{}: {x} (a variant's manifest: kernels/build.sh copies it there)", yml.display()))?;
            let manifest = variant::parse_manifest(&text).map_err(|x| format!("{}: {x}", yml.display()))?;
            out.push(variant::VariantFile { name: v.to_string(), path: e.path(), manifest });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    /// `base` with a variant's library over it (`Silo::symbol`: the variant's op when it has one, else the base's).
    /// Opened locally: its ops have the default silo's names, and must not stand in for the default's in the
    /// process's global scope (nor the default's for its own: it is linked -Bsymbolic).
    pub fn with_variant(&self, base: &Silo, v: &variant::VariantFile) -> Result<Silo, String> {
        // its undefined symbols resolve against the kind's library (global)
        let h = dl::open(&v.path, false)?;
        Ok(Silo { handle: base.handle, path: base.path.clone(), variant: Some(VariantLib { name: v.name.clone(), handle: h, path: v.path.clone() }) })
    }

    /// What a variant's match rule reads of GPU `index` (no context is opened)
    pub fn device_info(&self, index: usize) -> Result<variant::DeviceInfo, String> {
        let i = index as c_int;
        let mut buf = [0 as c_char; 256];
        // SAFETY: buf is 256 bytes, its length passed.
        if unsafe { (self.gpu_name)(i, buf.as_mut_ptr(), buf.len()) } != 0 {
            return Err(self.error());
        }
        // SAFETY: the library wrote a NUL-terminated string into buf.
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        let (mut u, mut m) = (0, 0);
        // SAFETY: out-pointers to locals.
        if unsafe { (self.gpu_units)(i, &mut u, &mut m) } != 0 {
            return Err(self.error());
        }
        let (mut bytes, mut cc) = (0u64, 0 as c_int);
        // SAFETY: out-pointers to locals.
        let props = self.gpu_props.is_some_and(|f| unsafe { f(i, &mut bytes, &mut cc) } == 0);
        if !props {
            // (an older library: the compute capability from ns_gpu_cc, the memory not known)
            // SAFETY: an out-pointer to a local.
            if unsafe { (self.gpu_cc)(i, &mut cc) } != 0 {
                cc = 0;
            }
        }
        Ok(variant::DeviceInfo {
            index,
            name,
            units: u.max(0) as u32,
            mhz: m.max(0) as u32,
            vram_mb: props.then_some(bytes >> 20),
            cc: (cc > 0).then_some(cc as u32),
        })
    }

    /// The reason of the last failed call on this thread.
    pub fn error(&self) -> String {
        // SAFETY: ns_last_error returns a C string owned by the library, valid until the next call on this thread.
        unsafe { CStr::from_ptr((self.last_error)()) }.to_string_lossy().into_owned()
    }
}

/// A model's silo library (`Api::silo`): its tuned kernels, bound by the engine by name; with a variant
/// (`Api::with_variant`) the variant's ops over the default silo's
pub struct Silo {
    handle: *mut c_void,
    pub path: PathBuf,
    variant: Option<VariantLib>,
}

/// A silo variant's library (dist/silo/libnextcuda-<arch>@<name>.so)
struct VariantLib {
    name: String,
    handle: *mut c_void,
    path: PathBuf,
}

// SAFETY: a handle to a library that stays loaded for the process's life.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

impl Silo {
    /// A symbol of the silo by name (null when it has none): the variant's when it has one, else the default silo's
    pub fn symbol(&self, name: &str) -> *mut c_void {
        let Ok(n) = CString::new(name) else { return std::ptr::null_mut() };
        if let Some(v) = &self.variant {
            // a lookup in the variant's own handle (opened locally: its symbols, not the default silo's).
            let p = dl::sym(v.handle, &n);
            if !p.is_null() {
                return p;
            }
        }
        dl::sym(self.handle, &n)
    }

    /// The variant over the default silo (its name, its library); None for the default silo alone
    pub fn variant(&self) -> Option<(&str, &Path)> {
        self.variant.as_ref().map(|v| (v.name.as_str(), v.path.as_path()))
    }
}
