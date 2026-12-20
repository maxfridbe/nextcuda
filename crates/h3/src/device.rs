//! The GPU and its memory: a context of `libh3sycl`, buffers that free themselves, tensors with a type and a shape.

use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::sys::Api;

use crate::dtype::DType;
use crate::{Error, Result};

/// A GPU as the runtime lists it.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub mem_bytes: u64,
    /// "0000:0b:00.0"; empty when the runtime cannot tell
    pub pci: String,
}

/// One GPU: the kernel library and its context (an in-order SYCL queue). Shared by reference count; the context is
/// destroyed, with everything still allocated on it, when the last holder goes.
pub struct Device {
    pub(crate) api: Api,
    pub(crate) ctx: *mut c_void,
    /// the GPU's index in `list()` (the vision tower opens the same card in a context of its own)
    pub index: usize,
    /// H3's silo on this card (`silo::bind`), with the card and the stream its kernels queue on
    silo: Option<SiloAt>,
    /// the shared kernels instead of the silo's, for now (`use_silo`: a comparison of the two in one process)
    silo_off: AtomicBool,
}

/// The silo's kernels and where they queue: this context's card and work stream
#[derive(Clone, Copy)]
pub(crate) struct SiloAt {
    pub k: crate::silo::Kernels,
    pub dev: i32,
    pub stream: *mut c_void,
}

// SAFETY: the context is a SYCL queue plus state guarded inside the library (h3sycl.h: the copy and allocation
// functions are thread-safe, errors are per thread). Kernels are queued from one thread at a time by the engine.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Device {
    /// The GPUs there are: (index, name, memory bytes, PCI address).
    pub fn list() -> Result<Vec<GpuInfo>> {
        let api = Api::load()?;
        // SAFETY: plain calls; the buffers are sized as passed.
        let n = unsafe { (api.gpu_count)() };
        if n < 0 {
            return Err(Error(api.error()));
        }
        (0..n)
            .map(|i| {
                let (mut name, mut pci, mut mem) = (vec![0u8; 256], vec![0u8; 64], 0u64);
                let rc = unsafe { (api.gpu_info)(i, name.as_mut_ptr().cast(), 256, &mut mem, pci.as_mut_ptr().cast(), 64) };
                if rc != 0 {
                    return Err(Error(api.error()));
                }
                let s = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|c| *c == 0).unwrap_or(b.len())]).into_owned();
                Ok(GpuInfo { index: i as usize, name: s(&name), mem_bytes: mem, pci: s(&pci) })
            })
            .collect()
    }

    /// Opens GPU `index` of `list()`.
    pub fn open_index(index: usize) -> Result<Arc<Device>> {
        let api = Api::load()?;
        // SAFETY: NULL is the failure.
        let ctx = unsafe { (api.open_gpu)(index as i32) };
        if ctx.is_null() {
            return Err(Error(format!("GPU {index}: {}", api.error())));
        }
        let silo = silo_at(&api, ctx, index);
        Ok(Arc::new(Device { api, ctx, index, silo, silo_off: AtomicBool::new(false) }))
    }

    /// Opens the first GPU.
    pub fn open() -> Result<Arc<Device>> {
        let api = Api::load()?;
        // SAFETY: h3s_open takes nothing and returns NULL on failure.
        let ctx = unsafe { (api.open)() };
        if ctx.is_null() {
            return Err(Error(format!("no usable GPU: {}", api.error())));
        }
        let silo = silo_at(&api, ctx, 0);
        Ok(Arc::new(Device { api, ctx, index: 0, silo, silo_off: AtomicBool::new(false) }))
    }

    /// The silo's kernels for a call on this card (None: the shared kernels)
    pub(crate) fn silo(&self) -> Option<&SiloAt> {
        self.silo.as_ref().filter(|_| !self.silo_off.load(Ordering::Relaxed))
    }

    /// Whether this card has the silo at all (`use_silo` aside)
    pub fn has_silo(&self) -> bool {
        self.silo.is_some()
    }

    /// The silo's kernels (as opened) or, with `on` false, the shared ones from the next call: the two compared in one
    /// process (`jobs::bench_silo`)
    pub fn use_silo(&self, on: bool) {
        self.silo_off.store(!on, Ordering::Relaxed);
    }

    /// A silo call's return code: whether it took the call (false: the caller runs the shared kernel)
    pub(crate) fn silo_took(&self, rc: i32) -> Result<bool> {
        match rc {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err(Error(nextcuda_core::api().map(|a| a.error()).unwrap_or_else(|e| e.0))),
        }
    }

    pub fn name(&self) -> String {
        // SAFETY: the name lives as long as the context.
        unsafe { CStr::from_ptr((self.api.device_name)(self.ctx)).to_string_lossy().into_owned() }
    }

    /// Bytes allocated through this device, and the most it will allocate.
    pub fn mem_used(&self) -> u64 {
        unsafe { (self.api.mem_used)(self.ctx) }
    }
    pub fn mem_cap(&self) -> u64 {
        unsafe { (self.api.mem_cap)(self.ctx) }
    }
    /// What the whole card has free now, every process counted; `None` when the driver cannot tell.
    pub fn mem_free(&self) -> Option<u64> {
        match unsafe { (self.api.mem_free)(self.ctx) } {
            0 => None,
            n => Some(n),
        }
    }

    /// The room for new buffers, bytes, as the device reports it (`Gpu::free_or_guess`'s rule for an nsd context):
    /// what this context may still allocate under its cap, and never more than the whole card has free now (every
    /// process counted); the card's free memory not known, the cap's rest alone. A plan asks this, never a card's size.
    pub fn free_or_guess(&self) -> u64 {
        room(self.mem_cap(), self.mem_used(), self.mem_free())
    }

    /// Device memory. Refused (an error, not a stall) when it would pass the cap.
    pub fn alloc(self: &Arc<Self>, bytes: usize) -> Result<Buf> {
        // SAFETY: plain call; NULL is the failure.
        let ptr = unsafe { (self.api.alloc)(self.ctx, bytes as u64) };
        if ptr.is_null() {
            return Err(Error(self.api.error()));
        }
        Ok(Buf { dev: self.clone(), ptr, bytes, parent: Parent::None })
    }

    /// What this card's link takes from pinned host memory, GB/s (three copies of 64 MiB, timed): a card on a narrow
    /// slot (the 3060 of nextcuda's box sits on x1: 1.6 GB/s against the 5070's 29) is a bad place to stream from.
    pub fn upload_rate(self: &Arc<Self>) -> Result<f64> {
        const N: usize = 64 << 20;
        let pin = self.alloc_pinned(N)?;
        let buf = self.alloc(N)?;
        buf.upload(0, &pin, 0, N)?;
        self.upload_wait()?;
        let t = std::time::Instant::now();
        for _ in 0..3 {
            buf.upload(0, &pin, 0, N)?;
            self.upload_wait()?;
        }
        Ok(3.0 * N as f64 / 1e9 / t.elapsed().as_secs_f64().max(1e-9))
    }

    /// Waits until everything queued has run.
    pub fn wait(&self) -> Result<()> {
        self.check(unsafe { (self.api.wait)(self.ctx) })
    }

    /// Pinned host memory, for `Buf::upload`.
    pub fn alloc_pinned(self: &Arc<Self>, bytes: usize) -> Result<Pinned> {
        // SAFETY: plain call; NULL is the failure.
        let ptr = unsafe { (self.api.alloc_host)(self.ctx, bytes as u64) };
        if ptr.is_null() {
            return Err(Error(self.api.error()));
        }
        Ok(Pinned { dev: self.clone(), ptr: ptr.cast(), bytes })
    }

    /// Waits until every `Buf::upload` queued has landed.
    pub fn upload_wait(&self) -> Result<()> {
        self.check(unsafe { (self.api.upload_wait)(self.ctx) })
    }

    /// Whether `other` is this same context (a cache tied to one context checks it).
    pub fn same(&self, other: &Device) -> bool {
        std::ptr::eq(self.ctx, other.ctx)
    }

    /// Whether the kernel library can stream blocks (`Buf::feed`)
    pub fn can_feed(&self) -> bool {
        self.api.feed.is_some()
    }

    /// The kernels queued from here on wait (on the card) for slot `slot`'s copy
    pub fn fed(&self, slot: usize) -> Result<()> {
        let f = self.api.feed.ok_or("no nsd_fed")?;
        // SAFETY: plain call on this context.
        self.check(unsafe { (f.fed)(self.ctx, slot as i32) })
    }

    /// The kernels queued so far are the last that read slot `slot`'s contents
    pub fn fed_done(&self, slot: usize) -> Result<()> {
        let f = self.api.feed.ok_or("no nsd_fed_done")?;
        // SAFETY: plain call on this context.
        self.check(unsafe { (f.done)(self.ctx, slot as i32) })
    }

    pub(crate) fn check(&self, rc: i32) -> Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(Error(self.api.error()))
        }
    }
}

/// The silo bound for card `index` (`silo::bind`), on this context's stream; None without one, or with a kernel library
/// that does not name its stream
fn silo_at(api: &Api, ctx: *mut c_void, index: usize) -> Option<SiloAt> {
    let k = crate::silo::bound(index)?;
    let (mut dev, mut stream) = (0i32, std::ptr::null_mut());
    // SAFETY: the context was just opened; the two out pointers are valid for the call.
    (unsafe { (api.gpu_stream?)(ctx, &mut dev, &mut stream) } == 0).then_some(SiloAt { k, dev, stream })
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: last holder; every Buf holds an Arc, so none is alive.
        unsafe { (self.api.destroy)(self.ctx) }
    }
}

/// A block of device memory. Freed on drop (the library waits for queued work first).
pub struct Buf {
    dev: Arc<Device>,
    ptr: *mut c_void,
    bytes: usize,
    parent: Parent,
}

/// Whose memory a `Buf` is: its own (freed on drop), a part of a shared one (kept alive by it), or borrowed (`View`: the
/// borrow keeps it)
enum Parent {
    None,
    Shared(#[allow(dead_code)] Arc<Buf>),
    Borrowed,
}

// SAFETY: a device pointer is only dereferenced by the library, on the queue.
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.dev
    }

    /// Copies host bytes to `offset`. Returns when the copy is done.
    pub fn write(&self, offset: usize, src: &[u8]) -> Result<()> {
        if offset + src.len() > self.bytes {
            return Err(Error(format!("write of {} bytes at {offset} passes a {}-byte buffer", src.len(), self.bytes)));
        }
        // SAFETY: bounds checked above; the library waits for the copy before returning.
        let rc = unsafe {
            (self.dev.api.write)(self.dev.ctx, self.ptr.cast::<u8>().add(offset).cast(), src.as_ptr().cast(), src.len() as u64)
        };
        self.dev.check(rc)
    }

    /// Copies device bytes from `offset` to the host, after everything queued before it.
    pub fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        if offset + dst.len() > self.bytes {
            return Err(Error(format!("read of {} bytes at {offset} passes a {}-byte buffer", dst.len(), self.bytes)));
        }
        // SAFETY: bounds checked above.
        let rc = unsafe {
            (self.dev.api.read)(self.dev.ctx, dst.as_mut_ptr().cast(), self.ptr.cast::<u8>().add(offset).cast_const().cast(), dst.len() as u64)
        };
        self.dev.check(rc)
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if matches!(self.parent, Parent::None) {
            // SAFETY: allocated by this device; freed once.
            unsafe { (self.dev.api.free)(self.dev.ctx, self.ptr) }
        }
    }
}

impl Buf {
    /// Bytes `[offset, offset + n)` of a shared buffer as a buffer of their own (the whole lives as long as its parts)
    pub fn part(self: &Arc<Self>, offset: usize, n: usize) -> Result<Buf> {
        if offset + n > self.bytes {
            return Err(Error(format!("{n} bytes at {offset} pass a {}-byte buffer", self.bytes)));
        }
        // SAFETY: in bounds, checked above.
        Ok(Buf { dev: self.dev.clone(), ptr: unsafe { self.ptr.cast::<u8>().add(offset).cast() }, bytes: n, parent: Parent::Shared(self.clone()) })
    }

    /// Copies all of `src` to the front of this buffer on the copy queue, in turn `slot`: after the kernels that read the
    /// slot's last contents, beside the rest (`nsd_feed`). `fed` before the first kernel that reads it, `fed_done` after
    /// the last.
    pub fn feed(&self, slot: usize, src: &Pinned) -> Result<()> {
        if src.bytes > self.bytes {
            return Err(Error(format!("{} bytes fed into a {}-byte buffer", src.bytes, self.bytes)));
        }
        let f = self.dev.api.feed.ok_or("this kernel library has no nsd_feed (kernels/build.sh)")?;
        // SAFETY: sizes checked above; both belong to this device's context (the library checks the kinds).
        self.dev.check(unsafe { (f.feed)(self.dev.ctx, slot as i32, self.ptr, src.ptr.cast_const().cast(), src.bytes as u64) })
    }

    /// Queues a copy of `src[src_off .. src_off + n]` to `offset` on the copy queue, beside the kernels; it lands only
    /// after `Device::upload_wait`, and `src` must not be written before that.
    pub fn upload(&self, offset: usize, src: &Pinned, src_off: usize, n: usize) -> Result<()> {
        if offset + n > self.bytes || src_off + n > src.bytes {
            return Err(Error(format!("upload of {n} bytes ({src_off} in a {}-byte pinned buffer, {offset} in a {}-byte one) out of bounds", src.bytes, self.bytes)));
        }
        // SAFETY: bounds checked above; both belong to this device's context (the library checks the kinds).
        let rc = unsafe {
            (self.dev.api.upload)(self.dev.ctx, self.ptr.cast::<u8>().add(offset).cast(), src.ptr.add(src_off).cast_const().cast(), n as u64)
        };
        self.dev.check(rc)
    }
}

/// Pinned host memory (`Device::alloc_pinned`): the GPU reads it by DMA at the link's full rate. Freed on drop (after
/// the uploads queued from it).
pub struct Pinned {
    dev: Arc<Device>,
    ptr: *mut u8,
    bytes: usize,
}

// SAFETY: plain host memory; the engine hands each region to one writer at a time and reads it only after
// `Device::upload_wait`.
unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl Pinned {
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
    pub fn device(&self) -> &Arc<Device> {
        &self.dev
    }
    /// A mutable view of `[off, off + n)`.
    ///
    /// # Safety
    /// No other view of these bytes may be alive, and no upload from them may be in flight.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn region(&self, off: usize, n: usize) -> &mut [u8] {
        assert!(off + n <= self.bytes, "pinned region out of bounds");
        // SAFETY: in bounds; exclusivity is the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), n) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: allocated by this device; freed once (the library waits for the uploads first).
        unsafe { (self.dev.api.free_host)(self.dev.ctx, self.ptr.cast()) }
    }
}

/// Device memory with a type and a shape (row-major).
pub struct Tensor {
    pub buf: Buf,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn new(dev: &Arc<Device>, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        Ok(Tensor { buf: dev.alloc(n * dtype.size())?, dtype, shape: shape.to_vec() })
    }

    pub fn from_bytes(dev: &Arc<Device>, dtype: DType, shape: &[usize], bytes: &[u8]) -> Result<Tensor> {
        let t = Tensor::new(dev, dtype, shape)?;
        if bytes.len() != t.buf.len() {
            return Err(Error(format!("{} bytes for a {:?} tensor of shape {:?}", bytes.len(), dtype, shape)));
        }
        t.buf.write(0, bytes)?;
        Ok(t)
    }

    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Values `[at, at + shape's)` of this tensor as a tensor of `shape` (a run of rows, or a buffer used again under
    /// another shape)
    pub fn view(&self, at: usize, shape: &[usize]) -> Result<View<'_>> {
        let (n, es) = (shape.iter().product::<usize>(), self.dtype.size());
        if at + n > self.buf.bytes / es {
            return Err(Error(format!("a view of {shape:?} at {at} of {:?}", self.shape)));
        }
        // SAFETY: in bounds, checked above; the view's lifetime keeps this tensor.
        let buf = Buf { dev: self.buf.dev.clone(), ptr: unsafe { self.buf.ptr.cast::<u8>().add(at * es).cast() }, bytes: n * es, parent: Parent::Borrowed };
        Ok(View { t: Tensor { buf, dtype: self.dtype, shape: shape.to_vec() }, of: std::marker::PhantomData })
    }

    /// Rows `[first, first + n)`
    pub fn rows(&self, first: usize, n: usize) -> Result<View<'_>> {
        let w: usize = self.shape.iter().skip(1).product();
        let mut shape = self.shape.clone();
        shape[0] = n;
        self.view(first * w, &shape)
    }

    /// Bytes per row (the product of every dimension but the first).
    pub fn row_bytes(&self) -> usize {
        self.shape.iter().skip(1).product::<usize>() * self.dtype.size()
    }

    /// Copies `rows` rows of `src` from row `src_row` into this tensor at row `dst_row`, on the device (queued).
    pub fn copy_rows(&self, dst_row: usize, src: &Tensor, src_row: usize, rows: usize) -> Result<()> {
        let rb = self.row_bytes();
        if src.dtype != self.dtype || src.row_bytes() != rb {
            return Err(Error(format!("copy_rows: {:?} {:?} into {:?} {:?}", src.dtype, src.shape, self.dtype, self.shape)));
        }
        if (dst_row + rows) * rb > self.buf.len() || (src_row + rows) * rb > src.buf.len() {
            return Err(Error(format!("copy_rows: rows {src_row}+{rows} of {:?} into {dst_row}.. of {:?}", src.shape, self.shape)));
        }
        let dev = self.buf.device();
        // SAFETY: both ranges checked to lie in their buffers.
        let rc = unsafe {
            (dev.api.copy)(dev.ctx, self.buf.ptr().cast::<u8>().add(dst_row * rb).cast(), src.buf.ptr().cast::<u8>().add(src_row * rb).cast_const().cast(), (rows * rb) as u64)
        };
        dev.check(rc)
    }

    /// The tensor's bytes, read back from the device.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut v = vec![0u8; self.buf.len()];
        self.buf.read(0, &mut v)?;
        Ok(v)
    }

    /// The tensor's values as float32, read back from the device.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        crate::dtype::bytes_to_f32(&self.to_bytes()?, self.dtype)
    }
}

/// Part of a tensor, as a tensor (`Tensor::view`)
pub struct View<'a> {
    t: Tensor,
    of: std::marker::PhantomData<&'a Tensor>,
}

impl std::ops::Deref for View<'_> {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        &self.t
    }
}

/// `Device::free_or_guess`: the cap's rest, no more than the card's free memory when the driver tells it
pub fn room(cap: u64, used: u64, card_free: Option<u64>) -> u64 {
    let rest = cap.saturating_sub(used);
    card_free.map_or(rest, |f| rest.min(f))
}

#[cfg(test)]
mod room_tests {
    use super::room;

    #[test]
    fn room_is_the_caps_rest_never_past_what_the_card_has_free() {
        const G: u64 = 1 << 30;
        assert_eq!(room(11 * G, 6 * G, Some(5 * G)), 5 * G);
        // another process holds memory on the card: its free memory is the bound
        assert_eq!(room(11 * G, 6 * G, Some(2 * G)), 2 * G);
        // the driver cannot tell: the cap's rest
        assert_eq!(room(11 * G, 6 * G, None), 5 * G);
        assert_eq!(room(4 * G, 6 * G, Some(G)), 0);
    }
}
