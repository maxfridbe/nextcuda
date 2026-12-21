//! Device buffers reused instead of freed: a free costs a wait for the stream and cudaFree, an allocation cudaMalloc -
//! the VAE makes hundreds of large temporaries a latent frame, and each one stopped the card. A buffer handed back goes
//! on a free list and the next request it fits takes it; the stream is in order, so work queued on the old contents
//! runs before anything queued on the new. `clear` gives the memory back.

use std::sync::{Arc, Mutex};

use nextcuda_core::{DevBuf, Gpu, Result};

pub struct Pool {
    gpu: Arc<Gpu>,
    free: Mutex<Vec<DevBuf>>,
}

/// A buffer of the pool: derefs to a view of exactly the bytes asked for; back to the pool when dropped
pub struct PBuf {
    full: Option<DevBuf>,
    v: DevBuf,
    pool: Arc<Pool>,
}

impl std::ops::Deref for PBuf {
    type Target = DevBuf;
    fn deref(&self) -> &DevBuf {
        &self.v
    }
}

impl Drop for PBuf {
    fn drop(&mut self) {
        if let Some(b) = self.full.take() {
            self.pool.free.lock().unwrap().push(b);
        }
    }
}

const GRAIN: usize = 1 << 20;

impl Pool {
    pub fn new(gpu: &Arc<Gpu>) -> Arc<Pool> {
        Arc::new(Pool { gpu: gpu.clone(), free: Mutex::new(Vec::new()) })
    }

    /// `bytes` bytes: the smallest free buffer that holds them (and is not more than twice as large), else a new one
    pub fn get(self: &Arc<Pool>, bytes: usize) -> Result<PBuf> {
        let want = bytes.max(1).div_ceil(GRAIN) * GRAIN;
        let found = {
            let mut f = self.free.lock().unwrap();
            let best = f.iter().enumerate().filter(|(_, b)| b.len >= want && b.len <= 2 * want).min_by_key(|(_, b)| b.len).map(|(i, _)| i);
            best.map(|i| f.swap_remove(i))
        };
        let full = match found {
            Some(b) => b,
            None => match DevBuf::new(&self.gpu, want) {
                Ok(b) => b,
                Err(e) => {
                    // no room: give the free buffers back and try once more
                    self.clear();
                    DevBuf::new(&self.gpu, want).map_err(|_| e)?
                }
            },
        };
        let v = full.view(0, bytes.max(1))?;
        Ok(PBuf { full: Some(full), v, pool: self.clone() })
    }

    /// The free buffers' memory back to the card
    pub fn clear(&self) {
        self.free.lock().unwrap().clear();
    }

    pub fn held(&self) -> usize {
        self.free.lock().unwrap().iter().map(|b| b.len).sum()
    }
}
