use bytes::BytesMut;
use std::sync::Mutex;

/// Preallocated pool of reusable request slabs.
pub struct SlabPool {
    slab_bytes: usize,
    base_count: usize,
    free: Mutex<Vec<BytesMut>>,
}

impl SlabPool {
    pub fn new(pool_mb: usize, slab_bytes: usize) -> Self {
        let slab_bytes = slab_bytes.max(4096);
        let count = ((pool_mb.max(1) * 1024 * 1024) / slab_bytes).max(1);
        let mut free = Vec::with_capacity(count);
        for _ in 0..count {
            free.push(BytesMut::with_capacity(slab_bytes));
        }
        Self {
            slab_bytes,
            base_count: count,
            free: Mutex::new(free),
        }
    }

    /// Drop unused slabs above the startup pool size.
    pub fn shrink_to_base(&self) {
        let mut free = self.free.lock().expect("slab pool");
        if free.len() > self.base_count {
            free.truncate(self.base_count);
        }
        for slab in free.iter_mut() {
            if slab.capacity() > self.slab_bytes {
                *slab = BytesMut::with_capacity(self.slab_bytes);
            }
        }
    }

    pub fn checkout(&self) -> BytesMut {
        let mut free = self.free.lock().expect("slab pool");
        free.pop()
            .unwrap_or_else(|| BytesMut::with_capacity(self.slab_bytes))
    }

    pub fn checkin(&self, mut slab: BytesMut) {
        slab.clear();
        if slab.capacity() < self.slab_bytes {
            return;
        }
        let mut free = self.free.lock().expect("slab pool");
        free.push(slab);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_checked_in_slabs() {
        let pool = SlabPool::new(1, 4096);
        let mut slab = pool.checkout();
        slab.extend_from_slice(b"abc");
        let ptr = slab.as_ptr();
        pool.checkin(slab);
        let reused = pool.checkout();
        assert_eq!(reused.as_ptr(), ptr);
        assert!(reused.is_empty());
    }
}
