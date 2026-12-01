//! Cache-line aligned memory.
//!
//! An AMX tile is 16 rows of 64 bytes. When the buffer a tile is loaded from starts on a 64-byte
//! boundary every row is exactly one cache line; when it does not, every row straddles two lines
//! and `TILELOADD` takes the slow split-line path: 18.3 ns instead of 2.8 ns per 1 KB tile on
//! Sapphire Rapids, which makes the whole 32x32 bf16 kernel 3x slower (83.7 vs 27.7 ns per
//! k-step). glibc's malloc returns large blocks 16 bytes past a line boundary, so plain
//! `Vec`s are always on the slow path. Two fixes, both used:
//!
//! * [`AVec`] - the buffers the tile kernels read (packed weights, A panels) are allocated with
//!   64-byte alignment explicitly, whatever allocator the embedding program uses;
//! * [`AlignedAlloc`] - a global allocator wrapper for the binaries that gives every allocation
//!   of 1 KB or more 64-byte alignment, so activations, scratch buffers and the row-major weight
//!   copies read with 64-byte AVX-512 loads never split a line either.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

pub const CACHE_LINE: usize = 64;

/// A fixed-capacity, zero-initialised, 64-byte aligned buffer of plain values.
pub struct AVec<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
}

// SAFETY: AVec owns its allocation exclusively, like Vec<T>.
unsafe impl<T: Copy + Send> Send for AVec<T> {}
unsafe impl<T: Copy + Sync> Sync for AVec<T> {}

impl<T: Copy> AVec<T> {
    fn layout(len: usize) -> Layout {
        let bytes = (len * std::mem::size_of::<T>()).next_multiple_of(CACHE_LINE).max(CACHE_LINE);
        Layout::from_size_align(bytes, CACHE_LINE.max(std::mem::align_of::<T>())).expect("AVec layout")
    }

    pub const fn new() -> Self {
        AVec { ptr: NonNull::dangling(), len: 0 }
    }

    /// `len` elements, all bytes zero (callers only use this for integer / float element types).
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self::new();
        }
        let layout = Self::layout(len);
        // SAFETY: layout has non-zero size
        let p = unsafe { std::alloc::alloc_zeroed(layout) } as *mut T;
        let Some(ptr) = NonNull::new(p) else { std::alloc::handle_alloc_error(layout) };
        AVec { ptr, len }
    }

    pub fn from_slice(s: &[T]) -> Self {
        let mut v = Self::zeroed(s.len());
        v.copy_from_slice(s);
        v
    }

    /// Grow to `len` elements (existing contents kept, new elements zero); never shrinks.
    pub fn grow_zeroed(&mut self, len: usize) {
        if len <= self.len {
            return;
        }
        let mut n = Self::zeroed(len);
        n[..self.len].copy_from_slice(self);
        *self = n;
    }
}

impl<T: Copy> Default for AVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> Drop for AVec<T> {
    fn drop(&mut self) {
        if self.len != 0 {
            // SAFETY: allocated in `zeroed` with the same layout
            unsafe { std::alloc::dealloc(self.ptr.as_ptr() as *mut u8, Self::layout(self.len)) };
        }
    }
}

impl<T: Copy> Deref for AVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        // SAFETY: ptr is valid for len elements (or dangling with len 0)
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> DerefMut for AVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and we hold &mut self
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

/// Stack scratch with cache-line alignment (tile stores write 64-byte rows into it).
#[repr(C, align(64))]
pub struct Aligned64<T>(pub T);

/// Global allocator wrapper: allocations of `MIN_SIZE` bytes or more get 64-byte alignment,
/// everything else goes to the system allocator unchanged.
///
/// ```ignore
/// #[global_allocator]
/// static GLOBAL: typhoon_asr_edge::aligned::AlignedAlloc = typhoon_asr_edge::aligned::AlignedAlloc;
/// ```
pub struct AlignedAlloc;

const MIN_SIZE: usize = 1024;

#[inline]
fn adjust(l: Layout) -> Layout {
    if l.size() >= MIN_SIZE && l.align() < CACHE_LINE {
        // SAFETY: 64 is a power of two and size is unchanged (already valid for a smaller alignment;
        // sizes near isize::MAX cannot be allocated anyway)
        unsafe { Layout::from_size_align_unchecked(l.size(), CACHE_LINE) }
    } else {
        l
    }
}

// SAFETY: every call is forwarded to `System` with a layout that is a pure function of the
// caller's layout, so alloc / dealloc / realloc always agree on it.
unsafe impl GlobalAlloc for AlignedAlloc {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        System.alloc(adjust(l))
    }
    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        System.alloc_zeroed(adjust(l))
    }
    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, adjust(l))
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        let old = adjust(l);
        let new = adjust(Layout::from_size_align_unchecked(new_size, l.align()));
        if old.align() == new.align() {
            return System.realloc(p, old, new_size);
        }
        // the block crosses the size threshold: move it to a block of the other alignment
        let q = System.alloc(new);
        if !q.is_null() {
            std::ptr::copy_nonoverlapping(p, q, l.size().min(new_size));
            System.dealloc(p, old);
        }
        q
    }
}

/// True when `p` sits on a cache-line boundary.
#[inline]
pub fn is_aligned<T>(p: *const T) -> bool {
    (p as usize) % CACHE_LINE == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avec_is_aligned_and_zeroed() {
        for len in [1usize, 31, 1024, 100_000] {
            let mut v: AVec<u16> = AVec::zeroed(len);
            assert!(is_aligned(v.as_ptr()));
            assert!(v.iter().all(|x| *x == 0));
            v[len - 1] = 7;
            v.grow_zeroed(len * 2 + 3);
            assert!(is_aligned(v.as_ptr()));
            assert_eq!(v[len - 1], 7);
            assert_eq!(v.len(), len * 2 + 3);
            assert!(v[len..].iter().all(|x| *x == 0));
        }
        let e: AVec<f32> = AVec::new();
        assert_eq!(e.len(), 0);
        let f = AVec::from_slice(&[1.0f32, 2.0, 3.0]);
        assert_eq!(&f[..], &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn aligned_alloc_layouts() {
        let a = AlignedAlloc;
        unsafe {
            let l = Layout::from_size_align(4096, 4).unwrap();
            let p = a.alloc(l);
            assert!(is_aligned(p));
            // grow and shrink across the threshold keep the contents
            *p = 42;
            let p = a.realloc(p, l, 100);
            assert_eq!(*p, 42);
            let l2 = Layout::from_size_align(100, 4).unwrap();
            let p = a.realloc(p, l2, 1 << 20);
            assert!(is_aligned(p));
            assert_eq!(*p, 42);
            a.dealloc(p, Layout::from_size_align(1 << 20, 4).unwrap());
        }
    }
}
