//! Thread-safe lazy read cache (`Sync` under `&self`, zero-sync clear on `&mut self`).
//!
//! Models store derived read-only factors (such as Cholesky factors or scalar
//! level offsets) inside `#[serde(skip)]` fields. After `restore()`, those
//! scratch caches start empty; [`OnceCache`] populates them at most once on the
//! first immutable read (`&self`, e.g. concurrent `predict()` calls) and clears
//! them without atomic synchronization on `&mut self` mutations.

use std::fmt;
use std::sync::OnceLock;

/// A `Sync`-safe lazy cache transparent to equality and cloning.
///
/// - [`Self::get_or_init`] computes and caches `T` at most once under `&self`.
/// - [`Self::clear`] drops any cached value on `&mut self` (`OnceLock::take`).
/// - [`Clone`] returns an empty cache so cloned models never carry stale scratch.
/// - [`PartialEq`] always returns `true`, matching `#[serde(skip)]` scratch semantics.
pub(crate) struct OnceCache<T>(OnceLock<T>);

impl<T> OnceCache<T> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self(OnceLock::new())
    }

    #[inline]
    pub(crate) fn get_or_init(&self, f: impl FnOnce() -> T) -> &T {
        self.0.get_or_init(f)
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        let _ = self.0.take();
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_populated(&self) -> bool {
        self.0.get().is_some()
    }
}

impl<T> Default for OnceCache<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Clone for OnceCache<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl<T> PartialEq for OnceCache<T> {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<T> fmt::Debug for OnceCache<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OnceCache")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::OnceCache;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn initializes_once_reuses_and_clears_cleanly() {
        assert_send_sync::<OnceCache<Vec<f64>>>();

        let mut cache: OnceCache<u64> = OnceCache::default();
        assert!(!cache.is_populated());

        let calls = AtomicUsize::new(0);
        assert_eq!(
            *cache.get_or_init(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                42
            }),
            42
        );
        assert!(cache.is_populated());
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Second call reuses the cached value without re-running the initializer.
        assert_eq!(
            *cache.get_or_init(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                99
            }),
            42
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // Cloning never carries cached scratch.
        let cloned = cache.clone();
        assert!(!cloned.is_populated());
        assert_eq!(*cloned.get_or_init(|| 7), 7);

        // PartialEq is transparent to cache contents; Debug prints the wrapper name.
        assert_eq!(cache, cloned);
        assert_eq!(cache, OnceCache::new());
        assert_eq!(format!("{cache:?}"), "OnceCache");

        // `clear(&mut self)` invalidates the cache so the next read recomputes.
        cache.clear();
        assert!(!cache.is_populated());
        assert_eq!(
            *cache.get_or_init(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                123
            }),
            123
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn concurrent_reads_share_one_cached_value() {
        let cache: OnceCache<u64> = OnceCache::new();
        let inits = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let v = *cache.get_or_init(|| {
                        inits.fetch_add(1, Ordering::Relaxed);
                        777
                    });
                    assert_eq!(v, 777);
                });
            }
        });
        assert_eq!(inits.load(Ordering::Relaxed), 1);
        assert!(cache.is_populated());
    }
}
