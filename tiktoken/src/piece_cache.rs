//! Thread-local memo of whole pieces → token ids, for what the shared tables
//! no longer take once they are full.
//!
//! Layout: a direct-mapped array of 16-byte slots (hash, arena offset) and an
//! arena of records `[len | n << 16] [owner lo] [owner hi] [key bytes,
//! padded to 4] [ids]`. A hit compares the 64-bit hash, then the record's
//! owner, length and bytes exactly. When the arena is full the whole cache is
//! reset. Eviction is overwrite; a slot only ever points at a complete record.
//!
//! Entries are keyed by a per-[`CoreBpe`](crate::CoreBpe) nonce, never an
//! address, so a new instance at a dropped instance's address cannot read its
//! entries.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::vocab::{FAST_KEY_MAX, hash_long};

/// Longest piece the cache keys.
pub(crate) const KEY_MAX: usize = 255;
const SLOTS: usize = 8192;
// arena size in u32 words (1 MiB)
const ARENA_WORDS: usize = 1 << 18;
const HEADER_WORDS: usize = 3;

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// A fresh owner nonce. Starts at 1.
pub(crate) fn new_cache_id() -> u64 {
    NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy, Default)]
struct Slot {
    // 0 = empty
    hash: u64,
    off: u32,
}

struct Cache {
    slots: Vec<Slot>,
    arena: Vec<u32>,
}

thread_local! {
    static CACHE: RefCell<Cache> = const {
        RefCell::new(Cache { slots: Vec::new(), arena: Vec::new() })
    };
}

#[inline(always)]
fn read_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let p = a as u128 * b as u128;
    (p as u64) ^ ((p >> 64) as u64)
}

const K0: u64 = 0x9E37_79B9_7F4A_7C15;
const K1: u64 = 0xD6E8_FEB8_6659_FD93;

/// Hash of `(owner, piece)` for a piece of up to 15 bytes, never 0.
#[inline]
fn hash_short(owner: u64, piece: &[u8]) -> u64 {
    let n = piece.len();
    debug_assert!(n <= FAST_KEY_MAX);
    let mut w = [0u8; 16];
    w[..n].copy_from_slice(piece);
    let h = fold(owner ^ K0, (n as u64) ^ K1);
    fold(h ^ read_u64(&w, 0), read_u64(&w, 8) ^ K1).wrapping_mul(K0) | 1
}

/// Hash of `(owner, piece)` for a longer piece, from its [`hash_long`],
/// which the shared tables' lookups have computed already; never 0.
#[inline(always)]
fn hash_from_long(owner: u64, long: u64) -> u64 {
    fold(long ^ K0, owner ^ K1) | 1
}

/// The slot of hash `h`: by its high bits, the low one being always set.
#[inline(always)]
fn slot_of(h: u64) -> usize {
    (h >> 40) as usize & (SLOTS - 1)
}

#[inline(always)]
fn as_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: any u32 is four valid bytes; the length is in bytes
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) }
}

impl Cache {
    #[inline]
    fn find(&self, owner: u64, piece: &[u8], h: u64) -> Option<&[u32]> {
        let slot = self.slots.get(slot_of(h))?;
        if slot.hash != h {
            return None;
        }
        let rec = &self.arena[slot.off as usize..];
        let (len, n) = ((rec[0] & 0xFFFF) as usize, (rec[0] >> 16) as usize);
        let stored = rec[1] as u64 | (rec[2] as u64) << 32;
        let key_words = len.div_ceil(4);
        let body = &rec[HEADER_WORDS..HEADER_WORDS + key_words + n];
        if len != piece.len() || stored != owner || &as_bytes(&body[..key_words])[..len] != piece {
            return None;
        }
        Some(&body[key_words..])
    }

    fn store(&mut self, owner: u64, piece: &[u8], h: u64, ids: &[u32]) {
        let key_words = piece.len().div_ceil(4);
        let need = HEADER_WORDS + key_words + ids.len();
        if self.slots.is_empty() {
            self.slots = vec![Slot::default(); SLOTS];
            // touch the first stretch of the arena now: a page fault costs
            // microseconds, and the first records of a text come in a burst
            self.arena.reserve(ARENA_WORDS / 16);
            self.arena
                .spare_capacity_mut()
                .fill(std::mem::MaybeUninit::new(0));
        }
        if self.arena.len() + need > ARENA_WORDS {
            self.arena.clear();
            self.slots.fill(Slot::default());
        }
        let off = self.arena.len();
        self.arena.resize(off + need, 0);
        let rec = &mut self.arena[off..];
        rec[0] = piece.len() as u32 | (ids.len() as u32) << 16;
        rec[1] = owner as u32;
        rec[2] = (owner >> 32) as u32;
        let (key, kept) = rec[HEADER_WORDS..].split_at_mut(key_words);
        // SAFETY: any byte is valid in a u32, and the key's words hold at
        // least `piece.len()` bytes
        unsafe {
            std::ptr::copy_nonoverlapping(piece.as_ptr(), key.as_mut_ptr().cast(), piece.len());
        }
        kept.copy_from_slice(ids);
        self.slots[slot_of(h)] = Slot {
            hash: h,
            off: off as u32,
        };
    }
}

/// Look up the piece; on a miss, `compute` merges it into the buffer and
/// returns the id count, and the result is stored. Calls `emit` with the ids
/// either way and returns what it returns.
///
/// Caller guarantees `piece.len() <= KEY_MAX` and a buffer of at least an
/// id per byte of the piece: a piece merges into no more.
#[inline]
pub(crate) fn with_ids<const M: usize, R>(
    owner: u64,
    piece: &[u8],
    compute: impl FnOnce(&mut [u32; M]) -> usize,
    emit: impl FnOnce(&[u32]) -> R,
) -> R {
    let h = if piece.len() <= FAST_KEY_MAX {
        hash_short(owner, piece)
    } else {
        hash_from_long(owner, hash_long(piece))
    };
    debug_assert!(!piece.is_empty() && piece.len() <= KEY_MAX.min(M));
    CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if let Some(ids) = cache.find(owner, piece, h) {
            return emit(ids);
        }
        let mut buf = [0u32; M];
        let n = compute(&mut buf);
        cache.store(owner, piece, h, &buf[..n]);
        emit(&buf[..n])
    })
}

/// The cached ids of a piece of more than 15 bytes whose [`hash_long`] is
/// `long`, copied to `ids`, which has room for an id per byte of the piece;
/// returns their count.
#[inline]
pub(crate) fn long_ids(owner: u64, piece: &[u8], long: u64, ids: &mut [u32]) -> Option<usize> {
    debug_assert_eq!(long, hash_long(piece));
    CACHE.with(|c| {
        let cache = c.borrow();
        let got = cache.find(owner, piece, hash_from_long(owner, long))?;
        ids[..got.len()].copy_from_slice(got);
        Some(got.len())
    })
}

/// Cache `ids` for a piece of 16 to [`KEY_MAX`] bytes whose [`hash_long`]
/// is `long`.
#[inline]
pub(crate) fn keep_long(owner: u64, piece: &[u8], long: u64, ids: &[u32]) {
    debug_assert!(long == hash_long(piece) && piece.len() <= KEY_MAX);
    let h = hash_from_long(owner, long);
    CACHE.with(|c| c.borrow_mut().store(owner, piece, h, ids));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(owner: u64, piece: &[u8], ids: &[u32], calls: &mut u32) -> Vec<u32> {
        with_ids(
            owner,
            piece,
            |buf: &mut [u32; KEY_MAX]| {
                *calls += 1;
                buf[..ids.len()].copy_from_slice(ids);
                ids.len()
            },
            <[u32]>::to_vec,
        )
    }

    #[test]
    fn hit_returns_stored_ids_per_owner() {
        let (a, b) = (new_cache_id(), new_cache_id());
        let mut calls = 0;
        assert_eq!(count(a, b"xyz", &[7, 8], &mut calls), [7, 8]);
        assert_eq!(count(a, b"xyz", &[0], &mut calls), [7, 8]);
        assert_eq!(calls, 1);
        // same bytes under another owner: its own entry
        assert_eq!(count(b, b"xyz", &[9], &mut calls), [9]);
        assert_eq!(calls, 2);
    }

    #[test]
    fn long_keys_compare_exactly() {
        let a = new_cache_id();
        let mut calls = 0;
        let mut k1 = vec![b'q'; KEY_MAX];
        let ids: Vec<u32> = (0..KEY_MAX as u32).collect();
        assert_eq!(count(a, &k1, &ids, &mut calls), ids);
        assert_eq!(count(a, &k1, &[1], &mut calls), ids);
        k1[100] = b'r';
        assert_eq!(count(a, &k1, &[1], &mut calls), [1]);
        assert_eq!(count(a, &k1[..17], &[2], &mut calls), [2]);
        assert_eq!(count(a, &k1[..16], &[3], &mut calls), [3]);
        assert_eq!(calls, 4);
    }

    #[test]
    fn a_long_piece_is_found_by_its_long_hash_too() {
        let a = new_cache_id();
        let mut calls = 0;
        let piece = "\u{4e2d}\u{6587}".repeat(9);
        let piece = piece.as_bytes();
        assert_eq!(count(a, piece, &[4, 5, 6], &mut calls), [4, 5, 6]);
        let mut got = [0u32; 64];
        assert_eq!(long_ids(a, piece, hash_long(piece), &mut got), Some(3));
        assert_eq!(got[..3], [4, 5, 6]);
        let other = "\u{6587}\u{4e2d}".repeat(9);
        let other = other.as_bytes();
        assert_eq!(long_ids(a, other, hash_long(other), &mut got), None);
        keep_long(a, other, hash_long(other), &[9]);
        assert_eq!(count(a, other, &[0], &mut calls), [9]);
        assert_eq!(calls, 1);
    }

    #[test]
    fn distinct_pieces_spread_over_all_slots() {
        let a = new_cache_id();
        let mut used = vec![false; SLOTS];
        for i in 0..20 * SLOTS {
            let (short, long) = (format!("{i}"), format!("{i:0>24}"));
            used[slot_of(hash_short(a, short.as_bytes()))] = true;
            used[slot_of(hash_from_long(a, hash_long(long.as_bytes())))] = true;
        }
        let n = used.iter().filter(|&&u| u).count();
        assert!(n > SLOTS * 99 / 100, "{n} of {SLOTS}");
    }

    #[test]
    fn full_arena_resets_and_keeps_answering() {
        let a = new_cache_id();
        let mut calls = 0;
        let ids = [5u32; 200];
        // each record is about 270 words; overflow the arena several times
        for round in 0..3u32 {
            for i in 0..2000u32 {
                let key = format!("{i:0>250}");
                let got = count(a, key.as_bytes(), &ids, &mut calls);
                assert_eq!(got, ids, "round {round} key {i}");
            }
        }
        assert!(calls >= 2000);
    }
}
