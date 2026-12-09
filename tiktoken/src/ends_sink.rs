//! The windowed scan's sink for encoding with token ends: the encode sink's
//! raw-pointer writes, with each id's end offset written next to it.
//!
//! Pieces are contiguous, so the sink carries the text offset of the next
//! piece itself; the splitter's offsets may be into a padded copy of the
//! text's last bytes. A piece answered by one token ends where the piece
//! ends; the ids of any other piece get their ends from the token lengths.

use std::sync::atomic::Ordering;

use crate::encode_loop::{Engine, NO_KEY, piece_key, probe, probe_entry};
use crate::encode_sink::ROOM;
use crate::pretokenize::windowed::PieceSink;
use crate::vocab::{
    Entry, Home, HomeProbe, LONG_KEY_MAX, LongIds, Vocab, copy_ids, each_in_blocks,
};

/// `V3` as for the encode sink.
pub(crate) struct EndsSink<'e, 'v, const V3: bool> {
    engine: &'e Engine<'e>,
    home: HomeProbe<'e>,
    ids: &'v mut Vec<u32>,
    ends: &'v mut Vec<usize>,
    // where the next id and end go: past the vectors' lengths by `n`
    ip: *mut u32,
    ep: *mut usize,
    n: usize,
    // spare room at `ip` and `ep` when they were taken
    room: usize,
    // text offset of the next piece
    at: usize,
}

impl<'e, 'v, const V3: bool> EndsSink<'e, 'v, V3> {
    /// Ends are written as `base` plus the offset in the text; room for
    /// `cap` ids and ends is made up front.
    pub(crate) fn new(
        engine: &'e Engine<'e>,
        ids: &'v mut Vec<u32>,
        ends: &'v mut Vec<usize>,
        base: usize,
        cap: usize,
    ) -> Self {
        let mut sink = Self {
            engine,
            home: engine.vocab.home_probe(),
            ids,
            ends,
            ip: std::ptr::null_mut(),
            ep: std::ptr::null_mut(),
            n: 0,
            room: 0,
            at: base,
        };
        sink.reload(cap);
        sink
    }

    /// Take the `n` written ids and ends into the vectors' lengths.
    #[inline(always)]
    fn sync(&mut self) {
        // SAFETY: `n` ids and ends were written past the lengths, below the
        // capacities
        unsafe {
            self.ids.set_len(self.ids.len() + self.n);
            self.ends.set_len(self.ends.len() + self.n);
        }
        self.n = 0;
    }

    /// Make room for `need` more ids and ends past the lengths, and take the
    /// pointers.
    #[inline(always)]
    fn reload(&mut self, need: usize) {
        debug_assert_eq!(self.n, 0);
        let (il, el) = (self.ids.len(), self.ends.len());
        if self.ids.capacity() - il < need {
            self.ids.reserve(need.max(il / 2));
        }
        if self.ends.capacity() - el < need {
            self.ends.reserve(need.max(el / 2));
        }
        // SAFETY: both offsets are the lengths, within the allocations
        unsafe {
            self.ip = self.ids.as_mut_ptr().add(il);
            self.ep = self.ends.as_mut_ptr().add(el);
        }
        self.room = (self.ids.capacity() - il).min(self.ends.capacity() - el);
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, need: usize) {
        self.sync();
        self.reload(need);
    }

    pub(crate) fn finish(mut self) {
        self.sync();
    }

    /// A piece of `len` bytes that is the token `id`, for loops other than
    /// the windowed scan.
    #[inline(always)]
    pub(crate) fn token(&mut self, id: u32, len: usize) {
        if self.n == self.room {
            self.grow(ROOM);
        }
        self.at += len;
        // SAFETY: there is room for one more id and end
        unsafe {
            self.ip.add(self.n).write(id);
            self.ep.add(self.n).write(self.at);
        }
        self.n += 1;
    }

    /// A piece that the home line did not answer, for loops other than the
    /// windowed scan; `key` is its packed key, or `NO_KEY` past 15 bytes.
    #[inline(never)]
    pub(crate) fn miss(&mut self, piece: &[u8], key: (u64, u64)) {
        self.other(piece, key);
    }

    /// A piece the home line did not answer: a long piece's shared merge
    /// result when there is one, otherwise the general miss path.
    #[inline(always)]
    fn other(&mut self, piece: &[u8], key: (u64, u64)) {
        let vocab = self.engine.vocab;
        if key == NO_KEY {
            if let Some(ids) = vocab.long_ids(piece) {
                return self.long(ids, piece.len());
            }
        } else if let Some(e) = vocab.entry(key.0, key.1) {
            return self.entry(e, piece.len());
        }
        self.slow(piece, key);
    }

    /// A piece's table entry, of up to 15 ids.
    #[inline(always)]
    fn entry(&mut self, e: Entry, len: usize) {
        if self.room - self.n < ROOM {
            self.grow(ROOM);
        }
        let at = self.at;
        self.at += len;
        // SAFETY: an entry has at most 15 ids, and `write_entry` writes at
        // most two more; ROOM is more than that
        unsafe {
            self.engine.vocab.write_entry(e, self.ip.add(self.n));
            entry_ends(self.engine.vocab, e, self.ep.add(self.n), at, self.at);
        }
        self.n += e.len();
    }

    #[inline(always)]
    fn long(&mut self, ids: LongIds<'_>, len: usize) {
        let k = ids.len();
        if self.room - self.n < k + ROOM {
            self.grow(k + ROOM);
        }
        let at = self.at;
        self.at += len;
        let vocab = self.engine.vocab;
        // SAFETY: room for `k` ids and ends was made above, with ROOM to
        // spare for the up to 7 ends written past them, and the table has 8
        // bytes readable past the last end
        unsafe {
            copy_ids(ids.as_ptr(), self.ip.add(self.n), k);
            let ep = self.ep.add(self.n);
            let Some(src) = vocab.long_ends(&ids) else {
                // the first time an encode with ends meets this piece
                piece_ends(vocab, ids.as_ptr(), ep, k, at, self.at);
                let mut ends = [0u8; LONG_KEY_MAX];
                let e = ends.as_mut_ptr();
                // a long piece has at most LONG_KEY_MAX ids
                each_in_blocks(k, |j| *e.add(j) = (*ep.add(j) - at) as u8);
                vocab.keep_long_ends(&ids, &ends[..k]);
                self.n += k;
                return;
            };
            let mut j = 0;
            loop {
                for l in 0..8 {
                    let x = (*src.add(j + l)).load(Ordering::Relaxed);
                    ep.add(j + l).write(at + x as usize);
                }
                j += 8;
                if j >= k {
                    break;
                }
            }
            debug_assert_eq!(*ep.add(k - 1), self.at);
        }
        self.n += k;
    }

    /// The ids of a piece that the shared tables were found not to hold, and
    /// their ends; every caller looked first, so the miss path does not look
    /// again.
    #[inline(never)]
    fn slow(&mut self, piece: &[u8], key: (u64, u64)) {
        let at = self.at;
        self.at += piece.len();
        if piece.len() <= LONG_KEY_MAX {
            if self.room - self.n < piece.len() + ROOM {
                self.grow(piece.len() + ROOM);
            }
            // SAFETY: room for an id and an end per byte of the piece was
            // made above
            let (ip, ep) = unsafe { (self.ip.add(self.n), self.ep.add(self.n)) };
            // SAFETY: as above
            if let Some(k) = unsafe { self.engine.unheld_ends(piece, key, ip, ep, at) } {
                self.n += k;
                // SAFETY: the last end was written above
                debug_assert_eq!(unsafe { *ep.add(k - 1) }, self.at);
                return;
            }
        }
        // the thread-local cache's ids, or a piece too long for it
        self.sync();
        let k = self.ids.len();
        self.engine.encode_unheld(piece, key, self.ids);
        let mut e = at;
        for &id in &self.ids[k..] {
            e += self.engine.vocab.token_len(id);
            self.ends.push(e);
        }
        debug_assert_eq!(e, self.at);
        self.reload(ROOM);
    }
}

/// Write the ends of `k` ids at `ip`, the ids of the piece `at..end`, at `ep`.
///
/// # Safety
///
/// `k >= 1`, `k` ids are readable at `ip`, and `k` ends writable at `ep`.
#[inline(always)]
unsafe fn piece_ends(
    vocab: &Vocab,
    ip: *const u32,
    ep: *mut usize,
    k: usize,
    at: usize,
    end: usize,
) {
    let mut e = at;
    // SAFETY: passed on from the caller
    unsafe {
        for j in 0..k - 1 {
            e += vocab.token_len(*ip.add(j));
            ep.add(j).write(e);
        }
        ep.add(k - 1).write(end);
    }
}

/// [`piece_ends`] of an entry's ids, read from the entry rather than from
/// the output just written, and without a loop for up to three ids.
///
/// # Safety
///
/// `max(3, e.len())` ends are writable at `ep`.
#[inline(always)]
unsafe fn entry_ends(vocab: &Vocab, e: Entry, ep: *mut usize, at: usize, end: usize) {
    let k = e.len();
    // SAFETY: passed on from the caller
    unsafe {
        if !e.is_inline() {
            return piece_ends(vocab, vocab.entry_ids(e), ep, k, at, end);
        }
        // the second id is looked up only when there are three
        let i0 = e.first();
        let i1 = if k == 3 { e.rest() as u32 } else { i0 };
        let e0 = at + vocab.token_len(i0);
        let e1 = e0 + vocab.token_len(i1);
        ep.write(if k == 1 { end } else { e0 });
        ep.add(1).write(if k == 2 { end } else { e1 });
        ep.add(2).write(end);
    }
}

crate::cpu::leaf! {
    /// Writes the ids and ends of consecutive pieces `offs[i]..offs[i + 1]`
    /// from `i` on while the table answers them with a token or an inline
    /// entry, after `n` ids at `ip` and ends at `ep`; a buffer offset `x` is the
    /// text offset `x + delta`. Stops at the first piece it does not answer, and
    /// returns that piece's index (`offs.len() - 1` when all are done), the new
    /// count, the piece's key and its entry if it has one. A leaf, so the loop
    /// keeps everything in registers; pointers rather than indices, and each
    /// piece's end carried over as the next one's start.
    fn ends_hits = hits(
        vocab: &Vocab,
        home: HomeProbe<'_>,
        buf: &[u8],
        start: usize,
        offs: &[u16],
        i: usize,
        ip: *mut u32,
        ep: *mut usize,
        n: usize,
        delta: usize,
    ) -> (usize, usize, (u64, u64), Option<Entry>)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn hits(
    vocab: &Vocab,
    home: HomeProbe<'_>,
    buf: &[u8],
    start: usize,
    offs: &[u16],
    i: usize,
    ip: *mut u32,
    ep: *mut usize,
    n: usize,
    delta: usize,
) -> (usize, usize, (u64, u64), Option<Entry>) {
    if i + 1 >= offs.len() {
        return (i, n, NO_KEY, None);
    }
    let base = offs.as_ptr();
    // SAFETY: i + 1 < offs.len(), and `last` is the last offset
    let (mut o, last, mut a) = unsafe { (base.add(i), base.add(offs.len() - 1), *base.add(i)) };
    // SAFETY: `n` ids and ends were written below the room
    let (mut pi, mut pe) = unsafe { (ip.add(n), ep.add(n)) };
    let done = |o: *const u16, pi: *mut u32| {
        // SAFETY: both pointers lie in the allocations they started in
        unsafe { (o.offset_from(base) as usize, pi.offset_from(ip) as usize) }
    };
    let text = start.wrapping_add(delta);
    while o < last {
        // SAFETY: o < last, so o + 1 is in bounds
        let b = unsafe { *o.add(1) };
        let Some((lo, hi)) = piece_key(buf, start + a as usize, start + b as usize) else {
            let (i, n) = done(o, pi);
            return (i, n, NO_KEY, None);
        };
        let found = match home.lookup(lo, hi) {
            Home::Miss => home.lookup_chain(lo, hi),
            h => h,
        };
        let end = text.wrapping_add(b as usize);
        // SAFETY (writes): the caller made room for three ids and ends per
        // piece
        match found {
            Home::Token(id) => unsafe {
                pi.write(id);
                pe.write(end);
                pi = pi.add(1);
                pe = pe.add(1);
            },
            Home::Derived(e) if e.is_inline() => unsafe {
                vocab.write_entry(e, pi);
                entry_ends(vocab, e, pe, text.wrapping_add(a as usize), end);
                pi = pi.add(e.len());
                pe = pe.add(e.len());
            },
            Home::Derived(e) => {
                let (i, n) = done(o, pi);
                return (i, n, NO_KEY, Some(e));
            }
            Home::Miss => {
                let (i, n) = done(o, pi);
                return (i, n, (lo, hi), None);
            }
        }
        a = b;
        // SAFETY: o < last
        o = unsafe { o.add(1) };
    }
    let (i, n) = done(o, pi);
    (i, n, NO_KEY, None)
}

impl<const V3: bool> PieceSink for EndsSink<'_, '_, V3> {
    #[inline(always)]
    fn window(&mut self) {
        if self.room - self.n < ROOM {
            self.grow(ROOM);
        }
    }

    #[inline(never)]
    fn pieces(&mut self, buf: &[u8], start: usize, offs: &[u16]) {
        let last = offs.len() - 1;
        // the text offset of a buffer offset `x` is `x + delta`
        let delta = self.at.wrapping_sub(start + offs[0] as usize);
        let vocab = self.engine.vocab;
        let home = self.home;
        let mut i = 0;
        while i < last {
            let left = last - i;
            if self.room - self.n < 3 * left.min(16) {
                self.grow(3 * left);
            }
            let stop = i + left.min((self.room - self.n) / 3);
            let batch = &offs[..=stop];
            let (at, n, key, entry) = ends_hits::<V3>(
                vocab, home, buf, start, batch, i, self.ip, self.ep, self.n, delta,
            );
            i = at;
            self.n = n;
            self.at = (start + offs[i] as usize).wrapping_add(delta);
            if i < stop {
                let piece = &buf[start + offs[i] as usize..start + offs[i + 1] as usize];
                match entry {
                    Some(e) => self.entry(e, piece.len()),
                    // a short piece's chain was walked: it is not in the table
                    None if key != NO_KEY => self.slow(piece, key),
                    None => self.other(piece, key),
                }
                i += 1;
            }
        }
    }

    #[inline(always)]
    fn piece(&mut self, buf: &[u8], start: usize, end: usize) {
        match probe(&self.home, buf, start, end) {
            Ok(id) => {
                debug_assert!(self.n < self.room);
                self.at += end - start;
                // SAFETY: `window` left room for every piece of the window,
                // and `slow` restores that room
                unsafe {
                    self.ip.add(self.n).write(id);
                    self.ep.add(self.n).write(self.at);
                }
                self.n += 1;
            }
            Err(key) => self.other(&buf[start..end], key),
        }
    }

    #[inline(always)]
    fn dense_ahead(&self, buf: &[u8], start: usize, end: usize) {
        crate::encode_loop::ahead(self.engine.vocab, buf, start, end);
    }

    #[inline(always)]
    fn dense_piece(&mut self, buf: &[u8], start: usize, end: usize) {
        match probe_entry(self.engine.vocab, buf, start, end) {
            Ok(e) => {
                debug_assert!(self.n + 15 <= self.room);
                let k = e.len();
                let at = self.at;
                self.at += end - start;
                // SAFETY: `window` came right before and left room for 64
                // ids, and a piece of up to 15 bytes has at most 15
                unsafe {
                    let vocab = self.engine.vocab;
                    vocab.write_entry(e, self.ip.add(self.n));
                    entry_ends(vocab, e, self.ep.add(self.n), at, self.at);
                }
                self.n += k;
            }
            Err(NO_KEY) => self.other(&buf[start..end], NO_KEY),
            // `probe_entry` walked the chain: the table does not hold it
            Err(key) => self.slow(&buf[start..end], key),
        }
    }
}
