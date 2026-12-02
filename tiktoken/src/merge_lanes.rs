//! The merge of many short pieces at once, by token id.
//!
//! One piece's merge is a chain of rounds, each of which needs the previous
//! round's lookups to pick its pair. Merged alone, the chain either stalls on
//! every lookup or, written with branches, mispredicts the chosen pair on
//! most rounds of a piece the predictor has not seen. Here eight pieces are
//! in flight at once, each round is free of data-dependent branches, and a
//! lane takes the next piece as soon as its own is done, so the rounds of
//! different pieces overlap.
//!
//! A lane holds its parts by byte position: a bit mask of part starts, the
//! id of the part at each start, and the rank of each part joined with the
//! next. Position 0 is a sentinel part before the piece and position
//! `n + 1` one after it; their id is [`NO_ID`], which no pair holds, so
//! the neighbours of a merge need no bounds checks. Ranks of joined parts
//! come from [`Splits`] by the two parts' ids, which matches the
//! substring rule exactly (see `vocab::splits`).

use crate::vocab::{NO_ID, Splits, Vocab};

/// Longest piece a lane takes.
pub(crate) const LANE_MAX: usize = 15;

const LANES: usize = 8;

#[path = "merge_ranks.rs"]
mod ranks;
use ranks::RankSet;

#[derive(Clone, Copy)]
struct Lane<R> {
    ranks: R,
    // id of the part starting at each position; NO_ID at the sentinels
    ids: [u32; 32],
    // bit i: a part starts at position i (bit 0 and bit n + 1: sentinels)
    starts: u32,
    n: u32,
}

impl<R: RankSet> Lane<R> {
    #[inline(always)]
    fn new(piece: &[u8], vocab: &Vocab) -> Self {
        let n = piece.len();
        debug_assert!((2..=LANE_MAX).contains(&n));
        let mut b = [0u8; LANE_MAX + 2];
        b[..n].copy_from_slice(piece);
        let mut ids = [NO_ID; 32];
        let mut rank = [u32::MAX; 16];
        // byte i is the part at position i + 1
        for i in 0..LANE_MAX {
            let id = vocab.rank_single(b[i]);
            ids[i + 1] = if i < n { id } else { NO_ID };
            let r = vocab.rank_pair(b[i], b[i + 1]);
            rank[i + 1] = if i + 1 < n { r } else { u32::MAX };
        }
        Self {
            ranks: R::new(&rank),
            ids,
            starts: (1u32 << (n + 2)) - 1,
            n: n as u32,
        }
    }

    /// One merge; false when the piece has none left.
    #[inline(always)]
    fn step(&mut self, splits: &Splits) -> bool {
        let (k, m) = self.ranks.min_pos();
        let live = m != u32::MAX;
        let above = !0u32 << (k + 1);
        // the part after k joins it; then its successor and k's predecessor
        // are k's neighbours
        let j = (self.starts & above).trailing_zeros() as usize & 31;
        self.starts ^= (live as u32) << j;
        let nj = (self.starts & above).trailing_zeros() as usize & 31;
        let p = 31 - ((self.starts & ((1 << k) - 1)) | 1).leading_zeros() as usize;
        self.ids[k] = m;
        let rk = splits.get(m, self.ids[nj]);
        let rp = splits.get(self.ids[p], m);
        self.ranks.set(j & 15, k, rk, p, rp);
        live
    }

    /// Write the part ids to `out`; returns their count.
    #[inline(always)]
    fn out(&self, out: &mut [u32; 16]) -> usize {
        let real = self.starts & ((1 << (self.n + 1)) - 2);
        let mut c = 0;
        for (i, &id) in self.ids.iter().enumerate().take(16).skip(1) {
            out[c] = id;
            c += (real >> i & 1) as usize;
        }
        c
    }
}

/// Merge pieces of `2..=LANE_MAX` bytes: the ids of `pieces[i]` go to
/// `out[i][..counts[i]]`. The vocabulary has every byte as a token.
pub(crate) fn merge_by_id(
    pieces: &[&[u8]],
    vocab: &Vocab,
    splits: &Splits,
    out: &mut [[u32; 16]],
    counts: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::v3() {
        // SAFETY: the CPU has the features
        unsafe { merge_v3(pieces, vocab, splits, out, counts) };
        return;
    }
    merge::<ranks::Ranks>(pieces, vocab, splits, out, counts);
}

/// [`merge`] compiled for x86-64-v3 as a whole: the steps are mostly bit
/// scans and shifts, which the baseline does in more instructions.
///
/// # Safety
///
/// The CPU must support the features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn merge_v3(
    pieces: &[&[u8]],
    vocab: &Vocab,
    splits: &Splits,
    out: &mut [[u32; 16]],
    counts: &mut [u8],
) {
    merge::<ranks::Avx2Ranks>(pieces, vocab, splits, out, counts);
}

#[inline(always)]
fn merge<R: RankSet>(
    pieces: &[&[u8]],
    vocab: &Vocab,
    splits: &Splits,
    out: &mut [[u32; 16]],
    counts: &mut [u8],
) {
    let total = pieces.len();
    let first = total.min(LANES);
    let idle = Lane {
        ranks: R::new(&[u32::MAX; 16]),
        ids: [NO_ID; 32],
        starts: 0,
        n: 0,
    };
    let mut lanes = [idle; LANES];
    let mut which = [usize::MAX; LANES];
    for w in 0..first {
        lanes[w] = Lane::new(pieces[w], vocab);
        which[w] = w;
    }
    let (mut next, mut live) = (first, first);
    while live > 0 {
        for w in 0..LANES {
            if which[w] == usize::MAX || lanes[w].step(splits) {
                continue;
            }
            let i = which[w];
            counts[i] = lanes[w].out(&mut out[i]) as u8;
            if next < total {
                lanes[w] = Lane::new(pieces[next], vocab);
                which[w] = next;
                next += 1;
            } else {
                which[w] = usize::MAX;
                live -= 1;
            }
        }
    }
}
