//! What the merge may assume about each 2- and 3-byte char before it starts.
//!
//! A char that merges alone into two or more parts is a wall at an
//! occurrence where no fragment (a token covering part of the char and bytes
//! outside it, see [`Atoms`](super::Atoms)) occurs: no merge ever joins one
//! of its parts with a byte outside it, since that part would be such a
//! fragment or the whole char, which never forms. So the merge may start
//! from the char's own parts and never pair them with their neighbours; its
//! inner merges and those outside run as independent sequences, as for
//! atoms, with no condition on ranks.
//!
//! One word per code point from U+0080 to U+FFFF says whether the char is an
//! atom (with its rank), a wall and which parts it has, or neither, and
//! which of its 1- and 2-byte prefixes and suffixes some fragment shares.
//! Most occurrences then need one more test: a fragment that covers part of
//! a char and bytes before it contains the byte pair across the char's
//! start, and one that covers bytes after it the pair across its end. Each
//! pair maps to a mask of possible fragment widths at that edge.

use super::frags::{Frags, Side};
use std::collections::HashMap;

const FIRST: u32 = 0x80;
const RANK_BITS: u32 = 22;
const RANK_MASK: u32 = (1 << RANK_BITS) - 1;
const KIND_SHIFT: u32 = 24;
// kinds
const PLAIN: u32 = 0;
const ATOM: u32 = 1;
const WALL: u32 = 2;
// wall parts: every byte, the first two joined, or the last two joined
const SHAPE_SHIFT: u32 = 26;
const BYTES: u32 = 0;
const JOIN_FIRST: u32 = 1;
const JOIN_LAST: u32 = 2;
// some fragment shares the char's first byte, first two, last two, last one
const FLAGS_SHIFT: u32 = 28;
const HEAD1: u32 = 1 << FLAGS_SHIFT;
const HEAD2: u32 = 1 << 29;
const TAIL2: u32 = 1 << 30;
const TAIL1: u32 = 1 << 31;

/// How the merge may start from one char.
pub(crate) enum Start {
    /// The char as one part with this id.
    Whole(u32),
    /// Its parts as `(length, id)`, ended by a zero length; they never
    /// merge with anything outside the char.
    Wall([(u8, u32); 3]),
    /// Its bytes, like any other.
    Bytes,
}

/// The table word of one char: an atom, a wall, or neither.
#[derive(Clone, Copy)]
pub(crate) struct CharWord(u32);

impl CharWord {
    /// Neither atom nor wall: the merge starts from the char's bytes.
    #[inline(always)]
    pub(crate) fn is_plain(self) -> bool {
        self.0 & (3 << KIND_SHIFT) == PLAIN << KIND_SHIFT
    }

    /// The atom's id.
    #[inline(always)]
    pub(crate) fn atom(self) -> Option<u32> {
        (self.0 & (3 << KIND_SHIFT) == ATOM << KIND_SHIFT).then_some(self.0 & RANK_MASK)
    }

    /// A wall's parts: the id of its first two bytes joined, if they are,
    /// and of its last two joined, if they are; otherwise its bytes.
    #[inline(always)]
    pub(crate) fn joined(self) -> (Option<u32>, Option<u32>) {
        let r = self.0 & RANK_MASK;
        match (self.0 >> SHAPE_SHIFT) & 3 {
            JOIN_FIRST => (Some(r), None),
            JOIN_LAST => (None, Some(r)),
            _ => (None, None),
        }
    }
}

/// Code point of the 2- or 3-byte char at `piece[a..a + l]`, or `None` if
/// the bytes there are not one.
#[inline(always)]
pub(crate) fn cp_at(piece: &[u8], a: usize, l: usize) -> Option<u32> {
    match (l, piece.get(a..a + l)?) {
        (2, &[b0, b1]) => {
            let ok = (b0 & 0xE0 == 0xC0) & (b0 >= 0xC2) & (b1 & 0xC0 == 0x80);
            ok.then_some((u32::from(b0 & 0x1F) << 6) | u32::from(b1 & 0x3F))
        }
        (3, &[b0, b1, b2]) => cp3(b0, b1, b2),
        _ => None,
    }
}

/// Code point of a 3-byte char, or `None` if the bytes are not one.
#[inline(always)]
pub(crate) fn cp3(b0: u8, b1: u8, b2: u8) -> Option<u32> {
    let cp = (u32::from(b0 & 0x0F) << 12) | (u32::from(b1 & 0x3F) << 6) | u32::from(b2 & 0x3F);
    let ok = (b0 & 0xF0 == 0xE0) & (b1 & 0xC0 == 0x80) & (b2 & 0xC0 == 0x80) & (cp >= 0x800);
    ok.then_some(cp)
}

pub(crate) struct Walls {
    chars: Box<[u32]>,
    // byte pairs across a char edge inside some fragment: (lead byte of the
    // char it ends in, byte before) and (last byte it takes from a char,
    // byte after)
    head_pairs: Box<[u8; 16384]>,
    tail_pairs: Box<[u8; 16384]>,
    // the bytes fragments need outside the char, by the 1 or 2 bytes they
    // share with it (keys of `before` start with a lead byte, of `after`
    // with a continuation byte)
    before: Frags,
    after: Frags,
}

// The lead or continuation byte has fixed high bits on each side.
#[inline(always)]
fn edge(a: u8, b: u8) -> usize {
    ((a as usize & 63) << 8) | b as usize
}

impl Walls {
    /// `heads` and `tails` map the bytes a fragment shares with a char to
    /// the fragments; `atoms` gives each atom of 2 or 3 bytes as (code
    /// point, rank); `get` looks up a rank.
    pub(crate) fn build(
        heads: &HashMap<Vec<u8>, Vec<Box<[u8]>>>,
        tails: &HashMap<Vec<u8>, Vec<Box<[u8]>>>,
        atoms: impl Iterator<Item = (u32, u32)>,
        get: &impl Fn(&[u8]) -> Option<u32>,
    ) -> Self {
        let mut head_pairs = Box::new([0u8; 16384]);
        let mut tail_pairs = Box::new([0u8; 16384]);
        for (k, ts) in heads {
            let flag = if k.len() == 1 { HEAD1 } else { HEAD2 };
            for t in ts {
                head_pairs[edge(k[0], t[t.len() - k.len() - 1])] |= (flag >> FLAGS_SHIFT) as u8;
            }
        }
        for (k, ts) in tails {
            let flag = if k.len() == 1 { TAIL1 } else { TAIL2 };
            for t in ts {
                tail_pairs[edge(k[k.len() - 1], t[k.len()])] |= (flag >> FLAGS_SHIFT) as u8;
            }
        }
        let before = Frags::build(heads, Side::Before);
        let after = Frags::build(tails, Side::After);
        let mut keys = vec![0u64; 1024 + 4].into_boxed_slice();
        for k in heads.keys().chain(tails.keys()) {
            let i = match k[..] {
                [a] => 65536 + a as usize,
                [a, b] => (a as usize) << 8 | b as usize,
                _ => continue,
            };
            keys[i / 64] |= 1 << (i % 64);
        }
        let has = |k: &[u8]| {
            let i = if k.len() == 1 {
                65536 + k[0] as usize
            } else {
                (k[0] as usize) << 8 | k[1] as usize
            };
            keys[i / 64] >> (i % 64) & 1 != 0
        };
        let mut chars = vec![0u32; (0x10000 - FIRST) as usize].into_boxed_slice();
        let mut atom_of = vec![u32::MAX; chars.len()];
        for (cp, rank) in atoms.filter(|a| a.1 <= RANK_MASK) {
            atom_of[(cp - FIRST) as usize] = rank;
        }
        for (cp, w) in (FIRST..0x10000).zip(chars.iter_mut()) {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            let mut buf = [0u8; 3];
            let b = c.encode_utf8(&mut buf).as_bytes();
            let n = b.len();
            // Lead and continuation bytes keep head and tail keys distinct.
            let mut flags = 0;
            for (k, flag) in [(&b[..1], HEAD1), (&b[n - 1..], TAIL1)] {
                if has(k) {
                    flags |= flag;
                }
            }
            if n == 3 {
                for (k, flag) in [(&b[..2], HEAD2), (&b[1..], TAIL2)] {
                    if has(k) {
                        flags |= flag;
                    }
                }
            }
            let atom = atom_of[(cp - FIRST) as usize];
            if atom != u32::MAX {
                *w = atom | ATOM << KIND_SHIFT | flags;
                continue;
            }
            if get(b).is_some() {
                continue;
            }
            let (shape, rank) = if n == 2 {
                (BYTES, 0)
            } else {
                let r = |x: &[u8]| get(x).unwrap_or(u32::MAX);
                let (a, z) = (r(&b[..2]), r(&b[1..]));
                if a == u32::MAX && z == u32::MAX {
                    (BYTES, 0)
                } else if a <= z {
                    (JOIN_FIRST, a)
                } else {
                    (JOIN_LAST, z)
                }
            };
            if rank > RANK_MASK {
                continue;
            }
            *w = rank | WALL << KIND_SHIFT | shape << SHAPE_SHIFT | flags;
        }
        Self {
            chars,
            head_pairs,
            tail_pairs,
            before,
            after,
        }
    }

    /// The table word of a 2- or 3-byte char by code point.
    #[inline(always)]
    pub(crate) fn word(&self, cp: u32) -> CharWord {
        debug_assert!((FIRST..0x10000).contains(&cp));
        // SAFETY: a 2- or 3-byte char's code point is in FIRST..0x10000
        CharWord(*unsafe { self.chars.get_unchecked((cp - FIRST) as usize) })
    }

    /// How the merge may start from the char with code point `cp` at
    /// `piece[a..a + l]`, with `single` giving byte ids.
    #[inline(always)]
    pub(crate) fn start(
        &self,
        piece: &[u8],
        a: usize,
        l: usize,
        cp: u32,
        single: impl Fn(u8) -> u32,
    ) -> Start {
        let w = self.word(cp);
        if w.is_plain() || !self.clear(piece, a, l, w) {
            return Start::Bytes;
        }
        if let Some(r) = w.atom() {
            return Start::Whole(r);
        }
        let b = &piece[a..a + l];
        let rank = w.0 & RANK_MASK;
        Start::Wall(match ((w.0 >> SHAPE_SHIFT) & 3, l) {
            (BYTES, 2) => [(1, single(b[0])), (1, single(b[1])), (0, 0)],
            (BYTES, _) => [(1, single(b[0])), (1, single(b[1])), (1, single(b[2]))],
            (JOIN_FIRST, _) => [(2, rank), (1, single(b[2])), (0, 0)],
            _ => [(1, single(b[0])), (2, rank), (0, 0)],
        })
    }

    /// Whether no fragment occurs over the char at `piece[a..a + l]` with
    /// table word `w`, so that the word applies there.
    #[inline(always)]
    pub(crate) fn clear(&self, piece: &[u8], a: usize, l: usize, w: CharWord) -> bool {
        // testing the flags separately adds a branch for each character
        !self.crossed(piece, a, l, w.0)
    }

    /// Whether a fragment occurs over the char at `piece[a..a + l]` with
    /// table word `w`.
    #[inline(always)]
    fn crossed(&self, piece: &[u8], a: usize, l: usize, w: u32) -> bool {
        let (e, n) = (a + l, piece.len());
        // Clamp both neighbours. At a piece boundary the exact check
        // rejects any match because there is no room for outside bytes.
        let before = piece[a.saturating_sub(1)];
        let after = piece[e.min(n - 1)];
        let head = self.head_pairs[edge(piece[a], before)];
        let tail = self.tail_pairs[edge(piece[e - 1], after)];
        (head | tail) & ((w >> FLAGS_SHIFT) as u8) != 0 && self.crossed_exactly(piece, a, e, w)
    }

    #[cold]
    #[inline(never)]
    fn crossed_exactly(&self, piece: &[u8], a: usize, e: usize, w: u32) -> bool {
        (w & HEAD1 != 0 && self.before.occurs(&piece[a..a + 1], piece, a))
            || (w & HEAD2 != 0 && self.before.occurs(&piece[a..a + 2], piece, a))
            || (w & TAIL1 != 0 && self.after.occurs(&piece[e - 1..e], piece, e))
            || (w & TAIL2 != 0 && self.after.occurs(&piece[e - 2..e], piece, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_candidates_require_an_exact_fragment() {
        let [a, b, c] = [0xe4, 0xb8, 0xad]; // U+4E2D
        let heads = HashMap::from([
            (vec![a], vec![Box::<[u8]>::from([a, a])]),
            (vec![a, b], vec![Box::<[u8]>::from([1, a, b])]),
        ]);
        let tails = HashMap::from([
            (vec![c], vec![Box::<[u8]>::from([c, c])]),
            (vec![b, c], vec![Box::<[u8]>::from([b, c, 2])]),
        ]);
        let walls = Walls::build(&heads, &tails, std::iter::empty(), &|_| None);
        let w = walls.word(0x4e2d);
        // Both clamped neighbours occur in the tables at the piece ends.
        assert!(walls.clear(&[a, b, c], 0, 3, w));
        for x in 0..=255 {
            assert_eq!(walls.clear(&[x, a, b, c], 1, 3, w), x != a && x != 1);
            assert_eq!(walls.clear(&[a, b, c, x], 0, 3, w), x != c && x != 2);
        }
    }
}
