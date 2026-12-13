//! Which 2- and 3-byte chars stand side by side inside some token.
//!
//! Two atoms that start whole and that no token holds next to each other
//! never end up in one part: a part grows by whole parts, so one that took
//! in both would be a token with the two chars side by side. The merges on
//! either side of such a pair are independent sequences, as at a wall char,
//! and most of a merge's lookups in CJK text ask about such pairs.
//!
//! Hash each ordered pair to one bit in a 128 KiB table. A collision can
//! only keep a run together for the exact merge to check.

const FIRST: u32 = 0x80;
const INDEX_BITS: u32 = 14;

pub(crate) struct Links(Box<[u64]>);

#[inline(always)]
fn signature(a: u32, b: u32) -> (usize, u64) {
    let hash = ((a << 16) | b).wrapping_mul(0x9e37_79b1);
    // use the top 14 bits for the word and the next six for the bit
    let index = hash >> (32 - INDEX_BITS);
    let bit = (hash >> (32 - INDEX_BITS - 6)) & 63;
    (index as usize, 1 << bit)
}

impl Links {
    pub(crate) fn new() -> Self {
        Self(vec![0; 1 << INDEX_BITS].into_boxed_slice())
    }

    pub(crate) fn add(&mut self, a: u32, b: u32) {
        let (index, mask) = signature(a, b);
        self.0[index] |= mask;
    }

    #[inline(always)]
    pub(crate) fn may_join(&self, a: u32, b: u32) -> bool {
        debug_assert!((FIRST..0x10000).contains(&a) && (FIRST..0x10000).contains(&b));
        let (index, mask) = signature(a, b);
        self.0[index] & mask != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_at_both_code_point_limits_survive_other_insertions() {
        let mut links = Links::new();
        for cp in FIRST..=0xffff {
            links.add(FIRST, cp);
            links.add(cp, 0xffff);
        }
        for cp in FIRST..=0xffff {
            assert!(links.may_join(FIRST, cp));
            assert!(links.may_join(cp, 0xffff));
        }
    }

    #[test]
    fn recorded_pairs_pass_and_most_others_do_not() {
        let mut links = Links::new();
        let cps: Vec<u32> = (0x4e00..0x4e00 + 2000).collect();
        // each char before the next one and before the one 7 further
        for (i, &a) in cps.iter().enumerate() {
            links.add(a, cps[(i + 1) % cps.len()]);
            links.add(a, cps[(i + 7) % cps.len()]);
        }
        let mut passed = 0;
        for (i, &a) in cps.iter().enumerate() {
            assert!(links.may_join(a, cps[(i + 1) % cps.len()]));
            assert!(links.may_join(a, cps[(i + 7) % cps.len()]));
            // the order matters
            passed += usize::from(links.may_join(cps[(i + 1) % cps.len()], a));
            passed += usize::from(links.may_join(a, cps[(i + 3) % cps.len()]));
        }
        assert!(passed < cps.len() / 20, "{passed}");
        assert!(!links.may_join(0x80, 0xFFFF));
    }
}
