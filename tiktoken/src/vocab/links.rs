//! Which 2- and 3-byte chars stand side by side inside some token.
//!
//! Two atoms that start whole and that no token holds next to each other
//! never end up in one part: a part grows by whole parts, so one that took
//! in both would be a token with the two chars side by side. The merges on
//! either side of such a pair are independent sequences, as at a wall char,
//! and most of a merge's lookups in CJK text ask about such pairs.
//!
//! One word per code point from U+0080 to U+FFFF: a hashed bit for every
//! char found right after it in a token (low half) and for every char found
//! right before it (high half). A pair may join only if both halves say so;
//! a pair that is in a token always passes.

const FIRST: u32 = 0x80;

pub(crate) struct Links(Box<[u64]>);

/// The bit of `cp` in a half word.
#[inline(always)]
fn bit(cp: u32) -> u32 {
    cp.wrapping_mul(0x9E37_79B1) >> 27
}

impl Links {
    pub(crate) fn new() -> Self {
        Self(vec![0; (0x10000 - FIRST) as usize].into_boxed_slice())
    }

    /// Record that some token holds the char `a` right before the char `b`.
    pub(crate) fn add(&mut self, a: u32, b: u32) {
        self.0[(a - FIRST) as usize] |= 1 << bit(b);
        self.0[(b - FIRST) as usize] |= 1 << (32 + bit(a));
    }

    /// Whether some token may hold the char `a` right before the char `b`;
    /// both are code points of 2- or 3-byte chars.
    #[inline(always)]
    pub(crate) fn may_join(&self, a: u32, b: u32) -> bool {
        debug_assert!((FIRST..0x10000).contains(&a) && (FIRST..0x10000).contains(&b));
        // SAFETY: a 2- or 3-byte char's code point is in FIRST..0x10000
        let (after_a, before_b) = unsafe {
            (
                *self.0.get_unchecked((a - FIRST) as usize),
                *self.0.get_unchecked((b - FIRST) as usize),
            )
        };
        (after_a >> bit(b)) & (before_b >> (32 + bit(a))) & 1 != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
