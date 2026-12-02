//! The ranks of a lane's parts: sixteen, written one at a time and searched
//! for the lowest all at once.

/// Sixteen ranks by part position.
pub(super) trait RankSet: Copy {
    fn new(r: &[u32; 16]) -> Self;

    /// The leftmost lowest rank and its position.
    fn min_pos(&self) -> (usize, u32);

    /// Set rank `j` to none, then `k` to `rk`, then `p` to `rp`.
    fn set(&mut self, j: usize, k: usize, rk: u32, p: usize, rp: u32);
}

macro_rules! storage {
    ($name:ident) => {
        #[derive(Clone, Copy)]
        #[repr(C, align(64))]
        pub(super) struct $name([u32; 16]);
    };
}

macro_rules! accessors {
    () => {
        #[inline(always)]
        fn new(r: &[u32; 16]) -> Self {
            Self(*r)
        }

        #[inline(always)]
        fn set(&mut self, j: usize, k: usize, rk: u32, p: usize, rp: u32) {
            self.0[j & 15] = u32::MAX;
            self.0[k & 15] = rk;
            self.0[p & 15] = rp;
        }
    };
}

storage!(Ranks);

#[cfg(target_arch = "aarch64")]
impl RankSet for Ranks {
    accessors!();

    #[inline(always)]
    fn min_pos(&self) -> (usize, u32) {
        use std::arch::aarch64::*;
        let p = self.0.as_ptr();
        // SAFETY: four loads of four lanes from a 16-lane array
        unsafe {
            let (a, b, c, d) = (
                vld1q_u32(p),
                vld1q_u32(p.add(4)),
                vld1q_u32(p.add(8)),
                vld1q_u32(p.add(12)),
            );
            let m = vminvq_u32(vminq_u32(vminq_u32(a, b), vminq_u32(c, d)));
            let mv = vdupq_n_u32(m);
            let ab = vcombine_u16(vmovn_u32(vceqq_u32(a, mv)), vmovn_u32(vceqq_u32(b, mv)));
            let cd = vcombine_u16(vmovn_u32(vceqq_u32(c, mv)), vmovn_u32(vceqq_u32(d, mv)));
            let bytes = vcombine_u8(vmovn_u16(ab), vmovn_u16(cd));
            // four bits per lane
            let nib = vshrn_n_u16(vreinterpretq_u16_u8(bytes), 4);
            let mask = vget_lane_u64(vreinterpret_u64_u8(nib), 0);
            ((mask.trailing_zeros() / 4) as usize & 15, m)
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
impl RankSet for Ranks {
    accessors!();

    #[inline(always)]
    fn min_pos(&self) -> (usize, u32) {
        let m = self.0.iter().fold(u32::MAX, |a, &b| a.min(b));
        let mask = self
            .0
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, &r)| acc | ((r == m) as u32) << i);
        (mask.trailing_zeros() as usize & 15, m)
    }
}

#[cfg(target_arch = "x86_64")]
storage!(Avx2Ranks);

/// Only used inside functions compiled for AVX2, on CPUs that have it.
#[cfg(target_arch = "x86_64")]
impl RankSet for Avx2Ranks {
    accessors!();

    #[inline(always)]
    fn min_pos(&self) -> (usize, u32) {
        use std::arch::x86_64::*;
        let p = self.0.as_ptr().cast::<__m256i>();
        // SAFETY: two aligned loads of eight lanes from a 16-lane array, on
        // a CPU with AVX2
        unsafe {
            let (a, b) = (_mm256_load_si256(p), _mm256_load_si256(p.add(1)));
            let m = _mm256_min_epu32(a, b);
            let m = _mm_min_epu32(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
            let m = _mm_min_epu32(m, _mm_shuffle_epi32::<0x4E>(m));
            let m = _mm_min_epu32(m, _mm_shuffle_epi32::<0xB1>(m));
            let mv = _mm256_broadcastd_epi32(m);
            let eq = |v| _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, mv))) as u32;
            let mask = eq(a) | eq(b) << 8;
            (
                mask.trailing_zeros() as usize & 15,
                _mm_cvtsi128_si32(m) as u32,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<R: RankSet>() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..20_000 {
            // few distinct values, so that ties are common; some above i32::MAX
            let mut r = [0u32; 16];
            for v in &mut r {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *v = [7, 100_000, 0x8000_0001, u32::MAX][(x >> 20) as usize % 4];
            }
            if round % 3 == 0 {
                r[..15].fill(u32::MAX);
            }
            let m = *r.iter().min().unwrap();
            let at = r.iter().position(|&v| v == m).unwrap();
            assert_eq!(R::new(&r).min_pos(), (at, m), "{r:?}");
        }
    }

    #[test]
    fn min_pos_is_the_leftmost_lowest() {
        check::<Ranks>();
        #[cfg(target_arch = "x86_64")]
        if crate::cpu::v3() {
            check::<Avx2Ranks>();
        }
    }
}
