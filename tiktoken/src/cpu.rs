//! CPU features found at run time.

/// Whether the CPU has the x86-64-v3 features the hot loops are also
/// compiled for: `avx2,bmi1,bmi2,lzcnt,popcnt`.
#[inline(always)]
pub(crate) fn v3() -> bool {
    use std::arch::is_x86_feature_detected as has;
    has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt") && has!("popcnt")
}
