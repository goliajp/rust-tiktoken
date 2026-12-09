//! The x86-64-v3 builds of the hot loops, chosen at run time.

/// Whether the CPU has the x86-64-v3 features the hot loops are also
/// compiled for: `avx2,bmi1,bmi2,lzcnt,popcnt`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn v3() -> bool {
    use std::arch::is_x86_feature_detected as has;
    has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt") && has!("popcnt")
}

/// Ask for the cache line at `p` ahead of its use. Only a hint: any address
/// is fine, and nothing is read.
#[inline(always)]
pub(crate) fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch does not access memory
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast())
    };
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a prefetch does not access memory
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags, readonly))
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

/// Two out-of-line builds of an `#[inline(always)]` body, baseline and
/// x86-64-v3, behind a function that takes `V3` as a const parameter. Only
/// code that already runs as v3 passes `true`.
macro_rules! leaf {
    ($(#[$doc:meta])* fn $name:ident = $body:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn $name<const V3: bool>($($arg: $ty),*) -> $ret {
            #[allow(clippy::too_many_arguments)]
            #[inline(never)]
            fn baseline($($arg: $ty),*) -> $ret {
                $body($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            #[inline(never)]
            fn v3($($arg: $ty),*) -> $ret {
                $body($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            if V3 {
                // SAFETY: `V3` is only set on CPUs with the features
                return unsafe { v3($($arg),*) };
            }
            baseline($($arg),*)
        }
    };
}
pub(crate) use leaf;
