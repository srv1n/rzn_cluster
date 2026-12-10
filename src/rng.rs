//! Random numbers: SplitMix64 and xoshiro256++ (Blackman and Vigna), with one independent stream per
//! (seed, stage, index), so results do not depend on which thread draws them.

/// SplitMix64, used to seed xoshiro256++ and to mix stream keys.
#[derive(Debug, Clone)]
pub(crate) struct SplitMix64 {
    x: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        SplitMix64 { x: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.x = self.x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.x)
    }
}

/// The SplitMix64 output function: a bijective mix of 64 bits.
pub(crate) fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// xoshiro256++.
#[derive(Debug, Clone)]
pub(crate) struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// From a raw state; an all-zero state is replaced by a fixed non-zero one.
    pub(crate) fn from_state(s: [u64; 4]) -> Self {
        if s == [0; 4] { Rng { s: [1, 2, 3, 4] } } else { Rng { s } }
    }

    /// The stream for (seed, stage, index).
    pub(crate) fn stream(seed: u64, stage: u64, index: u64) -> Self {
        let key = mix(mix(mix(seed) ^ stage.wrapping_mul(0xd6e8_feb8_6659_fd93)) ^ index);
        let mut sm = SplitMix64::new(key);
        Self::from_state([sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()])
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1) with 53 random bits.
    pub(crate) fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in [0, 1) with 24 random bits.
    #[allow(dead_code)]
    pub(crate) fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// Uniform integer in [0, n), unbiased (Lemire's method). `n` must be at least 1.
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        if n <= 1 {
            return 0;
        }
        let mut m = (self.next_u64() as u128) * (n as u128);
        if (m as u64) < n {
            let threshold = n.wrapping_neg() % n;
            while (m as u64) < threshold {
                m = (self.next_u64() as u128) * (n as u128);
            }
        }
        (m >> 64) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference output of http://xoshiro.di.unimi.it/splitmix64.c for seed 1477776061723855037, as
    /// published in the test of `rand_xoshiro`.
    #[test]
    fn splitmix64_reference() {
        let mut rng = SplitMix64::new(1477776061723855037);
        let expected: [u64; 10] = [
            1985237415132408290,
            2979275885539914483,
            13511426838097143398,
            8488337342461049707,
            15141737807933549159,
            17093170987380407015,
            16389528042912955399,
            13177319091862933652,
            10841969400225389492,
            17094824097954834098,
        ];
        for e in expected {
            assert_eq!(rng.next_u64(), e);
        }
    }

    /// Reference output of http://xoshiro.di.unimi.it/xoshiro256plusplus.c for state [1, 2, 3, 4].
    #[test]
    fn xoshiro256pp_reference() {
        let mut rng = Rng::from_state([1, 2, 3, 4]);
        let expected: [u64; 10] = [
            41943041,
            58720359,
            3588806011781223,
            3591011842654386,
            9228616714210784205,
            9973669472204895162,
            14011001112246962877,
            12406186145184390807,
            15849039046786891736,
            10450023813501588000,
        ];
        for e in expected {
            assert_eq!(rng.next_u64(), e);
        }
    }

    #[test]
    fn streams_differ_and_repeat() {
        let a: Vec<u64> = (0..4).map(|_| Rng::stream(7, 1, 0).next_u64()).collect();
        assert!(a.iter().all(|&x| x == a[0]));
        assert_ne!(Rng::stream(7, 1, 0).next_u64(), Rng::stream(7, 1, 1).next_u64());
        assert_ne!(Rng::stream(7, 1, 0).next_u64(), Rng::stream(7, 2, 0).next_u64());
        assert_ne!(Rng::stream(7, 1, 0).next_u64(), Rng::stream(8, 1, 0).next_u64());
    }

    #[test]
    fn below_is_in_range_and_roughly_uniform() {
        let mut rng = Rng::stream(1, 2, 3);
        let mut counts = [0u32; 7];
        for _ in 0..70_000 {
            counts[rng.below(7) as usize] += 1;
        }
        for c in counts {
            assert!((9_000..11_000).contains(&c), "{counts:?}");
        }
        assert_eq!(rng.below(1), 0);
        assert_eq!(rng.below(0), 0);
        for _ in 0..1000 {
            let x = rng.f64();
            assert!((0.0..1.0).contains(&x));
        }
    }
}
