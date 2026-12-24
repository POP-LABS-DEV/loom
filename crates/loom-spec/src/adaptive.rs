/// Adaptive speculation depth over `K ∈ [1, 16]`.
#[derive(Clone, Debug)]
pub struct AdaptiveK {
    k: u32,
    k_min: u32,
    k_max: u32,
    alpha: f32,
    lambda: f32,
}

impl AdaptiveK {
    pub fn new(k_min: u32, k_max: u32) -> Self {
        let k_min = k_min.clamp(1, 16);
        let k_max = k_max.clamp(k_min, 16);
        Self {
            k: k_max.min(4).max(k_min),
            k_min,
            k_max,
            alpha: 1.0,
            lambda: 0.2,
        }
    }

    pub fn k(&self) -> u32 {
        self.k
    }

    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    pub fn bypass_draft(&self) -> bool {
        self.k == self.k_min && self.alpha < 0.15
    }

    /// `α_t = (1 - λ) α_{t-1} + λ · (n_accepted / K)`
    pub fn observe(&mut self, n_accepted: u32, k: u32) {
        let rate = if k == 0 {
            0.0
        } else {
            n_accepted as f32 / k as f32
        };
        self.alpha = (1.0 - self.lambda) * self.alpha + self.lambda * rate;
        if self.alpha >= 0.75 && self.k < self.k_max {
            self.k += 1;
        } else if self.alpha <= 0.35 && self.k > self.k_min {
            self.k = self.k.saturating_sub(1).max(self.k_min);
        }
        if self.alpha < 0.15 {
            self.k = self.k_min;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raises_k_on_high_acceptance() {
        let mut adaptive = AdaptiveK::new(1, 12);
        let start = adaptive.k();
        for _ in 0..8 {
            adaptive.observe(adaptive.k(), adaptive.k());
        }
        assert!(adaptive.k() > start);
        assert!(adaptive.k() <= 12);
    }

    #[test]
    fn drops_k_on_low_acceptance() {
        let mut adaptive = AdaptiveK::new(1, 12);
        for _ in 0..12 {
            adaptive.observe(0, adaptive.k().max(1));
        }
        assert_eq!(adaptive.k(), 1);
        assert!(adaptive.bypass_draft());
    }
}
