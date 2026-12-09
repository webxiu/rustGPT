//! rng.rs —— 对应 webGPT 的 src/rng.js
//!
//! 自己写随机数生成器的原因和 JS 版一样：
//!   1. 标准库的随机数不能设种子，实验无法复现；
//!   2. 需要正态分布（权重初始化）和按概率多项式采样（生成下一个字符）。
//!
//! 算法逐位对齐 JS 版（mulberry32 + Box-Muller），
//! 所以同一个 seed 在 JS / Rust 两边会得到同样的初始化噪声序列。

pub struct Rng {
    state: u32,
}

impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng { state: seed }
    }

    /// 均匀分布 [0, 1)，算法 mulberry32
    pub fn next(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = self.state;
        t = t.wrapping_mul((t ^ (t >> 15)) | 1);
        t ^= t.wrapping_add(t.wrapping_mul((t >> 7) | 61));
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }

    /// 整数 [0, n) —— 对应 torch.randint(n, (1,))
    pub fn randint(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }

    /// 标准正态 —— 对应 torch.randn()，Box-Muller 变换
    pub fn randn(&mut self) -> f64 {
        let mut u = self.next();
        while u == 0.0 {
            u = self.next(); // log(0) 会炸
        }
        let v = self.next();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::PI * 2.0 * v).cos()
    }

    /// 正态分布 N(mean, std^2) —— 对应 torch.nn.init.normal_(t, mean, std)
    pub fn normal(&mut self, mean: f64, std: f64) -> f32 {
        (mean + std * self.randn()) as f32
    }

    /// 按概率分布抽一个下标 —— 对应 torch.multinomial(probs, 1)
    /// probs 必须已经归一化（和为 1）
    pub fn multinomial(&mut self, probs: &[f32]) -> usize {
        let r = self.next() as f32;
        let mut acc = 0f32;
        for (i, p) in probs.iter().enumerate() {
            acc += *p;
            if r < acc {
                return i;
            }
        }
        // 浮点误差兜底：返回最后一个非零概率的位置
        for i in (0..probs.len()).rev() {
            if probs[i] > 0.0 {
                return i;
            }
        }
        0
    }
}
