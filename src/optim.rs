//! optim.rs —— 对应 webGPT 的 src/optim.js（AdamW + 梯度裁剪 + 学习率衰减）
//!
//! 训练的四步里，这一步最「工程」：动量、偏置修正、按维度决定要不要 weight decay。

use crate::tensor::{Graph, Tid};

pub struct AdamW {
    pub lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    t: usize,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    decay: Vec<f32>,
}

impl AdamW {
    /// 二维以上的参数（权重矩阵、embedding）做 weight decay，一维（bias / LN 的 γβ）不做
    pub fn new(
        g: &Graph,
        params: &[Tid],
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
    ) -> AdamW {
        let mut m = Vec::with_capacity(params.len());
        let mut v = Vec::with_capacity(params.len());
        let mut decay = Vec::with_capacity(params.len());
        for &p in params {
            m.push(vec![0f32; g.data[p].len()]);
            v.push(vec![0f32; g.data[p].len()]);
            let is_matrix = g.rows[p] > 1 && g.cols[p] > 1;
            decay.push(if is_matrix { weight_decay } else { 0.0 });
        }
        AdamW { lr, beta1, beta2, eps: 1e-8, t: 0, m, v, decay }
    }

    /// 对应 optimizer.step()：先解耦权重衰减，再走 Adam
    pub fn step(&mut self, g: &mut Graph, params: &[Tid]) {
        self.t += 1;
        let t = self.t as f32;
        let bc1 = 1.0 - self.beta1.powi(self.t as i32);
        let bc2 = 1.0 - self.beta2.powi(self.t as i32);
        let (lr, b1, b2, eps) = (self.lr, self.beta1, self.beta2, self.eps);

        for (i, &p) in params.iter().enumerate() {
            let wd = self.decay[i];
            if wd > 0.0 {
                for x in g.data[p].iter_mut() {
                    *x *= 1.0 - lr * wd;
                }
            }
            // 注意：这里 grad 只读、data 只写，两者是 Graph 的不同字段，可以并存
            let (data, grad, mm, vv) =
                (&mut g.data[p], &g.grad[p], &mut self.m[i], &mut self.v[i]);
            for idx in 0..data.len() {
                let gi = grad[idx];
                if gi == 0.0 && vv[idx] == 0.0 && mm[idx] == 0.0 {
                    continue; // 这个参数本轮没被用到（例如 bias=False 时不存在的层）
                }
                mm[idx] = b1 * mm[idx] + (1.0 - b1) * gi;
                vv[idx] = b2 * vv[idx] + (1.0 - b2) * gi * gi;
                let m_hat = mm[idx] / bc1;
                let v_hat = vv[idx] / bc2;
                data[idx] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
        let _ = t;
    }
}

/// 对应 clip_grad_norm：把所有参数梯度拼成一个向量，超过 max_norm 就整体缩放
pub fn clip_grad_norm(g: &mut Graph, params: &[Tid], max_norm: f32) -> f32 {
    let mut total = 0f64;
    for &p in params {
        for &v in g.grad[p].iter() {
            total += (v as f64) * (v as f64);
        }
    }
    let norm = total.sqrt() as f32;
    if norm > max_norm && norm > 0.0 {
        let ratio = max_norm / (norm + 1e-6);
        for &p in params {
            for v in g.grad[p].iter_mut() {
                *v *= ratio;
            }
        }
    }
    norm
}

#[derive(Clone, Copy, Debug)]
pub struct LrConfig {
    pub learning_rate: f32,
    pub warmup_iters: usize,
    pub lr_decay_iters: usize,
    pub min_lr: f32,
    pub decay_lr: bool,
}

/// 对应 getLr()：线性 warmup，然后余弦退火到 min_lr
pub fn get_lr(iter: usize, cfg: &LrConfig) -> f32 {
    if !cfg.decay_lr {
        return cfg.learning_rate;
    }
    if iter < cfg.warmup_iters {
        return cfg.learning_rate * (iter + 1) as f32 / cfg.warmup_iters as f32;
    }
    if iter > cfg.lr_decay_iters {
        return cfg.min_lr;
    }
    let progress = iter as f32 / cfg.lr_decay_iters as f32;
    let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * cosine
}
