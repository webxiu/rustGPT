//! model.rs —— 对应 webGPT 的 src/model.js（也就是 nanoGPT 的 model.py）
//!
//! 参数命名刻意和 PyTorch / JS 版保持一致（transformer.h.0.attn.c_attn.weight …），
//! 这样 Rust 训练出来的 ckpt.json 可以直接被网页版加载，反之亦然。

use crate::rng::Rng;
use crate::tensor::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelConfig {
    #[serde(default = "d_block")]
    pub block_size: usize,
    #[serde(default = "d_vocab")]
    pub vocab_size: usize,
    #[serde(default = "d_layer")]
    pub n_layer: usize,
    #[serde(default = "d_head")]
    pub n_head: usize,
    #[serde(default = "d_embd")]
    pub n_embd: usize,
    #[serde(default)]
    pub dropout: f32,
    #[serde(default = "d_bias")]
    pub bias: bool,
}

fn d_block() -> usize { 1024 }
fn d_vocab() -> usize { 50304 }
fn d_layer() -> usize { 12 }
fn d_head() -> usize { 12 }
fn d_embd() -> usize { 768 }
fn d_bias() -> bool { true }

impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig {
            block_size: 1024,
            vocab_size: 50304,
            n_layer: 12,
            n_head: 12,
            n_embd: 768,
            dropout: 0.0,
            bias: true,
        }
    }
}

#[derive(Clone, Copy)]
pub struct LinearP {
    pub w: Tid,
    pub b: Tid,
}

#[derive(Clone, Copy)]
pub struct LnP {
    pub w: Tid,
    pub b: Tid,
}

#[derive(Clone, Copy)]
pub struct BlockP {
    pub ln1: LnP,
    pub c_attn: LinearP,
    pub c_proj: LinearP,
    pub ln2: LnP,
    pub c_fc: LinearP,
    pub c_proj2: LinearP,
}

pub struct Model {
    pub cfg: ModelConfig,
    pub wte: Tid,
    pub wpe: Tid,
    pub blocks: Vec<BlockP>,
    pub ln_f: LnP,
    /// 参数节点下标（同时也是图的前 N 个节点，trim 时用）
    pub params: Vec<Tid>,
    /// 与 params 一一对应的 state_dict 名字
    pub names: Vec<String>,
    /// 用 Cell 而不是普通 bool：generate 里要临时关掉 dropout，
    /// 而 forward 又需要 &self —— 借用检查器不允许「同时改字段并 &self 调方法」
    pub training: std::cell::Cell<bool>,
}

impl Model {
    /// 对应 GPT.__init__
    pub fn new(g: &mut Graph, cfg: &ModelConfig, rng: &mut Rng) -> Model {
        assert!(
            cfg.n_embd % cfg.n_head == 0,
            "n_embd 必须能被 n_head 整除"
        );
        let c = cfg.n_embd;
        let l = cfg.n_layer;
        let v = cfg.vocab_size;

        let mut params: Vec<Tid> = Vec::new();
        let mut names: Vec<String> = Vec::new();

        // ---- token 嵌入 + 位置嵌入 ----
        let wte = new_param(g, &mut params, &mut names, "transformer.wte.weight", v, c, 0.02, rng);
        let wpe =
            new_param(g, &mut params, &mut names, "transformer.wpe.weight", cfg.block_size, c, 0.02, rng);

        // ---- n_layer 个 Block ----
        let proj_std = 0.02 / (2.0 * l as f32).sqrt(); // GPT-2：残差投影用更小的初始化
        let mut blocks = Vec::with_capacity(l);
        for i in 0..l {
            // 前缀不带结尾的点：new_ln / new_linear 自己会补，写成 "xxx." 会出现 h.0..ln_1
            let p = format!("transformer.h.{}", i);
            let ln1 = new_ln(g, &mut params, &mut names, &p, "ln_1", c, cfg.bias, rng);
            let c_attn = new_linear(
                g, &mut params, &mut names, &format!("{}.attn.c_attn", p),
                c, 3 * c, 0.02, cfg.bias, rng,
            );
            let c_proj = new_linear(
                g, &mut params, &mut names, &format!("{}.attn.c_proj", p),
                c, c, proj_std, cfg.bias, rng,
            );
            let ln2 = new_ln(g, &mut params, &mut names, &p, "ln_2", c, cfg.bias, rng);
            let c_fc = new_linear(
                g, &mut params, &mut names, &format!("{}.mlp.c_fc", p),
                c, 4 * c, 0.02, cfg.bias, rng,
            );
            let c_proj2 = new_linear(
                g, &mut params, &mut names, &format!("{}.mlp.c_proj", p),
                4 * c, c, proj_std, cfg.bias, rng,
            );
            blocks.push(BlockP { ln1, c_attn, c_proj, ln2, c_fc, c_proj2 });
        }

        // ---- 最后的 LayerNorm ----
        let ln_f = new_ln(g, &mut params, &mut names, "transformer", "ln_f", c, cfg.bias, rng);

        // lm_head 与 wte 权重共享（weight tying），所以不重复注册参数
        Model { cfg: cfg.clone(), wte, wpe, blocks, ln_f, params, names, training: std::cell::Cell::new(true) }
    }

    /// 参数量（对应 numParams；non_embedding 时扣掉位置嵌入，和 Python 一样）
    pub fn num_params(&self, g: &Graph, non_embedding: bool) -> usize {
        let mut n = 0usize;
        for &p in &self.params {
            n += g.data[p].len();
        }
        if non_embedding {
            n -= g.data[self.wpe].len();
        }
        n
    }

    pub fn n_params_nodes(&self) -> usize {
        self.params.len()
    }

    /* ---------------- 前向 ---------------- */

    /// 返回 (logits 节点, loss 节点, loss 值)；推理时 loss 节点为 NONE
    pub fn forward(
        &self,
        g: &mut Graph,
        idx: &[i32],
        b: usize,
        t: usize,
        targets: Option<&[i32]>,
        rng: &mut Rng,
    ) -> (Tid, Tid, f32) {
        let cfg = &self.cfg;
        let n = b * t;
        assert!(t <= cfg.block_size, "序列长度 {} 超过 block_size {}", t, cfg.block_size);
        let c = cfg.n_embd;

        // 1) 词嵌入 + 位置嵌入：x = wte[idx] + wpe[pos]
        let mut x = g.embedding(self.wte, idx);
        let mut pos = vec![0i32; n];
        for (i, p) in pos.iter_mut().enumerate() {
            *p = (i % t) as i32;
        }
        let pos_emb = g.embedding(self.wpe, &pos);
        x = g.add(x, pos_emb);
        x = g.dropout(x, cfg.dropout, self.training.get(), rng);

        // 2) n_layer 个 Transformer Block
        for blk in &self.blocks {
            x = self.block(g, x, blk, b, t, rng);
        }

        // 3) 最后的 LayerNorm
        x = g.layernorm(x, self.ln_f.w, self.ln_f.b, 1e-5);

        match targets {
            // 训练：所有位置都要算 logits 和交叉熵
            Some(tg) => {
                let logits = g.linear(x, self.wte, NONE); // lm_head 权重 = wte
                let (loss, val) = g.cross_entropy(logits, tg);
                (logits, loss, val)
            }
            // 推理：只需要每个样本最后一个位置（对应 Python 的 x[:, [-1], :]）
            None => {
                let mut last = vec![0f32; b * c];
                for bb in 0..b {
                    let row = (bb * t + (t - 1)) * c;
                    last[bb * c..(bb + 1) * c].copy_from_slice(&g.data[x][row..row + c]);
                }
                let x_last = g.constant(last, b, c);
                let logits = g.linear(x_last, self.wte, NONE);
                (logits, NONE, 0.0)
            }
        }
    }

    fn block(&self, g: &mut Graph, x0: Tid, blk: &BlockP, b: usize, t: usize, rng: &mut Rng) -> Tid {
        let a = self.ln(g, x0, blk.ln1);
        let a = self.attention(g, a, blk, b, t, rng);
        let x1 = g.add(x0, a);
        let m = self.ln(g, x1, blk.ln2);
        let m = self.mlp(g, m, blk, rng);
        g.add(x1, m)
    }

    fn ln(&self, g: &mut Graph, x: Tid, ln: LnP) -> Tid {
        g.layernorm(x, ln.w, ln.b, 1e-5)
    }

    /// 对应 CausalSelfAttention
    fn attention(&self, g: &mut Graph, x: Tid, blk: &BlockP, b: usize, t: usize, rng: &mut Rng) -> Tid {
        let c = self.cfg.n_embd;
        let nh = self.cfg.n_head;
        // qkv = c_attn(x) -> [N, 3C]，再按通道切成 q/k/v
        let qkv = g.linear(x, blk.c_attn.w, blk.c_attn.b);
        let q = g.slice_cols(qkv, 0, c);
        let k = g.slice_cols(qkv, c, c);
        let v = g.slice_cols(qkv, 2 * c, c);
        let y = g.attention(q, k, v, nh, b, t);
        let y = g.linear(y, blk.c_proj.w, blk.c_proj.b);
        g.dropout(y, self.cfg.dropout, self.training.get(), rng)
    }

    /// 前馈网络：Linear -> GELU -> Linear
    fn mlp(&self, g: &mut Graph, x: Tid, blk: &BlockP, rng: &mut Rng) -> Tid {
        let y = g.linear(x, blk.c_fc.w, blk.c_fc.b);
        let y = g.gelu(y);
        let y = g.linear(y, blk.c_proj2.w, blk.c_proj2.b);
        g.dropout(y, self.cfg.dropout, self.training.get(), rng)
    }

    /* ---------------- 生成 ---------------- */

    /// 自回归采样：一次生成 1 个 token 喂回输入，循环 max_new_tokens 次
    pub fn generate(
        &self,
        g: &mut Graph,
        idx: &[i32],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Vec<i32> {
        let cfg = self.cfg.clone();
        let mut tokens = idx.to_vec();
        let was_training = self.training.get();
        let was_grad = g.grad_enabled;
        // 对应 this.training = false / torch.no_grad()
        self.training.set(false);
        g.grad_enabled = false;

        let v = cfg.vocab_size;
        let mut row = vec![0f32; v];
        let n_params = self.params.len();
        for _ in 0..max_new_tokens {
            // 上下文超长就截断到 block_size（对应 idx[:, -block_size:]）
            let start = if tokens.len() > cfg.block_size { tokens.len() - cfg.block_size } else { 0 };
            let cond = tokens[start..].to_vec();
            let t = cond.len();
            let (logits, _, _) = self.forward(g, &cond, 1, t, None, rng);
            row.copy_from_slice(&g.data[logits][0..v]);
            g.trim(n_params); // 推理不建图，用完就扔

            // 1) 温度：<1 更保守，>1 更随机
            if temperature != 1.0 {
                for x in row.iter_mut() {
                    *x /= temperature;
                }
            }
            // 2) top-k：只保留概率最大的 k 个候选
            if top_k > 0 {
                top_k_filter(&mut row, top_k);
            }
            // 3) softmax -> 概率，4) 按概率抽样（对应 torch.multinomial）
            softmax_in_place(&mut row);
            let pick = rng.multinomial(&row) as i32;
            tokens.push(pick);
        }

        self.training.set(was_training);
        g.grad_enabled = was_grad;
        tokens
    }

    /* ---------------- 存取 ---------------- */

    pub fn load_state_dict(&self, g: &mut Graph, state: &std::collections::HashMap<String, Vec<f32>>) -> anyhow::Result<()> {
        for (&node, name) in self.params.iter().zip(self.names.iter()) {
            match state.get(name) {
                Some(src) if src.len() == g.data[node].len() => {
                    g.data[node].copy_from_slice(src);
                }
                Some(src) => anyhow::bail!(
                    "参数 {} 形状不匹配: checkpoint {} vs 模型 {}",
                    name,
                    src.len(),
                    g.data[node].len()
                ),
                None => anyhow::bail!("checkpoint 缺少参数: {}", name),
            }
        }
        Ok(())
    }
}

/* -------------------------------------------------------------------- */
/* 参数创建（对应 _param / _linear / _layerNorm）                          */
/* -------------------------------------------------------------------- */

fn new_param(
    g: &mut Graph,
    params: &mut Vec<Tid>,
    names: &mut Vec<String>,
    name: &str,
    rows: usize,
    cols: usize,
    init_std: f32,
    rng: &mut Rng,
) -> Tid {
    let node = g.param(rows, cols, 0.0);
    for v in g.data[node].iter_mut() {
        *v = rng.normal(0.0, init_std as f64);
    }
    params.push(node);
    names.push(name.to_string());
    node
}

fn new_linear(
    g: &mut Graph,
    params: &mut Vec<Tid>,
    names: &mut Vec<String>,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    init_std: f32,
    bias: bool,
    rng: &mut Rng,
) -> LinearP {
    // PyTorch 的 nn.Linear 权重形状是 [out, in]，这里保持一致
    let w = new_param(g, params, names, &format!("{}.weight", name), out_dim, in_dim, init_std, rng);
    let b = if bias {
        new_param(g, params, names, &format!("{}.bias", name), 1, out_dim, 0.0, rng)
    } else {
        NONE
    };
    LinearP { w, b }
}

fn new_ln(
    g: &mut Graph,
    params: &mut Vec<Tid>,
    names: &mut Vec<String>,
    prefix: &str,
    field: &str,
    ndim: usize,
    bias: bool,
    _rng: &mut Rng,
) -> LnP {
    // LayerNorm 的 γ 初始化为 1、β 为 0
    let w = g.param(1, ndim, 1.0);
    params.push(w);
    names.push(format!("{}.{}.weight", prefix, field));
    let b = if bias {
        let node = g.param(1, ndim, 0.0);
        params.push(node);
        names.push(format!("{}.{}.bias", prefix, field));
        node
    } else {
        NONE
    };
    LnP { w, b }
}
