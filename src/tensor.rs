//! tensor.rs —— 对应 webGPT 的 src/tensor.js：手写「前向 + 反向传播」
//! =====================================================================
//!
//! JS 版用一个对象图（Tensor._prev + Tensor._backward 闭包）实现 autograd。
//! Rust 里没有闭包捕获 + GC 这么顺手，所以换成 **arena（扁平数组 + usize 下标）**：
//!
//!   Graph.data[i]   第 i 个节点的数据
//!   Graph.grad[i]   第 i 个节点的梯度（累加用）
//!   Graph.parents[i] 输入节点下标（最多 3 个）
//!   Graph.op[i]     「这个节点是由哪个算子产生的」—— 反向时按算子分发
//!
//! 两个好处：
//!   1. 没有 Rc<RefCell>，没有生命周期地狱，节点就是一段连续内存；
//!   2. 节点永远是「先建输入、再建输出」，所以反向只需**从大到小扫一遍下标**，
//!      连拓扑排序（JS 版那段 DFS）都省了。
//!
//! 每个算子的数学公式与 tensor.js 完全一致，可以逐行对照着读。

use crate::rng::Rng;
use rayon::prelude::*;

pub type Tid = usize;
/// 表示「这个可选输入不存在」（比如不带 bias 的 Linear）
pub const NONE: Tid = usize::MAX;

/// 反向传播需要的信息：算子类型 + 前向时缓存的中间结果
#[derive(Default)]
pub enum Op {
    #[default]
    Leaf,
    Add,
    MulScalar(f32),
    Embedding {
        idx: Vec<i32>,
    },
    Linear {
        cin: usize,
        cout: usize,
        has_bias: bool,
    },
    LayerNorm {
        cols: usize,
        has_bias: bool,
        xhat: Vec<f32>, // 归一化后的值，反向要用
        rstd: Vec<f32>, // 每行的 1/sqrt(var+eps)
    },
    Gelu,
    Attention {
        b: usize,
        t: usize,
        n_head: usize,
        hs: usize,
        probs: Vec<f32>, // 每个 (b,h,i,j) 的注意力权重
    },
    SliceCols {
        start: usize,
        count: usize,
        total: usize,
    },
    Dropout {
        mask: Vec<f32>,
    },
    CrossEntropy {
        targets: Vec<i32>,
        lse: Vec<f32>, // 每行的 log-sum-exp
        count: usize,
    },
}

pub struct Graph {
    pub data: Vec<Vec<f32>>,
    pub grad: Vec<Vec<f32>>,
    pub parents: Vec<[Tid; 3]>,
    pub op: Vec<Op>,
    pub rows: Vec<usize>,
    pub cols: Vec<usize>,
    pub req: Vec<bool>,
    dirty: Vec<bool>,
    /// 相当于 torch.no_grad()：生成/评估时关掉，不建图、不分配梯度
    pub grad_enabled: bool,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

/// 点积（行主序连续内存，编译器会自动向量化）
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        s += *x * *y;
    }
    s
}

#[inline]
fn axpy(dst: &mut [f32], src: &[f32], k: f32) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s * k;
    }
}

/// 梯度累加：node[t].grad += g（对应 JS 里的 acc(t, g)）
/// 写成自由函数，是为了能同时借用 self.data / self.grad 两个不同字段。
#[inline]
fn acc(grad: &mut [Vec<f32>], req: &[bool], dirty: &mut [bool], t: Tid, g: &[f32]) {
    if t == NONE || !req[t] {
        return;
    }
    let a = &mut grad[t];
    for (d, s) in a.iter_mut().zip(g.iter()) {
        *d += *s;
    }
    dirty[t] = true;
}

impl Graph {
    pub fn new() -> Self {
        Graph {
            data: Vec::new(),
            grad: Vec::new(),
            parents: Vec::new(),
            op: Vec::new(),
            rows: Vec::new(),
            cols: Vec::new(),
            req: Vec::new(),
            dirty: Vec::new(),
            grad_enabled: true,
        }
    }

    /// 图上有多少个节点；trim 之后应当只剩参数节点，训练循环里拿它做不变量检查
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// 丢掉所有中间激活，只保留前 keep 个节点（参数）。
    /// 训练循环每次迭代开头调用一次，等价于 JS 版靠 GC 回收上一轮的图。
    pub fn trim(&mut self, keep: usize) {
        self.data.truncate(keep);
        self.grad.truncate(keep);
        self.parents.truncate(keep);
        self.op.truncate(keep);
        self.rows.truncate(keep);
        self.cols.truncate(keep);
        self.req.truncate(keep);
        self.dirty.truncate(keep);
    }

    fn push(
        &mut self,
        data: Vec<f32>,
        rows: usize,
        cols: usize,
        req: bool,
        op: Op,
        parents: [Tid; 3],
    ) -> Tid {
        let i = self.data.len();
        let len = data.len();
        self.data.push(data);
        self.grad.push(if req { vec![0f32; len] } else { Vec::new() });
        self.parents.push(parents);
        self.op.push(op);
        self.rows.push(rows);
        self.cols.push(cols);
        self.req.push(req);
        self.dirty.push(false);
        i
    }

    /// 参数节点（可训练）
    pub fn param(&mut self, rows: usize, cols: usize, fill: f32) -> Tid {
        let n = rows * cols;
        let data = vec![fill; n];
        self.push(data, rows, cols, true, Op::Leaf, [NONE; 3])
    }

    /// 常量节点（不参与梯度）
    pub fn constant(&mut self, data: Vec<f32>, rows: usize, cols: usize) -> Tid {
        self.push(data, rows, cols, false, Op::Leaf, [NONE; 3])
    }

    pub fn zero_grad(&mut self, params: &[Tid]) {
        for &p in params {
            for v in self.grad[p].iter_mut() {
                *v = 0.0;
            }
            self.dirty[p] = false;
        }
    }

    #[inline]
    fn need1(&self, a: Tid) -> bool {
        self.grad_enabled && a != NONE && self.req[a]
    }

    #[inline]
    fn need2(&self, a: Tid, b: Tid) -> bool {
        self.grad_enabled && (self.req[a] || (b != NONE && self.req[b]))
    }

    #[inline]
    fn need3(&self, a: Tid, b: Tid, c: Tid) -> bool {
        self.grad_enabled
            && (self.req[a] || self.req[b] || (c != NONE && self.req[c]))
    }

    /* ---------------------------------------------------------------- */
    /* 反向传播入口 —— 对应 loss.backward()                              */
    /*                                                                  */
    /* 因为节点一定排在输入之后，逆序扫描即可（不需要 JS 版那套 DFS 拓扑） */
    /* ---------------------------------------------------------------- */
    pub fn backward(&mut self, root: Tid) {
        for v in self.grad[root].iter_mut() {
            *v = 1.0; // d(loss)/d(loss) = 1
        }
        self.dirty[root] = true;

        for i in (0..=root).rev() {
            if !self.dirty[i] {
                continue;
            }
            self.dirty[i] = false;
            // 参数/常量节点：梯度已经由下游累加好了，直接跳过（也保住它的 grad 不被取走）
            if matches!(self.op[i], Op::Leaf) {
                continue;
            }
            let dy = std::mem::take(&mut self.grad[i]);
            let op = std::mem::take(&mut self.op[i]);
            let p = self.parents[i];
            let n = self.rows[i];

            match op {
                Op::Leaf => {}
                Op::Add => {
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dy);
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[1], &dy);
                }
                Op::MulScalar(s) => {
                    let dx: Vec<f32> = dy.iter().map(|v| *v * s).collect();
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dx);
                }
                Op::Embedding { idx } => {
                    // 把每行梯度散播回词表对应行（同一行可能被查多次，所以是 +=）
                    // 梯度要写进权重，所以形状取权重的 [V, C] 而不是输出的 [N, C]
                    let (vc, cc) = (self.rows[p[0]], self.cols[p[0]]);
                    let mut dw = vec![0f32; vc * cc];
                    for (nn, &id) in idx.iter().enumerate() {
                        let row = id as usize * cc;
                        let src = &dy[nn * cc..nn * cc + cc];
                        axpy(&mut dw[row..row + cc], src, 1.0);
                    }
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dw);
                }
                Op::Linear { cin, cout, has_bias } => {
                    let ndy = n * cout;
                    debug_assert_eq!(dy.len(), ndy);
                    // dX = dY @ W
                    if self.req[p[0]] {
                        let xd = &self.data[p[1]];
                        let mut dx = vec![0f32; n * cin];
                        dx.par_chunks_mut(cin).enumerate().for_each(|(nn, d)| {
                            for o in 0..cout {
                                let s = dy[nn * cout + o];
                                if s != 0.0 {
                                    axpy(d, &xd[o * cin..(o + 1) * cin], s);
                                }
                            }
                        });
                        acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dx);
                    }
                    // dW = dYᵀ @ X
                    if self.req[p[1]] {
                        let xx = &self.data[p[0]];
                        let mut dw = vec![0f32; cout * cin];
                        dw.par_chunks_mut(cin).enumerate().for_each(|(o, d)| {
                            for nn in 0..n {
                                let s = dy[nn * cout + o];
                                if s != 0.0 {
                                    axpy(d, &xx[nn * cin..(nn + 1) * cin], s);
                                }
                            }
                        });
                        acc(&mut self.grad, &self.req, &mut self.dirty, p[1], &dw);
                    }
                    // dB = 按列求和(dY)
                    if has_bias && self.req[p[2]] {
                        let mut db = vec![0f32; cout];
                        for nn in 0..n {
                            axpy(&mut db, &dy[nn * cout..(nn + 1) * cout], 1.0);
                        }
                        acc(&mut self.grad, &self.req, &mut self.dirty, p[2], &db);
                    }
                }
                Op::LayerNorm { cols, has_bias, xhat, rstd, .. } => {
                    let c = cols;
                    let wd = &self.data[p[1]];
                    let mut dxs = vec![0f32; n * c];
                    let mut dws = vec![0f32; c];
                    let mut dbs = vec![0f32; c];
                    let wreq = self.req[p[1]];
                    let breq = has_bias && self.req[p[2]];
                    for nn in 0..n {
                        let off = nn * c;
                        let r = rstd[nn];
                        let mut s1 = 0f32; // sum(dxhat)
                        let mut s2 = 0f32; // sum(dxhat * xhat)
                        for cc in 0..c {
                            let g = dy[off + cc];
                            let dxh = g * wd[cc];
                            s1 += dxh;
                            s2 += dxh * xhat[off + cc];
                            if wreq {
                                dws[cc] += g * xhat[off + cc];
                            }
                            if breq {
                                dbs[cc] += g;
                            }
                        }
                        for cc in 0..c {
                            let dxh = dy[off + cc] * wd[cc];
                            dxs[off + cc] = r * (dxh - s1 / c as f32 - xhat[off + cc] * s2 / c as f32);
                        }
                    }
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dxs);
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[1], &dws);
                    if has_bias {
                        acc(&mut self.grad, &self.req, &mut self.dirty, p[2], &dbs);
                    }
                }
                Op::Gelu => {
                    let xd = &self.data[p[0]];
                    let mut dx = vec![0f32; xd.len()];
                    for (i, &v) in xd.iter().enumerate() {
                        // d/dx [0.5x(1+erf(x/√2))] = 0.5(1+erf(x/√2)) + x·φ(x)
                        let cdf = 0.5 * (1.0 + erf(v * INV_SQRT2));
                        let pdf = (-0.5 * v * v).exp() * INV_SQRT_2PI;
                        dx[i] = dy[i] * (cdf + v * pdf);
                    }
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dx);
                }
                Op::Attention { b, t, n_head, hs, probs } => {
                    let c = n_head * hs;
                    let scale = 1f32 / (hs as f32).sqrt();
                    let mut dq = vec![0f32; b * t * c];
                    let mut dk = vec![0f32; b * t * c];
                    let mut dv = vec![0f32; b * t * c];
                    let qd = &self.data[p[0]];
                    let kd = &self.data[p[1]];
                    let vd = &self.data[p[2]];
                    let mut dp = vec![0f32; t];
                    for bb in 0..b {
                        for h in 0..n_head {
                            let hoff = h * hs;
                            let pbase = (bb * n_head + h) * t * t;
                            for tt in 0..t {
                                let rowt = (bb * t + tt) * c + hoff;
                                let sbase = pbase + tt * t;
                                let mut dotsum = 0f32;
                                for u in 0..=tt {
                                    let rowu = (bb * t + u) * c + hoff;
                                    let s = dot(&dy[rowt..rowt + hs], &vd[rowu..rowu + hs]);
                                    dp[u] = s;
                                    dotsum += probs[sbase + u] * s;
                                }
                                for u in 0..=tt {
                                    let pr = probs[sbase + u];
                                    let ds = pr * (dp[u] - dotsum);
                                    let rowu = (bb * t + u) * c + hoff;
                                    axpy(&mut dq[rowt..rowt + hs], &kd[rowu..rowu + hs], ds * scale);
                                    axpy(&mut dk[rowu..rowu + hs], &qd[rowt..rowt + hs], ds * scale);
                                    if pr != 0.0 {
                                        axpy(&mut dv[rowu..rowu + hs], &dy[rowt..rowt + hs], pr);
                                    }
                                }
                            }
                        }
                    }
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dq);
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[1], &dk);
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[2], &dv);
                }
                Op::SliceCols { start, count, total } => {
                    let mut dx = vec![0f32; n * total];
                    for nn in 0..n {
                        let src = &dy[nn * count..(nn + 1) * count];
                        let off = nn * total + start;
                        axpy(&mut dx[off..off + count], src, 1.0);
                    }
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dx);
                }
                Op::Dropout { mask } => {
                    let dx: Vec<f32> = dy.iter().zip(mask.iter()).map(|(g, m)| g * m).collect();
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dx);
                }
                Op::CrossEntropy { targets, lse, count } => {
                    // 注意：这里要用 logits（输入）的形状，loss 节点自己只有 1 个元素
                    let g = dy[0];
                    let ld = &self.data[p[0]];
                    let n = self.rows[p[0]];
                    let v = self.cols[p[0]];
                    let mut dl = vec![0f32; n * v];
                    let inv = g / count.max(1) as f32;
                    for nn in 0..n {
                        let off = nn * v;
                        let tg = targets[nn];
                        if tg < 0 {
                            continue;
                        }
                        let l = lse[nn];
                        for vv in 0..v {
                            dl[off + vv] = (ld[off + vv] - l).exp() * inv;
                        }
                        dl[off + tg as usize] -= inv;
                    }
                    acc(&mut self.grad, &self.req, &mut self.dirty, p[0], &dl);
                }
            }

            self.grad[i] = dy;
        }
    }

    /* ---------------------------------------------------------------- */
    /* 1. 全连接层：y = x @ Wᵀ + b   （GPT 里 95% 的计算量在这）          */
    /*    循环按输出行切给 rayon，每个元素求和顺序固定 → 线程数不影响结果   */
    /* ---------------------------------------------------------------- */
    pub fn linear(&mut self, x: Tid, w: Tid, b: Tid) -> Tid {
        let n = self.rows[x];
        let cin = self.cols[x];
        let cout = self.rows[w];
        let has_bias = b != NONE;
        let req = self.need3(x, w, b);

        let mut out = vec![0f32; n * cout];
        {
            let xd = &self.data[x];
            let wd = &self.data[w];
            let bd: &[f32] = if has_bias { &self.data[b] } else { &[] };
            out.par_chunks_mut(cout).enumerate().for_each(|(nn, o)| {
                let xr = &xd[nn * cin..(nn + 1) * cin];
                for (oi, ov) in o.iter_mut().enumerate() {
                    let mut s = dot(xr, &wd[oi * cin..(oi + 1) * cin]);
                    if has_bias {
                        s += bd[oi];
                    }
                    *ov = s;
                }
            });
        }
        self.push(
            out,
            n,
            cout,
            req,
            Op::Linear { cin, cout, has_bias },
            [x, w, if has_bias { b } else { NONE }],
        )
    }

    /* ---------------------------------------------------------------- */
    /* 2. 残差连接 / 标量乘                                              */
    /* ---------------------------------------------------------------- */
    pub fn add(&mut self, a: Tid, b: Tid) -> Tid {
        let ad = &self.data[a];
        let bd = &self.data[b];
        let out: Vec<f32> = ad.iter().zip(bd.iter()).map(|(x, y)| x + y).collect();
        let (rows, cols) = (self.rows[a], self.cols[a]);
        let req = self.need2(a, b);
        self.push(out, rows, cols, req, Op::Add, [a, b, NONE])
    }

    pub fn mul_scalar(&mut self, x: Tid, s: f32) -> Tid {
        let out: Vec<f32> = self.data[x].iter().map(|v| *v * s).collect();
        let (rows, cols) = (self.rows[x], self.cols[x]);
        let req = self.need1(x);
        self.push(out, rows, cols, req, Op::MulScalar(s), [x, NONE, NONE])
    }

    /* ---------------------------------------------------------------- */
    /* 3. LayerNorm：y = (x - mean) / sqrt(var + eps) * γ + β（逐行归一化）*/
    /* ---------------------------------------------------------------- */
    pub fn layernorm(&mut self, x: Tid, weight: Tid, bias: Tid, eps: f32) -> Tid {
        let n = self.rows[x];
        let c = self.cols[x];
        let has_bias = bias != NONE;
        let req = self.need3(x, weight, bias);

        let mut out = vec![0f32; n * c];
        let mut xhat = vec![0f32; if req { n * c } else { 0 }];
        let mut rstd = vec![0f32; if req { n } else { 0 }];
        {
            let xd = &self.data[x];
            let wd = &self.data[weight];
            let bd: &[f32] = if has_bias { &self.data[bias] } else { &[] };
            for nn in 0..n {
                let off = nn * c;
                let row = &xd[off..off + c];
                let mut mean = 0f32;
                for v in row {
                    mean += *v;
                }
                mean /= c as f32;
                let mut v = 0f32;
                for cc in 0..c {
                    let d = row[cc] - mean;
                    v += d * d;
                }
                v /= c as f32; // PyTorch layer_norm 用有偏方差（除以 C）
                let r = 1f32 / (v + eps).sqrt();
                if req {
                    rstd[nn] = r;
                }
                for cc in 0..c {
                    let h = (row[cc] - mean) * r;
                    if req {
                        xhat[off + cc] = h;
                    }
                    let mut y = h * wd[cc];
                    if has_bias {
                        y += bd[cc];
                    }
                    out[off + cc] = y;
                }
            }
        }
        self.push(
            out,
            n,
            c,
            req,
            Op::LayerNorm { cols: c, has_bias, xhat, rstd },
            [x, weight, if has_bias { bias } else { NONE }],
        )
    }

    /* ---------------------------------------------------------------- */
    /* 4. GELU（精确版：0.5x(1+erf(x/√2))）                              */
    /* ---------------------------------------------------------------- */
    pub fn gelu(&mut self, x: Tid) -> Tid {
        let xd = &self.data[x];
        let out: Vec<f32> = xd.iter().map(|&v| 0.5 * v * (1.0 + erf(v * INV_SQRT2))).collect();
        let (rows, cols) = (self.rows[x], self.cols[x]);
        let req = self.need1(x);
        self.push(out, rows, cols, req, Op::Gelu, [x, NONE, NONE])
    }

    /* ---------------------------------------------------------------- */
    /* 5. 因果自注意力：softmax(QKᵀ/√hs + 下三角掩码)·V                   */
    /*    q,k,v 都是 [B*T, C]，C = n_head * hs，每个头在 hs 维里独立做     */
    /* ---------------------------------------------------------------- */
    pub fn attention(&mut self, q: Tid, k: Tid, v: Tid, n_head: usize, b: usize, t: usize) -> Tid {
        let c = self.cols[q];
        let hs = c / n_head;
        let scale = 1f32 / (hs as f32).sqrt();
        let n = b * t;
        let req = self.need3(q, k, v);

        let mut out = vec![0f32; n * c];
        let mut probs = vec![0f32; if req { b * n_head * t * t } else { 0 }];
        {
            let qd = &self.data[q];
            let kd = &self.data[k];
            let vd = &self.data[v];
            for bb in 0..b {
                for h in 0..n_head {
                    let hoff = h * hs;
                    let pbase = (bb * n_head + h) * t * t;
                    for tt in 0..t {
                        let rowt = (bb * t + tt) * c + hoff;
                        let sbase = pbase + tt * t;
                        // 1) s[u] = q_t · k_u / √hs，u ≤ t（因果掩码：看不到未来）
                        let mut mx = f32::NEG_INFINITY;
                        for u in 0..=tt {
                            let rowu = (bb * t + u) * c + hoff;
                            let mut s = dot(&qd[rowt..rowt + hs], &kd[rowu..rowu + hs]);
                            s *= scale;
                            if req {
                                probs[sbase + u] = s;
                            }
                            if s > mx {
                                mx = s;
                            }
                        }
                        // 2) 数值稳定 softmax（先减最大值）
                        let mut sum = 0f32;
                        if req {
                            for u in 0..=tt {
                                let e = (probs[sbase + u] - mx).exp();
                                probs[sbase + u] = e;
                                sum += e;
                            }
                            let inv = 1.0 / sum;
                            for u in 0..=tt {
                                probs[sbase + u] *= inv;
                            }
                        } else {
                            let mut tmp: Vec<f32> = (0..=tt)
                                .map(|u| {
                                    let rowu = (bb * t + u) * c + hoff;
                                    let s = dot(&qd[rowt..rowt + hs], &kd[rowu..rowu + hs]) * scale;
                                    (s - mx).exp()
                                })
                                .collect();
                            sum = tmp.iter().sum();
                            let inv = 1.0 / sum;
                            for e in tmp.iter_mut() {
                                *e *= inv;
                            }
                            // 用 tmp 做加权求和
                            for (u, &pr) in tmp.iter().enumerate() {
                                let rowu = (bb * t + u) * c + hoff;
                                axpy(&mut out[rowt..rowt + hs], &vd[rowu..rowu + hs], pr);
                            }
                            continue;
                        }
                        // 3) y_t = Σ_u p[u] · v_u
                        for u in 0..=tt {
                            let pr = probs[sbase + u];
                            if pr == 0.0 {
                                continue;
                            }
                            let rowu = (bb * t + u) * c + hoff;
                            axpy(&mut out[rowt..rowt + hs], &vd[rowu..rowu + hs], pr);
                        }
                    }
                }
            }
        }
        self.push(
            out,
            n,
            c,
            req,
            Op::Attention { b, t, n_head, hs, probs },
            [q, k, v],
        )
    }

    /* ---------------------------------------------------------------- */
    /* 6. 通道切片：从 [N, 3C] 的 qkv 里切出 q / k / v                    */
    /* ---------------------------------------------------------------- */
    pub fn slice_cols(&mut self, x: Tid, start: usize, count: usize) -> Tid {
        let n = self.rows[x];
        let total = self.cols[x];
        let xd = &self.data[x];
        let mut out = vec![0f32; n * count];
        for nn in 0..n {
            out[nn * count..(nn + 1) * count]
                .copy_from_slice(&xd[nn * total + start..nn * total + start + count]);
        }
        let req = self.need1(x);
        self.push(out, n, count, req, Op::SliceCols { start, count, total }, [x, NONE, NONE])
    }

    /* ---------------------------------------------------------------- */
    /* 7. 词嵌入查表 nn.Embedding                                        */
    /* ---------------------------------------------------------------- */
    pub fn embedding(&mut self, weight: Tid, idx: &[i32]) -> Tid {
        let v = self.rows[weight];
        let c = self.cols[weight];
        let n = idx.len();
        let wd = &self.data[weight];
        let mut out = vec![0f32; n * c];
        for (nn, &id) in idx.iter().enumerate() {
            let row = id as usize;
            assert!(row < v, "token id 越界: {} (vocab={})", row, v);
            out[nn * c..(nn + 1) * c].copy_from_slice(&wd[row * c..row * c + c]);
        }
        let req = self.need1(weight);
        self.push(out, n, c, req, Op::Embedding { idx: idx.to_vec() }, [weight, NONE, NONE])
    }

    /* ---------------------------------------------------------------- */
    /* 8. Dropout：p = 0 时直接返回输入（本项目默认配置就是 0）             */
    /* ---------------------------------------------------------------- */
    pub fn dropout(&mut self, x: Tid, p: f32, training: bool, rng: &mut Rng) -> Tid {
        if !training || p == 0.0 {
            return x;
        }
        let scale = 1.0 / (1.0 - p);
        let len = self.data[x].len();
        let mut mask = vec![0f32; len];
        for m in mask.iter_mut() {
            *m = if rng.next() >= p as f64 { scale } else { 0.0 };
        }
        let xd = &self.data[x];
        let out: Vec<f32> = xd.iter().zip(mask.iter()).map(|(v, m)| *v * *m).collect();
        let (rows, cols) = (self.rows[x], self.cols[x]);
        let req = self.need1(x);
        self.push(out, rows, cols, req, Op::Dropout { mask }, [x, NONE, NONE])
    }

    /* ---------------------------------------------------------------- */
    /* 9. 交叉熵：loss = mean(-log softmax(logits)[target])               */
    /* ---------------------------------------------------------------- */
    pub fn cross_entropy(&mut self, logits: Tid, targets: &[i32]) -> (Tid, f32) {
        let n = self.rows[logits];
        let v = self.cols[logits];
        let req = self.need1(logits);
        let ld = &self.data[logits];
        let mut lse = vec![0f32; if req { n } else { 0 }];
        let mut total = 0f64;
        let mut count = 0usize;

        for nn in 0..n {
            let off = nn * v;
            let row = &ld[off..off + v];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0f32;
            for e in row {
                s += (*e - mx).exp();
            }
            let l = mx + s.ln();
            if req {
                lse[nn] = l;
            }
            let tg = targets[nn];
            if tg >= 0 {
                // ignore_index = -1 时跳过（和 PyTorch 一致）
                total += l as f64 - row[tg as usize] as f64;
                count += 1;
            }
        }
        let mean = (total / count.max(1) as f64) as f32;
        let node = self.push(
            vec![mean],
            1,
            1,
            req,
            Op::CrossEntropy { targets: targets.to_vec(), lse, count },
            [logits, NONE, NONE],
        );
        (node, mean)
    }
}

/* -------------------------------------------------------------------- */
/* 生成时用的小工具（不需要梯度）                                        */
/* -------------------------------------------------------------------- */

/// 原地 softmax（数值稳定版）
pub fn softmax_in_place(a: &mut [f32]) {
    let mx = a.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for e in a.iter_mut() {
        *e = (*e - mx).exp();
        sum += *e;
    }
    let inv = 1.0 / sum;
    for e in a.iter_mut() {
        *e *= inv;
    }
}

/// top-k 过滤：只保留最大的 k 个值，其余置为 -∞
pub fn top_k_filter(a: &mut [f32], k: usize) {
    let n = a.len();
    if k == 0 || k >= n {
        return;
    }
    let mut sorted = a.to_vec();
    sorted.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let threshold = sorted[n - k];
    for v in a.iter_mut() {
        if *v < threshold {
            *v = f32::NEG_INFINITY;
        }
    }
}

/* -------------------------------------------------------------------- */
/* erf：Abramowitz & Stegun 7.1.26，最大误差 ~1.5e-7（和 JS 版同一套系数）*/
/* -------------------------------------------------------------------- */
pub const INV_SQRT2: f32 = 0.70710678_11865476;
pub const INV_SQRT_2PI: f32 = 0.39894228_04014327;

pub fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - y * (-ax * ax).exp())
}
