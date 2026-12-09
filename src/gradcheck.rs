//! gradcheck.rs —— 对应 webGPT 的 gradcheck.js
//!
//! 这是整个项目最重要的一段代码：手写反向传播只要有一个符号写错，
//! 训练就会「loss 不降」，而你看不到任何报错。所以用数值微分对拍：
//!
//!   解析梯度  ∂L/∂w          （tensor.rs 里那堆反向公式算出来的）
//!   数值梯度  (L(w+ε) - L(w-ε)) / 2ε   （把权重加减一点点，各跑一次前向）
//!
//! 判定口径和 gradcheck.js 完全一致，不是「相对误差 < 1e-2」那么简单：
//!
//!   容差 = 1e-4 + 2e-2 · |数值梯度|
//!     · 绝对项：权重是 f32，loss≈2.6 时 ulp 只有 2e-7，除以 2ε 就是噪声地板，
//!       对本来就接近 0 的梯度算逐元素相对误差，算出来的全是噪声（踩过这个坑）；
//!     · 相对项：中心差分自带的二阶截断误差。
//!   另外只有当 |解析| 和 |数值| 至少有一个 > 1e-5 时，这个分量才算有意义。

use crate::data::get_batch;
use crate::model::{Model, ModelConfig};
use crate::rng::Rng;
use crate::tensor::{Graph, Tid};

/// ε 取 3e-3：
///   - 太大（1e-2，相对权重 std=0.02 已经是 50%）会被二阶截断误差污染；
///   - 太小会被 f32 的舍入噪声淹没。
const EPS: f32 = 3e-3;
/// 容差的绝对项：f32 数值微分的噪声地板
const TOL_ABS: f32 = 1e-4;
/// 容差的相对项：中心差分的截断误差
const TOL_REL: f32 = 2e-2;
/// 两个值都低于这个量级时，比较它们没有意义
const SIGNIFICANT: f32 = 1e-5;
/// 每个参数张量抽查几个位置（全项目加起来几百次，几秒钟跑完）
const SAMPLES_PER_TENSOR: usize = 6;

/// 建好模型并把解析梯度算出来，后面所有检查都在这份 fixture 上做
struct Fixture {
    g: Graph,
    model: Model,
    rng: Rng,
    x: Vec<i32>,
    y: Vec<i32>,
    analytic: Vec<Vec<f32>>,
    loss: f32,
    n_params: usize,
}

fn build(cfg: &ModelConfig, b: usize, t: usize) -> Fixture {
    let mut rng = Rng::new(42);
    let mut g = Graph::new();
    let model = Model::new(&mut g, cfg, &mut rng);
    let n_params = model.params.len();

    // 造一段随机 token 当语料：不需要真实文本，只要能把每个算子都走到
    let mut data: Vec<i32> = (0..400).map(|_| rng.randint(cfg.vocab_size) as i32).collect();
    data.extend_from_slice(&data.clone());
    let (x, y) = get_batch(&data, b, t, &mut rng);

    g.zero_grad(&model.params);
    let (_, loss_node, loss) = model.forward(&mut g, &x, b, t, Some(&y), &mut rng);
    g.backward(loss_node);
    let analytic: Vec<Vec<f32>> = model.params.iter().map(|&p| g.grad[p].clone()).collect();
    g.trim(n_params);

    Fixture { g, model, rng, x, y, analytic, loss, n_params }
}

/// 数值梯度：把单个权重 ±ε，各跑一次前向（no_grad），中心差分
fn numeric(f: &mut Fixture, b: usize, t: usize, node: Tid, ei: usize) -> f32 {
    let orig = f.g.data[node][ei];
    let mut l = [0f32; 2];
    for (k, sign) in [EPS, -EPS].iter().enumerate() {
        f.g.data[node][ei] = orig + sign;
        f.g.trim(f.n_params);
        f.g.grad_enabled = false;
        l[k] = f.model.forward(&mut f.g, &f.x, b, t, Some(&f.y), &mut f.rng).2;
        f.g.grad_enabled = true;
        f.g.data[node][ei] = orig;
    }
    f.g.trim(f.n_params);
    (l[0] - l[1]) / (2.0 * EPS)
}

pub fn run(emit: &mut dyn FnMut(&str)) -> anyhow::Result<bool> {
    // 故意用很小的模型：跑得快，而且每个算子都一定会被走到；
    // bias 打开，把 bias 的梯度也一起验了；dropout 关掉，保证前向可复现
    let cfg = ModelConfig {
        block_size: 16,
        vocab_size: 13,
        n_layer: 2,
        n_head: 2,
        n_embd: 16,
        dropout: 0.0,
        bias: true,
    };
    let b = 2usize;
    let t = cfg.block_size;
    emit(&format!(
        "gradcheck 模型：vocab={} block={} layer={} head={} embd={} bias=true",
        cfg.vocab_size, cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd
    ));

    // ---- 1) 并行一致性：rayon 的矩阵乘必须和单线程逐位相同 ----
    // 按输出行切分任务，每个输出元素内部的累加顺序固定，所以线程数不该影响结果；
    // 万一哪天改成按列分块或用了原子累加，这里会立刻失败（和 JS 版 pool 检查同理）
    let serial = {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(|e| anyhow::anyhow!("创建单线程池失败: {}", e))?;
        let cfg2 = cfg.clone();
        pool.install(move || build(&cfg2, b, t))
    };
    let mut f = build(&cfg, b, t);
    {
        let loss_diff = (serial.loss - f.loss).abs();
        let mut diff_count = 0usize;
        let mut max_diff = 0f32;
        for (a, p) in serial.analytic.iter().zip(f.analytic.iter()) {
            for (i, &v) in a.iter().enumerate() {
                let d = (v - p[i]).abs();
                if d > 0.0 {
                    diff_count += 1;
                }
                if d > max_diff {
                    max_diff = d;
                }
            }
        }
        emit(&format!(
            "{} 并行一致性（{} 线程 vs 1 线程）：loss 差 {:.2e}，梯度不一致分量 {} 个，最大差 {:.2e}",
            if loss_diff == 0.0 && diff_count == 0 { "✅" } else { "❌" },
            rayon::current_num_threads(),
            loss_diff,
            diff_count,
            max_diff
        ));
        if loss_diff != 0.0 || diff_count != 0 {
            emit("结论: ❌ 并行矩阵乘与单线程结果不一致，先查 tensor.rs 的 rayon 分支");
            return Ok(false);
        }
    }
    drop(serial);

    emit(&format!(
        "初始 loss: {:.4}（随机猜的话应该是 ln({}) ≈ {:.4}）",
        f.loss,
        cfg.vocab_size,
        (cfg.vocab_size as f32).ln()
    ));

    // ---- 2) 逐个参数张量抽查 ----
    let mut checked = 0usize;
    let mut failures = 0usize;
    let mut worst = 0f32;
    let mut worst_desc = String::from("-");

    // 先把「每个张量抽查哪些位置」算出来存好：下面 numeric() 要可变借用 f，
    // 不能一边迭代 f.model.params / f.g.data 一边改它
    let plan: Vec<(usize, String, Tid, Vec<usize>)> = f
        .model
        .params
        .iter()
        .enumerate()
        .map(|(pi, &node)| {
            let name = f.model.names[pi].clone();
            let len = f.g.data[node].len();
            if len == 0 {
                return (pi, name, node, Vec::new());
            }
            let stride = (len / SAMPLES_PER_TENSOR).max(1);
            let mut probes: Vec<usize> = (0..len).step_by(stride).take(SAMPLES_PER_TENSOR).collect();
            probes.push(len - 1); // 边界经常和中间行为不同（比如因果掩码最后一行）
            probes.sort_unstable();
            probes.dedup();
            (pi, name, node, probes)
        })
        .collect();

    for (pi, name, node, probes) in &plan {
        for &ei in probes {
            let a = f.analytic[*pi][ei];
            let d = numeric(&mut f, b, t, *node, ei);
            let diff = (a - d).abs();
            let big = a.abs().max(d.abs());
            checked += 1;

            if big > SIGNIFICANT && diff > TOL_ABS + TOL_REL * d.abs() {
                failures += 1;
                emit(&format!(
                    "  ✗ {}[{}] 解析={:.4e} 数值={:.4e} 差={:.2e}",
                    name, ei, a, d, diff
                ));
            }
            // 只在两个值都有意义时才统计相对误差（否则 0 附近的相对误差没意义）
            if big > 1e-3 {
                let rel = diff / (1e-6f32 + a.abs() + d.abs()).max(1e-6);
                if rel > worst {
                    worst = rel;
                    worst_desc = format!("{}[{}]", name, ei);
                }
            }
        }
    }

    emit(&"=".repeat(72));
    emit(&format!(
        "gradcheck：抽查 {} 个参数分量，容差 = {:.0e} + {:.0e}×|数值梯度|",
        checked, TOL_ABS, TOL_REL
    ));
    emit(&format!("最大相对误差: {:.3e}（{}）", worst, worst_desc));
    let ok = failures == 0;
    emit(if ok {
        "结论: ✅ 反向传播正确：解析梯度与数值梯度一致（误差在 f32 精度范围内）"
    } else {
        "结论: ❌ 有分量不匹配，某个算子的反向公式写错了，先修 tensor.rs 再训练"
    });
    emit(&"=".repeat(72));
    Ok(ok)
}
