//! jobs.rs —— 对应 webGPT 的 train.js / sample.js / prepare.js 主流程
//!
//! 这一层不关心界面：所有输出通过 Reporter 回调抛出去，
//! 所以命令行（cargo run -- train）和 egui 窗口跑的是同一份代码。

use crate::ckpt;
use crate::data::{self, Vocab};
use crate::model::{Model, ModelConfig};
use crate::optim::{clip_grad_norm, get_lr, AdamW, LrConfig};
use crate::rng::Rng;
use crate::tensor::Graph;
use anyhow::{bail, Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// 进度：界面拿它画进度条 + 显示当前 loss（在哪个阶段由界面自己记着，这里不重复）
pub struct Progress {
    pub iter: usize,
    pub total: usize,
    pub loss: f32,
}

pub struct Reporter {
    pub on_log: Box<dyn FnMut(&str) + Send>,
    pub on_progress: Box<dyn FnMut(Progress) + Send>,
}

impl Reporter {
    /// 命令行用：直接打印
    pub fn stdout() -> Reporter {
        Reporter {
            on_log: Box::new(|s: &str| println!("{}", s)),
            on_progress: Box::new(|_: Progress| {}),
        }
    }

    /// 输出一行日志（字段叫 on_log，方法叫 log，避免「字段和方法重名」的歧义）
    pub fn log(&mut self, s: &str) {
        (self.on_log)(s);
    }

    /// 进度回调（界面用它画进度条）
    pub fn progress(&mut self, p: Progress) {
        (self.on_progress)(p);
    }
}

/* -------------------------------------------------------------------- */
/* 训练                                                                  */
/* -------------------------------------------------------------------- */

#[derive(Clone, Debug)]
pub struct TrainOpts {
    pub data_root: PathBuf,
    pub dataset: String,
    pub out_dir: PathBuf,
    pub batch_size: usize,
    /// 梯度累积：等效 batch = batch_size × 这个值，显存/内存不够时用它换大 batch
    pub gradient_accumulation_steps: usize,
    pub block_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embd: usize,
    pub dropout: f32,
    pub bias: bool,
    pub learning_rate: f32,
    pub max_iters: usize,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub grad_clip: f32,
    pub lr: LrConfig,
    pub eval_interval: usize,
    pub eval_iters: usize,
    pub log_interval: usize,
    pub seed: u32,
    pub resume: bool,
    pub final_sample_tokens: usize,
    /// 界面「停止」的协作式取消标志：训练循环每个 iter 开头检查一次，命中就存盘退出。
    /// CLI 不传（None），行为跟以前完全一样
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Default for TrainOpts {
    fn default() -> Self {
        TrainOpts {
            data_root: PathBuf::from("."),
            dataset: "shakespeare_char".into(),
            out_dir: PathBuf::from("out"),
            batch_size: 12,
            gradient_accumulation_steps: 1,
            block_size: 256,
            n_layer: 6,
            n_head: 6,
            n_embd: 384,
            dropout: 0.2,
            bias: false,
            learning_rate: 1e-3,
            max_iters: 5000,
            weight_decay: 1e-1,
            beta1: 0.9,
            beta2: 0.95,
            grad_clip: 1.0,
            lr: LrConfig {
                learning_rate: 1e-3,
                warmup_iters: 200,
                lr_decay_iters: 5000,
                min_lr: 1e-4,
                decay_lr: true,
            },
            eval_interval: 2000,
            eval_iters: 20,
            log_interval: 10,
            seed: 1337,
            resume: false,
            final_sample_tokens: 120,
            cancel: None,
        }
    }
}

pub struct TrainOutcome {
    pub iters: usize,
    pub best_val_loss: f32,
    pub curve: Vec<f32>,
    pub sample: String,
    /// 中途被「停止」打断时为 true（已完成的进度照常存了盘）
    pub stopped: bool,
}

pub fn train(opts: &TrainOpts, rep: &mut Reporter) -> Result<TrainOutcome> {
    let t_start = Instant::now();
    let dir = data::data_dir(&opts.data_root, &opts.dataset);
    let train_data = data::load_bin(&dir.join("train.bin"))
        .with_context(|| format!("没有 {}. 请先在界面里建词表，或跑 cargo run -- prepare", dir.join("train.bin").display()))?;
    let val_data = data::load_bin(&dir.join("val.bin"))?;
    let vocab = data::load_meta(&dir)?;
    // 取 batch 是从数据里随机切 block_size 长的窗口，train 和 val 都得比窗口长。
    // val 只占 10%，文本稍短就必定卡在这（以前只查了 train，val 会在取 batch 时下溢 panic）
    for (name, data) in [("train", &train_data), ("val", &val_data)] {
        if data.len() < opts.block_size + 2 {
            bail!(
                "{} 只有 {} 个 token，比 block_size({}) 短的窗口切不出来：把 block_size 调到 {} 以下，或者换更长的文本重建词表",
                name,
                data.len(),
                opts.block_size,
                data.len().saturating_sub(2)
            );
        }
    }
    rep.log(&format!("数据集 {}：{} tokens，词表 {} 个字符", opts.dataset, fmt(train_data.len()), vocab.size()));

    fs::create_dir_all(&opts.out_dir)?;
    let mut rng = Rng::new(opts.seed);
    let mut g = Graph::new();

    let mut model_args = ModelConfig {
        block_size: opts.block_size,
        vocab_size: vocab.size(),
        n_layer: opts.n_layer,
        n_head: opts.n_head,
        n_embd: opts.n_embd,
        dropout: opts.dropout,
        bias: opts.bias,
    };

    let ckpt_path = opts.out_dir.join("ckpt.json");
    let mut iter_num: usize = 0;
    let mut best_val_loss: f32 = 1e9;

    let model = if opts.resume && ckpt_path.exists() {
        rep.log(&format!("续训：读取 {}", ckpt_path.display()));
        let ck = ckpt::load(&ckpt_path)?;
        model_args = ck.model_args;
        let m = Model::new(&mut g, &model_args, &mut rng);
        m.load_state_dict(&mut g, &ck.state)?;
        iter_num = ck.iter_num as usize;
        best_val_loss = ck.best_val_loss;
        m
    } else {
        let m = Model::new(&mut g, &model_args, &mut rng);
        rep.log(&format!(
            "新建模型：{} 层 / {} 头 / 隐藏维 {} / 上下文 {}",
            model_args.n_layer, model_args.n_head, model_args.n_embd, model_args.block_size
        ));
        m
    };
    let n_param = model.num_params(&g, false);
    rep.log(&format!(
        "参数量: {}（不含位置嵌入 {}）",
        fmt(n_param),
        fmt(model.num_params(&g, true))
    ));
    let p_nodes = model.n_params_nodes();

    let mut opt = AdamW::new(
        &g,
        &model.params,
        opts.learning_rate,
        opts.beta1,
        opts.beta2,
        opts.weight_decay,
    );
    let tokens_per_iter =
        opts.batch_size * opts.gradient_accumulation_steps.max(1) * opts.block_size;

    rep.log(&"=".repeat(72));
    let mut curve: Vec<f32> = Vec::new();
    let mut t0 = Instant::now();
    let mut stopped = false;

    loop {
        // 「停止」：一轮开始前先看标志；命中的话已完成的部分原样保留，走到末尾统一存盘
        if let Some(c) = &opts.cancel {
            if c.load(std::sync::atomic::Ordering::Relaxed) {
                stopped = true;
                rep.log(&format!("已请求停止：完成 {} iters，把进度写进 checkpoint…", iter_num));
                break;
            }
        }
        let lr = get_lr(iter_num, &opts.lr);
        opt.lr = lr;

        // ---- 定期评估 + 存盘 ----
        if iter_num % opts.eval_interval == 0 {
            let (tr, va) = estimate_loss(&model, &mut g, p_nodes, &train_data, &val_data, opts, &mut rng);
            rep.log(&format!(
                "step {}: train loss {:.4}, val loss {:.4}",
                iter_num, tr, va
            ));
            if va < best_val_loss {
                best_val_loss = va;
            }
            if iter_num > 0 {
                let size = save_ckpt(&ckpt_path, &g, &model, &model_args, opts, iter_num, best_val_loss)?;
                rep.log(&format!(
                    "保存 checkpoint: {}（{}）",
                    ckpt_path.display(),
                    human_size(size)
                ));
            }
        }

        // ---- 前向 + 反向 + 更新（梯度累积对应 train.js 里的 micro step 循环）----
        // 等效 batch = batch_size × gradient_accumulation_steps，但内存只占一个 micro batch
        g.zero_grad(&model.params);
        let accum = opts.gradient_accumulation_steps.max(1);
        let inv_accum = 1.0 / accum as f32;
        let mut l = 0f32;
        for _ in 0..accum {
            let (x, y) = data::get_batch(&train_data, opts.batch_size, opts.block_size, &mut rng);
            let (_, loss_node, li) =
                model.forward(&mut g, &x, opts.batch_size, opts.block_size, Some(&y), &mut rng);
            l += li * inv_accum;
            // 每个 micro batch 的梯度乘 1/accum，累加起来就等于大 batch 的平均梯度
            let back = if accum > 1 { g.mul_scalar(loss_node, inv_accum) } else { loss_node };
            g.backward(back);
            g.trim(p_nodes); // 这一批的激活当场丢掉，梯度已经累到参数上了
        }
        if opts.grad_clip > 0.0 {
            clip_grad_norm(&mut g, &model.params, opts.grad_clip);
        }
        opt.step(&mut g, &model.params);
        // 不变量：一轮结束、trim 之后，图上应该只剩参数节点（漏了就等于每轮泄漏一批激活）
        debug_assert_eq!(g.len(), p_nodes, "trim 之后图上只剩参数节点才对");
        curve.push(l);

        let dt = t0.elapsed().as_secs_f32();
        t0 = Instant::now();
        if iter_num % opts.log_interval == 0 {
            rep.log(&format!(
                "iter {}: loss {:.4}, time {:.0}ms, lr {:.2e}, {:.0} tok/s",
                iter_num,
                l,
                dt * 1000.0,
                lr,
                if dt > 0.0 { tokens_per_iter as f32 / dt } else { 0.0 },
            ));
        }
        rep.progress(Progress { iter: iter_num, total: opts.max_iters, loss: l });

        iter_num += 1;
        if iter_num > opts.max_iters {
            break;
        }
    }

    let total_min = t_start.elapsed().as_secs_f64() / 60.0;
    rep.log(&"=".repeat(72));
    // 正常跑完时 iter_num 已经多加了一轮；停止时它正好等于已完成的轮数
    let done = if stopped { iter_num } else { iter_num - 1 };
    if stopped {
        rep.log(&format!(
            "训练停止：完成 {} iters（用时 {:.1} 分钟），最好 val loss {:.4}；进度已存盘，勾「续训」可接着跑",
            done, total_min, best_val_loss
        ));
    } else {
        rep.log(&format!(
            "训练结束：{} iters，用时 {:.1} 分钟，最好 val loss {:.4}",
            iter_num - 1,
            total_min,
            best_val_loss
        ));
    }
    let size = save_ckpt(&ckpt_path, &g, &model, &model_args, opts, done, best_val_loss)?;
    rep.log(&format!("最终 checkpoint: {}（{}）", ckpt_path.display(), human_size(size)));

    // ---- 训完顺手说几句话（对应 final_sample_tokens）；手动停止就不浪费这几十秒了 ----
    let mut sample = String::new();
    if opts.final_sample_tokens > 0 && !stopped {
        sample = generate_with(
            &model,
            &mut g,
            p_nodes,
            &vocab,
            "",
            opts.final_sample_tokens,
            0.8,
            200,
            &mut rng,
        );
        rep.log("");
        rep.log("--- 训练后即时生成（temperature=0.8, top_k=200）---");
        for line in sample.lines() {
            rep.log(line);
        }
        rep.log(&"-".repeat(15));
    }

    Ok(TrainOutcome { iters: done, best_val_loss, curve, sample, stopped })
}

fn save_ckpt(
    path: &Path,
    g: &Graph,
    model: &Model,
    model_args: &ModelConfig,
    opts: &TrainOpts,
    iter_num: usize,
    best_val_loss: f32,
) -> Result<usize> {
    let config = serde_json::json!({
        "dataset": opts.dataset,
        "batch_size": opts.batch_size,
        "gradient_accumulation_steps": opts.gradient_accumulation_steps,
        "block_size": opts.block_size,
        "learning_rate": opts.learning_rate,
        "max_iters": opts.max_iters,
        "dropout": opts.dropout,
        "bias": opts.bias,
        "seed": opts.seed,
        "runtime": "rustGPT",
    });
    ckpt::save(path, g, model, model_args, &config, iter_num as i64, best_val_loss)
}

/// 用 eval_iters 个 batch 的平均 loss，比单个 batch 稳定（对应 estimateLoss）
fn estimate_loss(
    model: &Model,
    g: &mut Graph,
    p_nodes: usize,
    train_data: &[i32],
    val_data: &[i32],
    opts: &TrainOpts,
    rng: &mut Rng,
) -> (f32, f32) {
    let was_grad = g.grad_enabled;
    let was_training = model.training.get();
    g.grad_enabled = false;
    model.training.set(false);
    let mut out = (0f32, 0f32);
    for (k, data) in [(0, train_data), (1, val_data)] {
        let mut sum = 0f32;
        for _ in 0..opts.eval_iters.max(1) {
            let (x, y) = data::get_batch(data, opts.batch_size, opts.block_size, rng);
            let (_, _, l) = model.forward(g, &x, opts.batch_size, opts.block_size, Some(&y), rng);
            sum += l;
            g.trim(p_nodes);
        }
        let mean = sum / opts.eval_iters.max(1) as f32;
        if k == 0 {
            out.0 = mean;
        } else {
            out.1 = mean;
        }
    }
    g.grad_enabled = was_grad;
    model.training.set(was_training);
    out
}

/// 采样并把 token 序列解码成文字
pub fn generate_with(
    model: &Model,
    g: &mut Graph,
    p_nodes: usize,
    vocab: &Vocab,
    prompt: &str,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    rng: &mut Rng,
) -> String {
    let start = if prompt.is_empty() {
        vocab.encode("\n")
    } else {
        let ids = vocab.encode(prompt);
        if ids.is_empty() {
            vocab.encode("\n")
        } else {
            ids
        }
    };
    let out = model.generate(g, &start, max_new_tokens, temperature, top_k, rng);
    g.trim(p_nodes);
    // 只保留新生成的部分
    let new_only = if out.len() > start.len() { &out[start.len()..] } else { &out[..] };
    vocab.decode(new_only)
}

/* -------------------------------------------------------------------- */
/* 采样（读已有的 ckpt）                                                  */
/* -------------------------------------------------------------------- */

#[derive(Clone, Debug)]
pub struct SampleOpts {
    pub data_root: PathBuf,
    pub out_dir: PathBuf,
    pub dataset: Option<String>,
    pub prompt: String,
    pub num_samples: usize,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: Option<u32>,
}

impl Default for SampleOpts {
    fn default() -> Self {
        SampleOpts {
            data_root: PathBuf::from("."),
            out_dir: PathBuf::from("out"),
            dataset: None,
            prompt: String::new(),
            num_samples: 2,
            max_new_tokens: 200,
            temperature: 0.8,
            top_k: 200,
            seed: None,
        }
    }
}

pub fn sample(opts: &SampleOpts, rep: &mut Reporter) -> Result<String> {
    let ckpt_path = opts.out_dir.join("ckpt.json");
    let ck = ckpt::load(&ckpt_path)?;
    let dataset = match opts.dataset.clone().or(ck.dataset.clone()) {
        Some(d) => d,
        None => bail!("不知道用哪个词表：请填写数据集名，或换一个由网页版训练出来的模型目录"),
    };
    let dir = data::data_dir(&opts.data_root, &dataset);
    let vocab = data::load_meta(&dir)
        .with_context(|| format!("词表读取失败: {}", dir.join("meta.json").display()))?;
    if vocab.size() != ck.model_args.vocab_size {
        bail!(
            "词表不匹配：模型需要 {} 个字符，但数据集 {} 只有 {} 个。请选对数据集（生成文本用的词表必须和训练时一致）",
            ck.model_args.vocab_size,
            dataset,
            vocab.size()
        );
    }

    // 不指定种子时每次随机：多点几次「生成文本」能得到不同结果；
    // 种子会打在日志里，想复现就把它填回去
    let seed = opts.seed.unwrap_or_else(|| rand_seed());
    rep.log(&format!(
        "加载模型 {}（{} 层 / {} 头 / 隐藏维 {} / 训到 iter {}）",
        ckpt_path.display(),
        ck.model_args.n_layer,
        ck.model_args.n_head,
        ck.model_args.n_embd,
        ck.iter_num
    ));
    rep.log(&format!("seed = {}（想复现这段结果就填回同一个数）", seed));

    let mut rng = Rng::new(seed);
    let mut g = Graph::new();
    let model = Model::new(&mut g, &ck.model_args, &mut rng);
    model.load_state_dict(&mut g, &ck.state)?;
    let p_nodes = model.n_params_nodes();

    let t0 = Instant::now();
    let mut all = String::new();
    for i in 0..opts.num_samples.max(1) {
        let text = generate_with(
            &model,
            &mut g,
            p_nodes,
            &vocab,
            &opts.prompt,
            opts.max_new_tokens,
            opts.temperature,
            opts.top_k,
            &mut rng,
        );
        rep.log(&"=".repeat(72));
        rep.log(&format!("----- 第 {} 次 -----", i + 1));
        for line in text.lines() {
            rep.log(line);
        }
        if !all.is_empty() {
            all.push('\n');
        }
        all.push_str(&text);
    }
    rep.log(&format!(
        "（{} 段 / {} 个 token，用时 {:.2} 秒）",
        opts.num_samples.max(1),
        opts.max_new_tokens * opts.num_samples.max(1),
        t0.elapsed().as_secs_f32()
    ));
    rep.progress(Progress { iter: 1, total: 1, loss: 0.0 });
    Ok(all)
}

/* -------------------------------------------------------------------- */
/* 建词表 / 读文本                                                        */
/* -------------------------------------------------------------------- */

/// 读文本：优先 UTF-8，失败再试 GBK / Big5（中文 Windows 的 txt 经常是 GBK）
fn decode_text(bytes: &[u8]) -> Result<String> {
    if let Ok(s) = std::str::from_utf8(bytes) {
        return Ok(strip_bom(s).to_string());
    }
    for enc in [encoding_rs::GBK, encoding_rs::BIG5] {
        let (cow, _, had_err) = enc.decode(bytes);
        if !had_err {
            return Ok(strip_bom(&cow).to_string());
        }
    }
    bail!("无法识别编码（试过 UTF-8 / GBK / Big5），请先把它存成 UTF-8 再导入")
}

fn strip_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

/// 粗略乱码检测：导入一堆乱码只会训出一个「只会说乱码」的模型，提前拦住
pub fn garbled_reason(text: &str) -> Option<String> {
    let n = text.chars().count().max(1);
    let mut bad = 0usize;
    let mut latin = 0usize;
    let mut cjk = 0usize;
    for ch in text.chars() {
        let c = ch as u32;
        if ch == '\u{fffd}' || (c < 32 && c != 9 && c != 10 && c != 13) {
            bad += 1;
        } else if (0x80..=0xff).contains(&c) {
            latin += 1;
        } else if (0x4e00..=0x9fff).contains(&c) {
            cjk += 1;
        }
    }
    if bad * 100 / n > 2 {
        return Some("里面有很多不可见控制字符，多半是把二进制文件当文本读进来了".to_string());
    }
    if cjk == 0 && latin * 100 / n > 30 {
        return Some("高位字符占比异常（像是 GBK 被当成 Latin-1 读），先确认文件编码".to_string());
    }
    None
}

/// 词表里的字符打成一串给人看。控制字符（换行之类）转成 \n 这种可见形式，
/// 否则日志里这一行会被真的换行切断；网页版 prepare.js 是直接 join 的，控制台同样会断行
fn show_chars(chars: &[char]) -> String {
    let mut s = String::with_capacity(chars.len());
    for &c in chars {
        match c {
            '\n' => s.push_str("\\n"),
            '\t' => s.push_str("\\t"),
            '\r' => s.push_str("\\r"),
            c if (c as u32) < 0x20 => s.push_str(&format!("\\u{:04x}", c as u32)),
            c => s.push(c),
        }
    }
    s
}

/// 建词表之后那串输出，逐行对齐 webGPT 的 prepare.js：
/// 字符数 → 全部字符 → 词表大小 → train/val tokens → 写了哪些文件 → 自检解码。
/// train/val 是**从刚写盘的 .bin 读回来数**的，顺带验证写进去的东西能原样读出来。
pub fn report_prepared(
    dir: &Path,
    text: &str,
    vocab: &data::Vocab,
    src: Option<&Path>,
    rep: &mut dyn FnMut(&str),
) -> Result<()> {
    if let Some(p) = src {
        rep(&format!("源文件: {}", p.display()));
    }
    rep(&format!("字符数: {}", fmt(text.chars().count())));
    rep(&format!(
        "全部字符（{} 个，按码点排序）: {}",
        vocab.size(),
        show_chars(&vocab.itos)
    ));
    rep(&format!("词表大小: {}", vocab.size()));
    let train = data::load_bin(&dir.join("train.bin"))?;
    let val = data::load_bin(&dir.join("val.bin"))?;
    rep(&format!("train: {} tokens", fmt(train.len())));
    rep(&format!("val: {} tokens", fmt(val.len())));
    rep(&format!("输出: {}\\{{train.bin, val.bin, meta.json, input.txt}}", dir.display()));
    // 自检：把 val 开头 80 个 id 解码回去，能还原出正常文字才说明 bin 和 meta 对得上
    let head: Vec<i32> = val.iter().copied().take(80).collect();
    rep(&format!(
        "自检解码（val 前 {} 个 token）: {}",
        head.len(),
        serde_json::to_string(&vocab.decode(&head))?
    ));
    Ok(())
}

/// 从文本文件建词表（.txt / .md；.docx / .pdf 目前请用网页版抽取）。
///
/// `dataset` 传 None 时自动命名：`文件名__内容 sha256 前 10 位`，与 webGPT server.js
/// 的规则逐字节一致 —— 同一个文件必定落到同一个目录（重传 = 原地重建），
/// 不同文件即使同名也互不影响；传 Some 则写进指定目录（重建旧数据集 / CLI 显式指定用）。
/// 返回（词表字符数，实际用的数据集名）
pub fn prepare_from_file(
    data_root: &Path,
    dataset: Option<&str>,
    src: &Path,
    rep: &mut dyn FnMut(&str),
) -> Result<(usize, String)> {
    // hash 用原始文件字节（和网页版 hash 上传 buffer 的做法一致），解码才是文本
    let bytes = fs::read(src).with_context(|| format!("读取 {} 失败", src.display()))?;
    let text = decode_text(&bytes)?;
    if let Some(why) = garbled_reason(&text) {
        bail!("内容看起来是乱码：{}。请换一份文本再导入", why);
    }
    let name = dataset
        .map(|s| s.to_string())
        .unwrap_or_else(|| auto_dataset_name(&file_base(src), &bytes));
    let dir = data::data_dir(data_root, &name);
    let vocab = data::prepare(&dir, &text, 0.1)?;
    report_prepared(&dir, &text, &vocab, Some(src), rep)?;
    Ok((vocab.size(), name))
}

/// 数据集目录名 = `文件名__内容 sha256 前 10 位`，与 webGPT 网页版完全同一条规则
pub fn auto_dataset_name(base: &str, raw: &[u8]) -> String {
    format!("{}__{}", sanitize_base(base), &crate::hash::sha256_hex(raw)[..10])
}

/// 粘贴文本建的数据集目录名：`文本_<内容 sha256 前 6 位>_<导入时间>`。
/// 时间用本地时间 `YYYY-MM-DD HH_MM_SS` —— 冒号在 Windows 目录名里非法，时分秒用 `_` 分隔。
/// 已有老目录保持原样不动，只有新导入的才按这个格式取名
pub fn pasted_dataset_name(raw: &[u8]) -> String {
    format!("文本_{}_{}", &crate::hash::sha256_hex(raw)[..6], local_timestamp())
}

/// 本地时间 `YYYY-MM-DD HH_MM_SS`。没引时间库：Windows 直接调 kernel32 的 GetLocalTime
#[cfg(windows)]
fn local_timestamp() -> String {
    #[repr(C)]
    struct SystemTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        ms: u16,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLocalTime(t: *mut SystemTime);
    }
    let mut t = SystemTime {
        year: 0,
        month: 0,
        day_of_week: 0,
        day: 0,
        hour: 0,
        minute: 0,
        second: 0,
        ms: 0,
    };
    unsafe { GetLocalTime(&mut t) };
    format!(
        "{:04}-{:02}-{:02} {:02}_{:02}_{:02}",
        t.year, t.month, t.day, t.hour, t.minute, t.second
    )
}

/// 非 Windows 没 GetLocalTime，退回 UTC（本项目实际只在 Windows 上跑）
#[cfg(not(windows))]
fn local_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (days, rem) = (secs / 86400, secs % 86400);
    // days -> (y, m, d)，Howard Hinnant 的 civil_from_days
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    format!(
        "{:04}-{:02}-{:02} {:02}_{:02}_{:02}",
        y,
        m,
        d,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// 文件名 -> 目录名前缀：去扩展名、路径分隔符 / 空白 / 非法字符换成 `-`、
/// 掐掉首尾的 `-.`、最长 28 字符（webGPT server.js 的 sanitizeFileBase 同款）
fn file_base(src: &Path) -> String {
    sanitize_base(
        &src.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
    )
}

fn sanitize_base(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if matches!(ch, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_whitespace()
        {
            out.push('-');
        } else {
            out.push(ch);
        }
    }
    let trimmed: String =
        out.trim_matches(|c| c == '-' || c == '.').chars().take(28).collect();
    if trimmed.is_empty() {
        "data".to_string()
    } else {
        trimmed
    }
}

/* -------------------------------------------------------------------- */
/* 目录扫描（给界面下拉框用）                                              */
/* -------------------------------------------------------------------- */

pub struct DatasetInfo {
    pub name: String,
    pub has_bins: bool,
    pub vocab: usize,
    pub chars: usize,
}

pub fn list_datasets(root: &Path) -> Vec<DatasetInfo> {
    let mut out = Vec::new();
    let dir = root.join("data");
    if let Ok(rd) = fs::read_dir(&dir) {
        for e in rd.flatten() {
            if !e.path().is_dir() {
                continue;
            }
            let name = e.file_name().to_string_lossy().to_string();
            let has_bins = e.path().join("train.bin").exists();
            let mut vocab = 0usize;
            let mut chars = 0usize;
            if let Ok(b) = fs::read(e.path().join("train.bin")) {
                chars = b.len() / 2;
            }
            if let Ok(raw) = fs::read_to_string(e.path().join("meta.json")) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                    vocab = v.get("vocab_size").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                }
            }
            out.push(DatasetInfo { name, has_bins, vocab, chars });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub struct ModelInfo {
    pub name: String,
    pub iter_num: i64,
    pub best_val_loss: f32,
    pub dataset: String,
    pub size: usize,
}

/// 扫 <root>/output/ 下的训练结果（与 data/ 同级统一收着，目录名 = 数据集名）；只读 ckpt.json 头尾各几 KB
/// （整个文件可能有几十 MB）
pub fn list_models(root: &Path) -> Vec<ModelInfo> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(root.join("output")) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || !e.path().is_dir() {
                continue;
            }
            let ck = e.path().join("ckpt.json");
            if !ck.exists() {
                continue;
            }
            let (iter_num, best_val_loss, dataset) = peek_ckpt(&ck).unwrap_or((0, 0.0, String::new()));
            let size = fs::metadata(&ck).map(|m| m.len() as usize).unwrap_or(0);
            out.push(ModelInfo { name, iter_num, best_val_loss, dataset, size });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn peek_ckpt(path: &Path) -> Option<(i64, f32, String)> {
    let len = fs::metadata(path).ok()?.len();
    let take = len.min(8192);
    use std::io::{Read, Seek, SeekFrom};
    let mut f = fs::File::open(path).ok()?;
    let mut head = vec![0u8; take as usize];
    f.read_exact(&mut head).ok()?;
    // 头尾各读一块：本项目写的 ckpt 按字母序把 iter_num / dataset 排在文件头部，
    // 网页版 JS 写的排在尾部——两边格式互通，所以两头都要认
    let mut text = String::from_utf8_lossy(&head).to_string();
    if len > take {
        let mut tail = vec![0u8; take as usize];
        f.seek(SeekFrom::End(-(take as i64))).ok()?;
        f.read_exact(&mut tail).ok()?;
        text.push_str(&String::from_utf8_lossy(&tail));
    }
    let iter_num = find_num(&text, "iter_num")? as i64;
    let best = find_num(&text, "best_val_loss").unwrap_or(0.0) as f32;
    let dataset = find_str(&text, "dataset").unwrap_or_default();
    Some((iter_num, best, dataset))
}

fn find_num(s: &str, key: &str) -> Option<f64> {
    let at = s.rfind(&format!("\"{}\"", key))?;
    let rest = &s[at..];
    let colon = rest.find(':')? + 1;
    let bytes = rest.as_bytes();
    let mut end = colon;
    while end < bytes.len()
        && (bytes[end].is_ascii_digit() || matches!(bytes[end], b'-' | b'.' | b'e' | b'E' | b'+'))
    {
        end += 1;
    }
    rest[colon..end].trim().parse().ok()
}

fn find_str(s: &str, key: &str) -> Option<String> {
    let at = s.rfind(&format!("\"{}\"", key))?;
    let rest = &s[at..];
    let colon = rest.find(':')? + 1;
    let q1 = rest[colon..].find('"')? + colon + 1;
    let q2 = rest[q1..].find('"')? + q1;
    Some(rest[q1..q2].to_string())
}

/* -------------------------------------------------------------------- */

pub fn fmt(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn human_size(bytes: usize) -> String {
    if bytes > 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / 1048576.0)
    } else {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    }
}

fn rand_seed() -> u32 {
    // 没有 rand crate，就用时间 + 地址凑一个足够随机的数
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() ^ (d.as_secs() as u32))
        .unwrap_or(1337);
    let p = &t as *const u32 as u64;
    (t ^ (p as u32)) | 1
}
