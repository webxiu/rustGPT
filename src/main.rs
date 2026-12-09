//! RustGPT —— nanoGPT 的 Rust 复刻 + egui 桌面控制台
//!
//! 用法：
//!   cargo run                # 打开界面（默认）
//!   cargo run -- gradcheck   # 先验证反向传播对不对
//!   cargo run -- prepare --input=E:\a.txt                  # 数据集名自动 = 文件名__内容hash
//!   cargo run -- train --dataset=mytext --max_iters=2000   # 产物写到 output/mytext
//!   cargo run -- sample --out_dir=mytext --prompt=从前
//!
//! 默认工作目录是 RustGPT 自己的项目目录，`data/` 与 `output/`（训练结果统一收着）都落在里面；
//! 每个项目各用各的目录，绝不往隔壁 webGPT/ 里写东西（要读它的产物用 `--root=` 指过去）。

mod ckpt;
mod data;
mod gradcheck;
mod gui;
mod hash;
mod jobs;
mod model;
mod optim;
mod rng;
mod tensor;

use anyhow::Result;
use std::collections::HashMap;
use std::path::PathBuf;

/// 数据集 / 模型输出放哪：**只用 RustGPT 自己的目录**，不去蹭隔壁 webGPT 的。
/// 从 exe 往上找到带 `Cargo.toml` 的那层就是项目根（`cargo run` 时 cwd 本来也在这层）；
/// 单独把 exe 拷走时上面没有 Cargo.toml，退回当前目录，界面上也能手动改
pub fn default_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        while let Some(d) = dir {
            if d.join("Cargo.toml").is_file() {
                return d.to_path_buf();
            }
            dir = d.parent();
        }
    }
    PathBuf::from(".")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "gui".to_string());
    let kv = parse_args(&args);
    // --help / -h 不以非 -- 开头，会被当成「无参数 = 开界面」，所以先单独拦一下
    if kv.contains_key("help") || kv.contains_key("h") {
        help();
        return;
    }

    let r = match cmd.as_str() {
        "gui" | "" => gui::run(),
        "help" | "-h" => {
            help();
            Ok(())
        }
        "gradcheck" => gradcheck::run(&mut |s| println!("{}", s))
            .map(|ok| println!("退出码 {}", if ok { 0 } else { 1 })),
        "prepare" => cli_prepare(&kv),
        "train" => cli_train(&kv),
        "sample" => cli_sample(&kv),
        other => {
            println!("未知命令: {}\n", other);
            help();
            Ok(())
        }
    };
    if let Err(e) = r {
        eprintln!("\n错误: {:?}", e);
        std::process::exit(1);
    }
}

fn help() {
    println!(
        "RustGPT —— nanoGPT 的 Rust 复刻（字符级 GPT，手写反向传播）\n\
         参数一律写成 --key=value；横线自动当下划线（--max-iters == --max_iters）；\n  \
         只写 --resume 不带等号相当于 true。\n  \
         --root 缺省 = RustGPT 自己的项目目录，data/ 与 output/（训练结果统一收着）都落在里面，\n  \
         不与 webGPT 混放。\n\n  \
         命令：\n  \
         (无参数)   打开 egui 界面\n  \
         gradcheck  数值微分对拍，无参数\n  \
         prepare    建词表 --root= --input=路径 [--dataset=名字]（不给就自动 文件名__内容hash）\n  \
         train      训练（参数见下）\n  \
         sample     生成（参数见下）\n  \
         help       打印本帮助\n\n  \
         train:  --root --dataset [--out_dir/--out，缺省 output/<数据集>] --max_iters --batch_size\n  \
         --gradient_accumulation_steps --block_size --n_layer --n_head --n_embd\n  \
         --dropout --bias --learning_rate --warmup_iters --lr_decay_iters --min_lr\n  \
         --decay_lr --eval_interval --eval_iters --log_interval --weight_decay\n  \
         --beta1 --beta2 --grad_clip --seed --resume --final_sample_tokens\n\n  \
         sample: --root [--out_dir/--out，缺省 = output/ 里唯一的那个模型目录] --dataset\n  \
         --prompt --num_samples\n  \
         --max_new_tokens --temperature --top_k --seed\n\n  \
         每个参数的默认值和说明见 README.md 第 3 节。\n"
    );
}

fn cli_prepare(kv: &HashMap<String, String>) -> Result<()> {
    let root = root(kv);
    let src = need(kv, "input")?;
    // 不给 --dataset 就按「文件名__内容hash」自动命名（与网页版同一条规则）
    let dataset = kv.get("dataset").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let (_, name) = jobs::prepare_from_file(
        &root,
        dataset.as_deref(),
        &PathBuf::from(&src),
        &mut |s| println!("{}", s),
    )?;
    println!("\n数据集落在 data\\{}\\", name);
    println!("下一步：cargo run -- train --dataset={}", name);
    Ok(())
}

fn cli_train(kv: &HashMap<String, String>) -> Result<()> {
    let root = root(kv);
    let dataset = get(kv, "dataset", "shakespeare_char");
    let mut o = jobs::TrainOpts::default();
    o.data_root = root.clone();
    o.dataset = dataset.clone();
    // 显式给的 --out_dir 保持老语义（相对 --root 解析）；不写则和界面一致，收进 output/ 下
    let out = kv
        .get("out_dir")
        .or_else(|| kv.get("out"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    o.out_dir = match out {
        Some(p) if PathBuf::from(&p).is_absolute() => PathBuf::from(&p),
        Some(p) => root.join(&p),
        None => root.join("output").join(&dataset),
    };
    o.batch_size = get_usize(kv, "batch_size", o.batch_size);
    o.gradient_accumulation_steps =
        get_usize(kv, "gradient_accumulation_steps", o.gradient_accumulation_steps);
    o.block_size = get_usize(kv, "block_size", o.block_size);
    o.n_layer = get_usize(kv, "n_layer", o.n_layer);
    o.n_head = get_usize(kv, "n_head", o.n_head);
    o.n_embd = get_usize(kv, "n_embd", o.n_embd);
    o.dropout = get_f32(kv, "dropout", o.dropout);
    o.bias = get_bool(kv, "bias", o.bias);
    o.learning_rate = get_f32(kv, "learning_rate", o.learning_rate);
    o.max_iters = get_usize(kv, "max_iters", o.max_iters);
    o.eval_interval = get_usize(kv, "eval_interval", o.eval_interval);
    o.eval_iters = get_usize(kv, "eval_iters", o.eval_iters);
    o.log_interval = get_usize(kv, "log_interval", o.log_interval);
    o.weight_decay = get_f32(kv, "weight_decay", o.weight_decay);
    o.beta1 = get_f32(kv, "beta1", o.beta1);
    o.beta2 = get_f32(kv, "beta2", o.beta2);
    o.grad_clip = get_f32(kv, "grad_clip", o.grad_clip);
    o.seed = get_usize(kv, "seed", o.seed as usize) as u32;
    o.resume = get_bool(kv, "resume", o.resume);
    o.final_sample_tokens = get_usize(kv, "final_sample_tokens", o.final_sample_tokens);
    o.lr = optim::LrConfig {
        learning_rate: o.learning_rate,
        warmup_iters: get_usize(kv, "warmup_iters", o.max_iters / 20),
        lr_decay_iters: get_usize(kv, "lr_decay_iters", o.max_iters),
        min_lr: get_f32(kv, "min_lr", o.learning_rate / 10.0),
        decay_lr: get_bool(kv, "decay_lr", true),
    };
    let mut rep = jobs::Reporter::stdout();
    jobs::train(&o, &mut rep)?;
    Ok(())
}

fn cli_sample(kv: &HashMap<String, String>) -> Result<()> {
    let root = root(kv);
    let mut o = jobs::SampleOpts::default();
    o.data_root = root.clone();
    let out = kv
        .get("out_dir")
        .or_else(|| kv.get("out"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    o.out_dir = match out {
        Some(p) if PathBuf::from(&p).is_absolute() => PathBuf::from(&p),
        Some(p) => root.join(&p),
        // 没指定就去 output/ 里找：恰好一个模型目录就直接用；多个或零个让用户挑
        None => {
            let models = jobs::list_models(&root);
            let names = models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join("、");
            if models.len() == 1 {
                root.join("output").join(&models[0].name)
            } else {
                anyhow::bail!(
                    "没给 --out_dir=，output/ 下找到 {} 个训练结果：{}；请指定要用的那个",
                    models.len(),
                    if names.is_empty() { "（空）" } else { names.as_str() }
                )
            }
        }
    };
    o.dataset = if kv.contains_key("dataset") { Some(get(kv, "dataset", "")) } else { None };
    o.prompt = get(kv, "prompt", "");
    o.num_samples = get_usize(kv, "num_samples", o.num_samples);
    o.max_new_tokens = get_usize(kv, "max_new_tokens", o.max_new_tokens);
    o.temperature = get_f32(kv, "temperature", o.temperature);
    o.top_k = get_usize(kv, "top_k", o.top_k);
    o.seed = kv.get("seed").and_then(|s| s.trim().parse().ok());
    let mut rep = jobs::Reporter::stdout();
    jobs::sample(&o, &mut rep)?;
    Ok(())
}

/* -------------------------------------------------------------------- */
/* --key=value 解析（对应 nanoGPT 的 configurator.py，只是简化版）         */
/* -------------------------------------------------------------------- */

fn parse_args(args: &[String]) -> HashMap<String, String> {
    let mut kv = HashMap::new();
    for a in args {
        if let Some(rest) = a.strip_prefix("--") {
            if let Some((k, v)) = rest.split_once('=') {
                kv.insert(k.replace('-', "_"), v.to_string());
            } else {
                kv.insert(rest.replace('-', "_"), "true".to_string());
            }
        }
    }
    kv
}

fn root(kv: &HashMap<String, String>) -> PathBuf {
    match kv.get("root") {
        Some(r) => PathBuf::from(r),
        None => default_root(),
    }
}

fn get(kv: &HashMap<String, String>, key: &str, default: &str) -> String {
    kv.get(key).cloned().unwrap_or_else(|| default.to_string())
}

fn need(kv: &HashMap<String, String>, key: &str) -> Result<String> {
    kv.get(key)
        .cloned()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| anyhow::anyhow!("缺少参数 --{}=", key))
}

fn get_usize(kv: &HashMap<String, String>, key: &str, default: usize) -> usize {
    kv.get(key).and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn get_f32(kv: &HashMap<String, String>, key: &str, default: f32) -> f32 {
    kv.get(key).and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn get_bool(kv: &HashMap<String, String>, key: &str, default: bool) -> bool {
    match kv.get(key) {
        Some(v) => matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        None => default,
    }
}
