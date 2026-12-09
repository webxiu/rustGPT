//! ckpt.rs —— 对应 webGPT 的 src/checkpoint.js
//!
//! 存档格式刻意和 JS 版一致：JSON + base64(Float32 小端)。
//! 于是 webGPT 网页版训出来的 ckpt.json 可以在这里接着训练 / 采样，反过来也一样。

use crate::model::{Model, ModelConfig};
use crate::tensor::Graph;
use anyhow::Result;
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use std::collections::HashMap;
use std::path::Path;

pub struct Ckpt {
    pub model_args: ModelConfig,
    pub iter_num: i64,
    pub best_val_loss: f32,
    pub dataset: Option<String>,
    pub state: HashMap<String, Vec<f32>>,
}

fn f32_to_b64(v: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    B64.encode(&bytes)
}

fn b64_to_f32(s: &str) -> Result<Vec<f32>> {
    let bytes = B64.decode(s)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// 保存权重；返回文件字节数（用来在界面上显示「xx MB」）
pub fn save(
    path: &Path,
    g: &Graph,
    model: &Model,
    model_args: &ModelConfig,
    config: &serde_json::Value,
    iter_num: i64,
    best_val_loss: f32,
) -> Result<usize> {
    let mut tensors = serde_json::Map::new();
    for (&node, name) in model.params.iter().zip(model.names.iter()) {
        let (rows, cols) = (g.rows[node], g.cols[node]);
        // 一维参数（bias / LN 的 γβ）写成 [n]，和 JS 版的 shape 对齐
        let shape = if rows == 1 {
            serde_json::json!([cols])
        } else {
            serde_json::json!([rows, cols])
        };
        tensors.insert(
            name.clone(),
            serde_json::json!({ "shape": shape, "data": f32_to_b64(&g.data[node]) }),
        );
    }
    let obj = serde_json::json!({
        "model": tensors,
        "model_args": serde_json::to_value(model_args)?,
        "config": config,
        "iter_num": iter_num,
        "best_val_loss": best_val_loss,
    });
    let text = serde_json::to_string(&obj)?;
    std::fs::write(path, &text)?;
    Ok(text.len())
}

pub fn load(path: &Path) -> Result<Ckpt> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("读取 {} 失败: {}（请先训练，或检查目录名）", path.display(), e))?;
    let v: serde_json::Value = serde_json::from_str(&raw)?;
    let mut state = HashMap::new();
    if let Some(model) = v.get("model").and_then(|m| m.as_object()) {
        for (name, t) in model {
            let data = t
                .get("data")
                .and_then(|d| d.as_str())
                .ok_or_else(|| anyhow::anyhow!("参数 {} 缺少 data", name))?;
            state.insert(name.clone(), b64_to_f32(data)?);
        }
    } else {
        anyhow::bail!("checkpoint 里没有 model 字段，可能不是训练产物");
    }
    let args_val = v
        .get("model_args")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let model_args: ModelConfig = serde_json::from_value(args_val)
        .map_err(|e| anyhow::anyhow!("model_args 解析失败: {}", e))?;
    let dataset = v
        .get("config")
        .and_then(|c| c.get("dataset"))
        .and_then(|d| d.as_str())
        .map(|s| s.to_string());
    Ok(Ckpt {
        model_args,
        state,
        dataset,
        iter_num: v.get("iter_num").and_then(|x| x.as_i64()).unwrap_or(0),
        best_val_loss: v
            .get("best_val_loss")
            .and_then(|x| x.as_f64())
            .unwrap_or(1e9) as f32,
    })
}
