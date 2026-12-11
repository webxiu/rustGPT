//! data.rs —— 对应 webGPT 的 src/tokenizer.js + src/dataLoader.js + prepare.js 的写文件部分
//!
//! 磁盘格式和 JS 版**完全一致**，所以两边的文件可以互拷着读（各自用自己的 data/ 目录）：
//!   train.bin / val.bin —— uint16 小端的 token id 流
//!   meta.json          —— { vocab_size, itos: ["a",…], stoi: {"a":0,…} }
//!   input.txt          —— 建词表时的源文本，两边的数据集目录里都留着这份

use crate::rng::Rng;
use anyhow::{anyhow, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

#[derive(Clone)]
pub struct Vocab {
    pub itos: Vec<char>,
    pub stoi: HashMap<char, usize>,
}

impl Vocab {
    /// 字符级词表：去重 + 按码点排序（和 JS 里 [...set].sort() 的结果一致）
    pub fn from_text(text: &str) -> Vocab {
        let mut set: BTreeMap<char, ()> = BTreeMap::new();
        for ch in text.chars() {
            set.insert(ch, ());
        }
        let itos: Vec<char> = set.keys().copied().collect();
        let mut stoi = HashMap::new();
        for (i, c) in itos.iter().enumerate() {
            stoi.insert(*c, i);
        }
        Vocab { itos, stoi }
    }

    pub fn size(&self) -> usize {
        self.itos.len()
    }

    /// 字符串 -> token id；语料里没出现过的字符直接跳过（Python 版会 KeyError）
    pub fn encode(&self, s: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&id) = self.stoi.get(&ch) {
                out.push(id as i32);
            }
        }
        out
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if id >= 0 && (id as usize) < self.itos.len() {
                s.push(self.itos[id as usize]);
            }
        }
        s
    }

    fn meta_json(&self) -> serde_json::Value {
        let mut stoi = serde_json::Map::new();
        let mut itos = Vec::with_capacity(self.itos.len());
        for (i, c) in self.itos.iter().enumerate() {
            stoi.insert(c.to_string(), serde_json::json!(i));
            itos.push(serde_json::json!(c.to_string()));
        }
        serde_json::json!({
            "vocab_size": self.itos.len(),
            "itos": itos,
            "stoi": stoi,
        })
    }
}

pub fn load_meta(dir: &Path) -> Result<Vocab> {
    let path = dir.join("meta.json");
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("未找到 {}，请先建词表", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&raw)?;
    let itos_val = v.get("itos").and_then(|x| x.as_array()).ok_or_else(|| anyhow!("meta.json 缺少 itos"))?;
    let mut itos = Vec::with_capacity(itos_val.len());
    for it in itos_val {
        let s = it.as_str().ok_or_else(|| anyhow!("itos 元素不是字符串"))?;
        // 词表按字符建，遇到代理对（emoji 等）取第一个 char 即可
        match s.chars().next() {
            Some(c) => itos.push(c),
            None => itos.push(' '),
        }
    }
    let mut stoi = HashMap::new();
    for (i, c) in itos.iter().enumerate() {
        stoi.insert(*c, i);
    }
    Ok(Vocab { itos, stoi })
}

pub fn load_bin(path: &Path) -> Result<Vec<i32>> {
    let bytes = fs::read(path)
        .with_context(|| format!("未找到 {}，请先建词表", path.display()))?;
    if bytes.len() % 2 != 0 {
        anyhow::bail!("{} 长度不是 uint16 的整数倍", path.display());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]) as i32)
        .collect())
}

fn save_bin(path: &Path, tokens: &[i32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(tokens.len() * 2);
    for &t in tokens {
        bytes.extend_from_slice(&(t as u16).to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

/// 从原始文本生成 train.bin / val.bin / meta.json（对应 prepare.js 的核心 20 行），
/// 顺带把源文本存成 input.txt —— 和 webGPT 数据集目录里那份一个角色，
/// 「重新建词表」没有新文件时就拿它重来
pub fn prepare(dir: &Path, text: &str, val_frac: f64) -> Result<Vocab> {
    fs::create_dir_all(dir)?;
    let vocab = Vocab::from_text(text);
    let tokens = vocab.encode(text);
    if tokens.len() < 100 {
        anyhow::bail!("文本太短（{} 个字符），至少需要 100 个", tokens.len());
    }
    let n = tokens.len();
    let split = ((n as f64) * (1.0 - val_frac)) as usize;
    save_bin(&dir.join("train.bin"), &tokens[..split])?;
    save_bin(&dir.join("val.bin"), &tokens[split..])?;
    fs::write(dir.join("meta.json"), vocab.meta_json().to_string())?;
    fs::write(dir.join("input.txt"), text)?;
    Ok(vocab)
}

/// 随机取一个 batch：x 是输入，y 是 x 右移一位（预测下一个字符）
pub fn get_batch(data: &[i32], b: usize, t: usize, rng: &mut Rng) -> (Vec<i32>, Vec<i32>) {
    let n = data.len();
    let mut x = vec![0i32; b * t];
    let mut y = vec![0i32; b * t];
    // 数据比窗口还短时 n - t - 1 会下溢成天文数字，索引当场 panic（jobs::train 开训前
    // 已经拦过一次，这个 saturating 只是兜底）：退化成从 0 起按能切的长度切，不够的留 0
    let span = n.saturating_sub(t + 1);
    for bb in 0..b {
        // -1 是因为 y 要取偏移 1..t+1
        let off = if span == 0 { 0 } else { rng.randint(span) };
        let take = t.min(n.saturating_sub(off + 1));
        x[bb * t..bb * t + take].copy_from_slice(&data[off..off + take]);
        y[bb * t..bb * t + take].copy_from_slice(&data[off + 1..off + 1 + take]);
    }
    (x, y)
}

/// data/<dataset> 目录（和 JS 版同一个约定）
pub fn data_dir(root: &Path, dataset: &str) -> std::path::PathBuf {
    root.join("data").join(dataset)
}
