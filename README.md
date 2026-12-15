# RustGPT —— 用 Rust 重写 nanoGPT

> nanoGPT 的 **Rust 版**：字符级 GPT，整套反向传播手写（不用 torch），矩阵乘用 rayon 按输出行并行，
> 外面套一个 egui 桌面训练控制台。模型结构、超参、命令行参数名、`ckpt.json` 格式都对齐
> [nanoGPT](https://github.com/karpathy/nanoGPT) 和本仓库的 JS 版 [`../webGPT`](../webGPT)。

## 上游 / 致谢

| 项 | 说明 |
| --- | --- |
| 原作者仓库 | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)（MIT）——模型、训练流程、参数名、默认超参都来自这里 |
| 姊妹项目 | [`../webGPT`](../webGPT) —— 同一套算法的纯 JS 版，两边数据集和模型可以互拷 |
| 语料 | [karpathy/char-rnn](https://github.com/karpathy/char-rnn) 的 tinyshakespeare（1,115,394 字符，词表 65） |
| 本项目与它的关系 | 不是 fork，是逐模块对照重写；除 `gui.rs`（上游没有界面）外，每个文件都能找到对应的 `.py` / `.js`（见第 4 节） |

**章节**：1. 快速开始 · 2. 界面 · 3. 命令行 · 4. 目录结构 · 5. 与 webGPT 互通 · 6. 实测 · 7. 常见问题

nanoGPT 的三条 Python 命令在这里一一对应，另外补了一个 `gradcheck`：

| nanoGPT（Python） | RustGPT（CLI） |
| --- | --- |
| `python data/shakespeare_char/prepare.py` | `rustgpt prepare --input=...` |
| `python train.py config/train_shakespeare_char.py` | `rustgpt train --dataset=shakespeare_char` |
| `python sample.py --out_dir=...` | `rustgpt sample --out_dir=output/shakespeare_char` |
| —（原仓库只有打印版的 grad check） | `rustgpt gradcheck` —— 数值微分对拍全量反向传播，通过退出码 0 |

在 nanoGPT 之外，这个仓库还做了这些：

| 能力 | 说明 |
| --- | --- |
| 桌面控制台 | egui：左栏四步（工作目录 / 数据集 / 训练 / 生成），中间实时日志 + loss 折线，右边生成结果 |
| 数据集按内容隔离 | 传文件自动命名 `文件名__hash前10位`，粘贴文字叫 `文本_hash前6位_导入时间`（如 `文本_a5d0b6_2026-12-05 12_23_56`）；同名不同内容互不覆盖，老目录保持原名 |
| 跨语言互通 | `ckpt.json` 和 webGPT 双向互通，可互拷继续训 / 采样（第 5 节） |
| 中文语料 | txt 依次按 UTF-8 → GBK → Big5 解码，明显乱码直接拦截 |
| rayon 并行 | 矩阵乘按输出行切分，结果与单线程**逐位一致** |

---

## 1. 快速开始

环境（Windows + MSVC，其他平台没验证过）：

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install Rustlang.Rustup      # 装完新开终端
```

编译（训练一定加 `--release`，debug 慢一个数量级）：

```powershell
cd E:\develop\server\python\rustGPT
cargo build --release               # 产物 target\release\rustgpt.exe
```

两条路，任选一条。

### A. 界面（推荐）

```powershell
cargo run --release                 # 或者双击 target\release\rustgpt.exe
```

左边从上到下就是四步：**选数据集 → 建词表 → 开始训练 → 生成文本**；中间运行日志 + loss 折线，
右边生成结果。顶栏三个按钮：

- **停止**：协作式取消，当前这一轮跑完就存盘退出，进度不丢，勾「续训」接着跑
- **梯度自检**：旁路任务，训练中点它不影响训练、也不会让「停止」按钮变灰
- **刷新**：重扫 `data/` 和 `output/`

### B. 命令行

```powershell
target\release\rustgpt.exe gradcheck                                       # 1) 梯度对拍，几秒
target\release\rustgpt.exe prepare --input=E:\path\input.txt               # 2) 建词表（不给名字 = 文件名__hash）
target\release\rustgpt.exe train --dataset=shakespeare_char                # 3) 训练，产物落 output/shakespeare_char
target\release\rustgpt.exe sample --out_dir=output/shakespeare_char --prompt="KING:"   # 4) 采样
```

语法 `rustgpt <命令> --key=value ...`：横线自动转下划线（`--max-iters` == `--max_iters`），
`--resume` 不带 `=` 等于 `true`，布尔值认 `true/1/yes/on`。记不住参数就跑 `rustgpt help`。

---

## 2. 界面

- 界面结构和网页版一致，三块：左栏参数、中间日志（`iter NNNN` 补齐成定宽、单行截断带斑马纹）、右边结果
- 「工作目录」卡片可以换 `data/` 和 `output/` 的根目录，跑任务时不给切
- 数字参数框删空后显示「范围 x~y」占位；建词表会把源文本存成数据集里的 `input.txt`，
  所以选中旧数据集直接点「建词表」就能原地重建，不必重新选文件
- 训练产物、日志、loss 折线与 CLI 完全一致 —— 界面按钮调的就是同一套 `jobs.rs`

---

## 3. 命令行

`--root` 不写就是本项目自己的目录（exe 往上找带 `Cargo.toml` 的那层）。
`train` / `sample` 读 `<root>/data/<数据集>/`，写 `<root>/output/<数据集名>/`。

### train 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--dataset=` | `shakespeare_char` | 读 `data/<名字>/train.bin、val.bin、meta.json` |
| `--out_dir=` | `output/<dataset>` | 也可写绝对路径；`--out=` 是别名 |
| `--max_iters=` | `5000` | 总轮数 |
| `--batch_size=` | `12` | 每轮并行序列数 |
| `--block_size=` | `256` | 上下文长度，续训时不能大于 ckpt 里的值 |
| `--n_layer=` / `--n_head=` / `--n_embd=` | `6` / `6` / `384` | 结构参数，只在新建模型时生效 |
| `--dropout=` | `0.2` | 小语料过拟合就调大，`0` 关掉 |
| `--bias=` | `false` | 线性层是否带偏置 |
| `--learning_rate=` | `1e-3` | 峰值学习率（warmup / cosine 衰减自动跟着 max_iters 算） |
| `--eval_interval=` | `2000` | 每隔多少轮算 val loss 并按需存 ckpt |
| `--log_interval=` | `10` | 每隔多少轮打一行日志 |
| `--resume=` | `false` | 读 `<out_dir>/ckpt.json` 接着训 |
| `--seed=` | `1337` | 初始化 + 取 batch 的种子 |

其余参数（`gradient_accumulation_steps`、`weight_decay`、`beta1/beta2`、`grad_clip`、`warmup_iters`、
`lr_decay_iters`、`min_lr`、`decay_lr`、`eval_iters`、`final_sample_tokens`）跑 `rustgpt help` 看全表。

### sample 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--out_dir=` | `output/` 下唯一那个模型目录 | 从里面的 `ckpt.json` 读模型 |
| `--dataset=` | 取 ckpt 里记录的 | 找不到词表时用 |
| `--prompt=` | 空（从随机 token 开头） | 开头文字 |
| `--num_samples=` / `--max_new_tokens=` | `2` / `200` | 生成几段、每段多长 |
| `--temperature=` / `--top_k=` | `0.8` / `200` | 越小越保守，`0` = 贪心 |
| `--seed=` | 随机并打印出来 | 填回去就能复现同一段文字 |

### prepare

`--input=` 必填；`--dataset=` 可选。不给名字就按 `文件名__内容hash`（sha256 前 10 位，与 webGPT 规则逐字节一致）
自动命名，同一文件重传 = 落回同一目录覆盖重建。词表按字符建，train/val 按 9:1 切，
产出 `meta.json / train.bin / val.bin / input.txt`。

---

## 4. 目录结构

| 文件 | 作用 | 对应 JS 版 |
| --- | --- | --- |
| `tensor.rs` | arena 式自动微分：并行 `Vec` + `usize` 下标，`Op` 枚举存局部反向公式 | `src/tensor.js` |
| `model.rs` | Block / 因果注意力 / GELU / weight tying | `src/model.js` |
| `optim.rs` | AdamW + 梯度裁剪 + warmup/cosine 学习率 | `src/optim.js` |
| `data.rs` | 读写 bin/meta、按字符分词、`get_batch` | `src/dataLoader.js`、`src/tokenizer.js` |
| `ckpt.rs` | `base64(f32LE)` 权重字典的存读 | `src/checkpoint.js` |
| `rng.rs` | mulberry32，与 JS 版逐位一致（同 seed 同权重） | `src/rng.js` |
| `hash.rs` | 手写 SHA-256，数据集命名用（不加依赖） | `server.js` 的 sha256 |
| `gradcheck.rs` | 数值微分对拍 + 16 线程 vs 1 线程一致性 | `gradcheck.js` |
| `jobs.rs` | prepare / train / sample，CLI 和界面共用 | `train.js`、`sample.js` |
| `gui.rs` | egui 界面（圆角卡片、中文字体、loss 折线） | `public/` |
| `main.rs` | 命令行分发 | 各脚本的 argv 解析 |

两个 Rust 特有写法：不用 `Rc<RefCell<Tensor>>`（节点存在并行数组里，反向直接倒序遍历，省掉 DFS 拓扑排序）；
每轮结束 `trim()` 把数组截断到参数节点数，等价于 JS 靠 GC 丢掉激活值。

```
rustGPT/
├── src/                   ← 上表
├── data/<数据集>/          ← input.txt / train.bin / val.bin / meta.json
├── output/<数据集>/         ← ckpt.json（权重 + 配置 + 进度），目录名和 data/ 一一对应
└── Cargo.toml             ← eframe / rayon / anyhow / serde / base64 / encoding_rs / rfd
```

---

## 5. 与 webGPT 互通（已实测）

`ckpt.json` 结构两边完全一致（参数名和 PyTorch 对齐，如 `transformer.h.0.attn.c_attn.weight`），所以：

```powershell
# RustGPT 读网页版的模型（只读，不往 webGPT 里写）
rustgpt.exe sample --root=E:\develop\server\python\webGPT --out_dir=output/人性的弱点__ba7450a012 --dataset=人性的弱点__ba7450a012 --prompt="你要记住"

# 反过来：网页版读 RustGPT 的模型（给绝对路径）
node sample.js --out_dir=E:\develop\server\python\rustGPT\output\shakespeare_char --start="KING:"
```

RustGPT 也能接着网页版的模型继续训：把 `data/<数据集>/` 和 `output/<模型>/` 各拷一份过来，
`train --resume=true`。注意 `--block_size` 不能超过 ckpt 里的值，否则报「序列长度超过 block_size」；
`n_layer/n_head/n_embd/bias/dropout` 等结构参数以 ckpt 为准。

**每个项目各用各的目录**：RustGPT 默认只读写自己的 `data/` 和 `output/`，不往 `../webGPT` 里写；
要读对方的产物，拷过来或者显式把 `--root` 指过去。

---

## 6. 实测

- **gradcheck**：抽查 196 个分量 0 超容差（最大相对误差 1.05e-2，f32 数值微分噪声量级）；
  16 线程 vs 单线程 loss 差 0.00e0、梯度不一致分量 0 个
- **训练**：shakespeare_char，4 层 / 4 头 / 128 维 / batch 12 × block 128，参数量 812,288；
  120 iter：train 4.2118 → 2.5656、val 4.2051 → 2.5595，48 秒，ckpt 4.1 MB；
  裸轮约 280ms ≈ 5400 tok/s（纯 CPU，16 线程）
- **跨语言**：Rust 读网页版中文 ckpt 出中文、`node sample.js` 读 Rust 的 ckpt、`--resume=true` 接 JS 模型再训写回，三条都跑通

---

## 7. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| `linker 'link.exe' not found` / `MSVC 14.0 or greater is required` | 没装 C++ 生成工具，见第 1 节；装完重开终端 |
| 训练比预期慢一个数量级 | 忘了 `--release` |
| 续训报「序列长度 X 超过 block_size Y」 | 命令行的 `--block_size` 比 ckpt 里的大，按 ckpt 的 `model_args` 填 |
| 一开训 lr 就等于 min_lr | 余弦衰减终点默认 `= max_iters`，续训起始 iter 已接近它；把 `--max_iters` 给大些 |
| 界面中文是方块 | 系统里找不到候选字体（simhei → NotoSansSC → STZHONGS → simsun），改 `gui.rs` 的列表 |
| 删不掉 `target/` | rust-analyzer 或杀毒占着，关掉 IDE 的 Rust 插件再删 |
| gradcheck 报某分量超容差 | 算子的反向公式错了，按报错里的参数名去 `tensor.rs` 找对应 `Op` 分支 |

## 已知限制

- 只有 f32、只有 CPU；矩阵乘用 rayon 按输出行并行，注意力仍是单线程（和 JS 版一样）
- `block_size` 受 checkpoint 限制，续训不能改大
- 只有字符级模型，和 nanoGPT 的默认玩法一致
