# RustGPT

webGPT 的 Rust 桌面版：字符级 GPT，**手写反向传播**（不用 torch），带一个 egui 训练控制台。

- 算法逻辑对齐 [nanoGPT](https://github.com/karpathy/nanoGPT) / 本仓库的 JS 版 `../webGPT`
- 界面结构照抄网页版：左边选工作目录 / 选数据集 / 填参数 / 三个动作，中间实时日志 + loss 曲线，右边生成结果
- **工作目录各用各的**：默认就是本项目目录，`data/` 和 `output/`（训练结果统一收在这里）都落在里面，不往 webGPT 里写（详见第 4 节）
- 视觉是深色圆角卡片：三档底色拉开层级（窗口 / 卡片 / 输入框），卡片 12px、控件 7px 圆角，无渐变、无阴影
- 日志用等宽字体把 `iter NNNN` 补齐成定宽、单行截断带斑马纹，一屏只画最近 800 行
- 数字参数框删空后会显示「范围 x~y」的占位提示；建词表把源文本存成数据集目录里的 `input.txt`，
  所以重开软件后选中旧数据集、直接点「建词表」就能重建，不必重新选文件
- 数据集不用起名：传文件自动叫 **文件名__内容hash**（sha256 前 10 位，与 webGPT 网页版同一条规则），
  粘贴文字自动叫 **文本__内容hash**；同一文件重传 = 落回同一目录原地重建
- 训练产物（`train.bin` / `meta.json` / `ckpt.json`）与网页版**格式双向通用**，要互读就把文件拷进自己目录

> 命名说明：Cargo 包名要求 snake_case，所以 `[package] name = "rustGPT"`、
> 可执行文件叫 `rustgpt.exe`；对外可见的文字（窗口标题、帮助、日志里的 `runtime` 字段）统一写 RustGPT。

---

## 1. 安装环境（Windows）

本项目只在 Windows + MSVC 上验证过（host: `x86_64-pc-windows-msvc`）。

**① 装 C++ 生成工具**（链接 `ring`/`wgpu` 等 native 依赖需要 `link.exe` 和 Windows SDK）

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

已经装过 Visual Studio 2022 且勾了「使用 C++ 的桌面开发」就可以跳过这步。

**② 装 Rust 工具链**（rustup 会顺带装 stable 的 `rustc` + `cargo`）

```powershell
winget install Rustlang.Rustup
```

或者手动下 [rustup-init.exe](https://win.rustup.rs/x86_64)，一路回车用默认选项即可。

**③ 新开一个终端验证**（装完必须重开终端，PATH 才生效）

```powershell
rustc -V                          # rustc 1.99.1
cargo -V                          # cargo 1.99.1
rustup show active-toolchain      # stable-x86_64-pc-windows-msvc (default)
```

本机实测用的就是这三个版本。

**④（可选）国内网络下载依赖慢**，给 cargo 配镜像。编辑 `%USERPROFILE%\.cargo\config.toml`：

```toml
[source.crates-io]
replace-with = 'rsproxy-sparse'
[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"
```

**⑤ 中文字体**。egui 自带字体没有汉字，代码里会依次尝试这些系统字体：
`simhei.ttf` → `NotoSansSC-VF.ttf` → `STZHONGS.TTF` → `simsun.ttc`（见 `src/gui.rs` 的 `apply_style`）。
Windows 自带就有，无需处理；Linux/macOS 上跑要自己改这个候选列表，否则界面中文会显示成方块。

---

## 2. 创建 / 编译

代码已经在本目录（`E:\develop\server\python\rustGPT`），直接编译即可：

```powershell
cd E:\develop\server\python\rustGPT
cargo build --release
```

首次编译要把 `eframe` / `wgpu` / `winit` 整条依赖链编一遍，几分钟；之后是增量，秒级。
产物在 `target\release\rustgpt.exe`。

**训练一定要加 `--release`**：同一个模型，debug 版比 release 慢一个数量级。
`Cargo.toml` 里已经把 `[profile.dev] opt-level = 1`，所以 `cargo run`（debug）跑界面调试也够用。

想从零建同款工程：

```powershell
cargo new rustGPT --bin
```

然后把 `Cargo.toml` 的依赖换成：

```toml
[dependencies]
eframe = "0.38"        # 窗口 + egui
rayon = "1"            # 矩阵乘按输出行并行
anyhow = "1"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
base64 = "0.22"        # ckpt 里的权重是 base64(f32LE)
encoding_rs = "0.8"    # 中文 txt 常是 GBK/Big5
rfd = "0.15"           # 「浏览…」文件对话框
```

---

## 3. 启动

### 界面（默认命令）

```powershell
cargo run --release          # 或者双击 target\release\rustgpt.exe
```

窗口分三块：左栏数据集/训练参数/生成参数，中间运行日志 + loss 折线，右边生成结果。
顶栏有「梯度自检」「刷新」和跑任务时才可点的「停止」——协作式取消：训练把**当前这一轮**
跑完就存盘退出，进度不丢，勾上「续训」可以接着跑；训练过程中顶栏会显示 `iter/总轮数` 和当前 loss。
运行日志标题栏有「清空」。

### 命令行

语法 `cargo run --release -- <命令> --key=value ...`；编好之后直接 `.\target\release\rustgpt.exe <命令> ...`，参数完全一样、启动更快。
解析规则见 `main.rs` 的 `parse_args`：横线写法会自动转下划线（`--max-iters=200` == `--max_iters=200`），
只写 `--resume` 不带 `=` 等于 `true`，布尔值认 `true / 1 / yes / on`，其它都算 `false`。
记不住参数就跑 `cargo run --release -- help`（`--help` / `-h` 也一样），会把下面这几张参数名表打到终端。

下面四条把**每个命令支持的全部参数**都展开了，整行复制就能跑（值就是本机实测跑过的那组）。
`--root` 不写就是本项目自己的目录；`train` / `sample` 用的是 `<root>/data/` 下的数据集，
本机那份是从网页版 `data/` 拷过来的（见第 4 节）：

```powershell
# gradcheck —— 没有任何参数，模型写死在 gradcheck.rs 里；通过退出码 0，不通过 1
cargo run --release -- gradcheck

# prepare —— --input 必填；--dataset 可选，不给就自动 = 文件名__内容hash（同名文件重跑覆盖重建）
cargo run --release -- prepare --root=E:\develop\server\python\rustGPT --input=E:\develop\server\python\webGPT\data\shakespeare_char\input.txt --dataset=demo_shakespeare

# train —— 27 个参数全展开（这组值实测 120 轮：loss 4.2118 -> 2.5656，val 2.5595）
cargo run --release -- train --root=E:\develop\server\python\rustGPT --dataset=shakespeare_char --out_dir=output/shakespeare_char --max_iters=120 --batch_size=12 --gradient_accumulation_steps=1 --block_size=128 --n_layer=4 --n_head=4 --n_embd=128 --dropout=0.2 --bias=false --learning_rate=1e-3 --warmup_iters=6 --lr_decay_iters=120 --min_lr=1e-4 --decay_lr=true --eval_interval=60 --eval_iters=20 --log_interval=10 --weight_decay=0.1 --beta1=0.9 --beta2=0.95 --grad_clip=1.0 --seed=1337 --resume=false --final_sample_tokens=120

# sample —— 9 个参数全展开（--seed 填回同一个数就能复现同一段文字）
cargo run --release -- sample --root=E:\develop\server\python\rustGPT --out_dir=output/shakespeare_char --dataset=shakespeare_char --prompt="KING:" --num_samples=2 --max_new_tokens=200 --temperature=0.8 --top_k=200 --seed=7
```

#### train 参数全表

「CLI 默认值」= 该参数不写时代码实际取的值。

| 参数 | CLI 默认值 | 说明 |
| --- | --- | --- |
| `--root=` | RustGPT 自己的项目目录（exe 往上找带 `Cargo.toml` 的那层） | 数据集和模型输出的根目录 |
| `--dataset=` | `shakespeare_char` | 读 `<root>/data/<名字>/train.bin、val.bin、meta.json` |
| `--out_dir=` | `output/<dataset>` | 不写时收进 `<root>/output/<数据集名>/`（与 `data/` 一一对应）；显式给的相对路径相对 `--root` 解析，写绝对路径也认 |
| `--max_iters=` | `5000` | 总训练轮数 |
| `--batch_size=` | `12` | 每轮并行序列数 |
| `--gradient_accumulation_steps=` | `1` | 累积几个 micro-batch 再更新，等效 batch = 两者乘积 |
| `--block_size=` | `256` | 上下文长度；续训时必须等于 ckpt 里的值 |
| `--n_layer=` | `6` | Transformer 层数 |
| `--n_head=` | `6` | 注意力头数，必须整除 `n_embd` |
| `--n_embd=` | `384` | 隐藏层宽度 |
| `--dropout=` | `0.2` | 小语料过拟合就调大，`0` 关掉 |
| `--bias=` | `false` | 线性层是否带偏置（关掉更省参数） |
| `--learning_rate=` | `1e-3` | 峰值学习率 |
| `--warmup_iters=` | `max_iters / 20` | 线性预热轮数 |
| `--lr_decay_iters=` | `max_iters` | 余弦衰减终点 |
| `--min_lr=` | `learning_rate / 10` | 衰减下限 |
| `--decay_lr=` | `true` | `false` 就是恒定学习率不衰减 |
| `--eval_interval=` | `2000` | 每隔多少轮算一次 val loss，并按需存 ckpt |
| `--eval_iters=` | `20` | 算 val loss 时取多少个 batch 平均 |
| `--log_interval=` | `10` | 每隔多少轮打一行日志 |
| `--weight_decay=` | `0.1` | AdamW 权重衰减 |
| `--beta1=` / `--beta2=` | `0.9` / `0.95` | Adam 一阶 / 二阶动量 |
| `--grad_clip=` | `1.0` | 梯度范数裁剪，`0` 关掉 |
| `--seed=` | `1337` | 权重初始化 + 取 batch 的种子 |
| `--resume=` | `false` | `true` 则先读 `<out_dir>/ckpt.json` 接着训 |
| `--final_sample_tokens=` | `120` | 训完自动生成多少 token，`0` 跳过 |
| `--out=` | 同 `--out_dir` | 别名 |

结构参数（`n_layer / n_head / n_embd / block_size / bias / dropout`）只在**新建模型**时生效；
带 `--resume=true` 时以 ckpt 里的 `model_args` 为准，命令行填得不一样会报「序列长度超过 block_size」。

#### sample 参数全表

| 参数 | CLI 默认值 | 说明 |
| --- | --- | --- |
| `--root=` | 同上，RustGPT 自己的项目目录 | 找不到词表时会去 `<root>/data` 兜底 |
| `--out_dir=`（或 `--out=`） | `output/` 下恰好只有一个模型目录时直接用它；多个/零个则报错列出候选 | 从里面的 `ckpt.json` 读模型 |
| `--dataset=` | 不写就用 ckpt 记录的 `config.dataset` | ckpt 没记名字时才必须填 |
| `--prompt=` | 空（从随机 token 开头） | 开头文本 |
| `--num_samples=` | `2` | 生成几段 |
| `--max_new_tokens=` | `200` | 每段最多生成多少 token |
| `--temperature=` | `0.8` | 越小越保守，`0` 等于贪心解码 |
| `--top_k=` | `200` | 候选截断 |
| `--seed=` | 不填则随机取一个并打印出来 | 想复现就把日志里那个数填回去 |

#### prepare 参数

只认两个必填：`--input=`、`--root=`；`--dataset=` 可选。
**不给 `--dataset` 就自动命名**：目录名 = `文件名__内容hash` —— 对原始文件字节算 sha256
取前 10 位，与 webGPT 网页版 server.js 的规则逐字节一致（同一文件重传必定落回同一目录
覆盖重建，不同文件即使同名也互不影响；界面里粘贴的文字则叫 `文本__内容hash`）。
显式传 `--dataset=` 就写进指定目录，适合重建旧数据集。
词表按字符建，train/val 按 9:1 切（`jobs.rs` 里 `data::prepare(&dir, &text, 0.1)`），
产出 `meta.json` / `train.bin` / `val.bin`，**外加一份 `input.txt`**（源文本原样存档，
和 webGPT 数据集目录里那份一个角色）。界面里的「建词表」按钮调的是同一套，
而且不选新文件时可以直接在下拉框选中旧数据集重建 —— 用的就是目录里这份 `input.txt`。

日志逐行对齐网页版 `prepare.js`（`jobs.rs` 的 `report_prepared`）：字符数 → **全部字符**
（整份词表，按码点排序，控制字符打成 `\n` 这种可见形式）→ 词表大小 → train/val tokens →
写了哪些文件 → 自检解码。其中 train/val 是**从刚写盘的 .bin 读回来数**的，
所以那两行同时也是在验证写进去的东西能原样读出来。同一份文本，Rust 建出来的词表和
JS 版逐字符一致（实测《人性的弱点》2220 个字符、`train.bin` 都是 249,812 字节）。

### 第一次跑，按 gradcheck → prepare → train → sample 的顺序

在 `E:\develop\server\python\rustGPT` 下把上面四条整行依次贴进去。下面是本机实际跑出来的结果，
对不上就说明环境或代码有问题：

| 命令 | 该看到的关键行 |
| --- | --- |
| `gradcheck` | `✅ 并行一致性（16 线程 vs 1 线程）：loss 差 0.00e0，梯度不一致分量 0 个` → `结论: ✅ 反向传播正确` → `退出码 0` |
| `prepare` | `字符数: 1,115,394`、`全部字符（65 个，按码点排序）: \n !$&',-.3:;?ABC…z`、`词表大小: 65`、`train: 1,003,854 tokens`、`val: 111,540 tokens`、`输出: …\data\demo_shakespeare\{train.bin, val.bin, meta.json, input.txt}`、`自检解码（val 前 80 个 token）: "?\n\nGREMIO:\nGood morrow…"` |
| `train` | `参数量: 812,288`、`step 0: train loss 4.2118, val loss 4.2051` → `step 120: train loss 2.5656, val loss 2.5595`、`训练结束：120 iters，用时 0.8 分钟`、`最终 checkpoint: …（4.1 MB）` |
| `sample` | `加载模型 …\output\shakespeare_char\ckpt.json（4 层 / 4 头 / 隐藏维 128 / 训到 iter 120）`、`（2 段 / 400 个 token，用时 3.59 秒）` |

两处容易误读的地方：

- 日志里的 `time` 是「上一轮结束到这一轮结束」。`eval_interval` 命中的那几轮，评估要跑
  `eval_iters × 2 = 40` 次前向，这段时间被记进了当轮的 `time`，所以 `iter 0 / 60 / 120` 会显示
  5~6 秒、`tok/s` 掉到 300 上下；其余轮才是真实速度（实测约 280ms / 5400 tok/s）。nanoGPT 原样如此。
- loss 只取决于 seed 和参数，跟线程数无关——`gradcheck` 的并行一致性检查保证的就是这一点。
  上面那组数（4.2118 / 2.5656 / 2.5595）在显式传全参数和不传参数时逐位相同。

`prepare` 建的 `data\demo_shakespeare` 只是自检产物，不需要可以删。

---

## 4. 数据和产物放哪

工作目录由 `main.rs` 的 `default_root()` 决定：**从 exe 往上找到带 `Cargo.toml` 的那层**，
也就是 RustGPT 自己的项目目录（上面没有 `Cargo.toml` 时退回当前目录）。所以：

- **数据集**读 `<项目目录>/data/<名字>/`（导入文件自动命名 `文件名__内容hash`，粘贴文字叫 `文本__内容hash`）
- **模型**统一写到 `<项目目录>/output/<数据集名>/ckpt.json` —— `output/` 与 `data/` 同级、目录名一一对应，
  所有训练结果收在一起，不再散在项目根
- 命令行用 `--root=路径` 改根目录；界面上是卡片 0「工作目录」，输入路径或点「浏览…」选目录，
  再按「应用」（任务跑着的时候不给切）

**每个项目各用各的目录**：RustGPT 不往 `../webGPT/` 里写东西，两边不共用一份 `data/` ——
谁建的词表、谁的 ckpt 覆盖谁，事后查不清。要读网页版的语料/模型，把文件拷进本目录，
或者显式把 `--root` / 工作目录指过去（只读它没问题）。

中文 txt 会依次按 UTF-8 → GBK → Big5 解码，并拦截控制字符占比过高的明显乱码。

### 与网页版互通（已实测）

`ckpt.json` 的结构（`model` = `{参数名: {shape, data: base64(f32LE)}}` + `model_args` + `config`）
和 JS 版完全一致，参数名也和 PyTorch 对齐（`transformer.h.0.attn.c_attn.weight` 等），因此：

```powershell
# RustGPT 读网页版训练出的中文模型（全参数展开）。这条只读 webGPT 的 ckpt，不往里写东西
cargo run --release -- sample --root=E:\develop\server\python\webGPT --out_dir=output/人性的弱点__ba7450a012 --dataset=人性的弱点__ba7450a012 --prompt="你要记住" --num_samples=2 --max_new_tokens=200 --temperature=0.8 --top_k=200 --seed=7

# 反过来，网页版读 RustGPT 训练出的模型（给绝对路径，直接指向 rustGPT/output/ 下的 ckpt）
cd E:\develop\server\python\webGPT
node sample.js --out_dir=E:\develop\server\python\rustGPT\output\shakespeare_char --start="KING:" --seed=7
```

RustGPT 也能**接着网页版的模型继续训**（实测：读 JS 写出的 ckpt → 再训 4 轮 → 写回，loss 连续）。
续训会写 `ckpt.json` 和 `data/`，所以先把要用的两份都拷进本项目，别在网页版目录里改：

```powershell
# 词表（训练取 batch 要用）和 ckpt 各拷一份过来
Copy-Item -Recurse E:\develop\server\python\webGPT\data\人性的弱点__ba7450a012 E:\develop\server\python\rustGPT\data\
Copy-Item -Recurse E:\develop\server\python\webGPT\output\人性的弱点__ba7450a012 E:\develop\server\python\rustGPT\output\续训试验

# 再续训（全参数。n_layer/n_head/n_embd/block_size/bias/dropout 必须和 ckpt 里的一致）
cargo run --release -- train --root=E:\develop\server\python\rustGPT --dataset=人性的弱点__ba7450a012 --out_dir=output/续训试验 --resume=true --max_iters=320 --batch_size=12 --gradient_accumulation_steps=1 --block_size=64 --n_layer=4 --n_head=4 --n_embd=128 --dropout=0 --bias=false --learning_rate=1e-3 --warmup_iters=16 --lr_decay_iters=320 --min_lr=1e-4 --decay_lr=true --eval_interval=100 --eval_iters=20 --log_interval=10 --weight_decay=0.1 --beta1=0.9 --beta2=0.95 --grad_clip=1.0 --seed=1337 --final_sample_tokens=0
```

注意 `--block_size` / `--bias` 这类**结构参数**续训时不能随便填：模型结构以 ckpt 里的
`model_args` 为准（上面那份是 block_size=64、bias=false），而取 batch 用的是命令行的
`--block_size`，填大了会直接报「序列长度超过 block_size」。`--max_iters`、
`--learning_rate`、`--batch_size` 这些训练进度类的参数才可以用命令行覆盖。

---

## 5. 代码结构

| 文件 | 作用 | 对应 JS 版 |
| --- | --- | --- |
| `tensor.rs` | arena 式自动微分：并行 `Vec` 字段 + `usize` 下标，`Op` 枚举存局部反向公式 | `src/tensor.js` |
| `model.rs` | Block / 因果注意力 / GELU / weight tying，推理只算每行最后一个位置 | `src/model.js` |
| `optim.rs` | AdamW + 梯度裁剪 + warmup/cosine 学习率 | `src/optim.js` |
| `data.rs` | 读写 bin/meta、按字符分词、`get_batch` | `src/dataLoader.js`、`src/tokenizer.js` |
| `ckpt.rs` | base64(f32LE) 权重字典的存读 | `src/checkpoint.js` |
| `rng.rs` | mulberry32，与 JS 版逐位一致，所以同 seed 同权重 | `src/rng.js` |
| `gradcheck.rs` | 数值微分对拍 + 并行一致性检查 | `gradcheck.js` |
| `hash.rs` | 手写 SHA-256，给数据集自动命名用（不加依赖，与网页版 hash 逐字节一致） | `server.js` 的 `createHash('sha256')` |
| `jobs.rs` | prepare / train / sample 三个任务，CLI 和界面共用 | `train.js`、`sample.js` |
| `gui.rs` | egui 界面（圆角卡片主题、中文字体、loss 折线） | `public/index.html` + `app.js` |
| `main.rs` | 命令行分发 | 各脚本的 argv 解析 |

两个 Rust 特有的写法值得记一下：

1. **不用 `Rc<RefCell<Tensor>>`**。节点全存在 `Graph` 的几个并行数组里，反向时因为
   「节点一定排在输入之后」，直接 `for i in (0..=root).rev()` 就行，省掉 JS 版那套 DFS 拓扑排序。
2. **`trim()` 手动回收**。参数永远是图的前 P 个节点，每轮结束把数组截断到 P，
   等价于 JS 靠 GC 丢掉上一轮的激活值；`debug_assert_eq!(g.len(), p_nodes)` 盯着别泄漏。

---

## 6. 当前状态（实测）

- `gradcheck`：抽查 196 个参数分量，0 个超容差，最大相对误差 1.053e-2（落在
  `transformer.ln_f.bias[2]`，是 f32 数值微分的噪声量级）；初始 loss 2.5760
  （随机猜的期望是 ln(13) ≈ 2.5649）；16 线程与单线程 loss 差 0.00e0、梯度不一致分量 0 个
- 训练：shakespeare_char，4 层 / 4 头 / 128 维 / batch 12 × block 128，参数量 812,288；
  120 iter 走下来 train 4.2118 → 2.5656、val 4.2051 → 2.5595，用时 48 秒，ckpt 4.1 MB；
  裸轮约 280ms ≈ 5400 tok/s（纯 CPU，16 线程）
- 跨语言：Rust 读网页版中文 ckpt 出中文、`node sample.js` 读 Rust 的 ckpt、
  `--resume=true` 接 JS 模型再训 20 轮写回，三条都实测跑通
- 界面：`rustgpt.exe` 正常启动，中文走系统黑体；圆角卡片主题已截图逐项核对（卡片/输入框/按钮圆角、字号、日志左对齐、首屏停在第一张卡片）

## 7. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| `linker 'link.exe' not found` | 没装 C++ 生成工具，见第 1 步①；装完要重开终端 |
| `Microsoft Visual C++ 14.0 or greater is required` | 同上 |
| 训练比预期慢一个数量级 | 忘了 `--release`（debug 没开 O3） |
| 续训报「序列长度 X 超过 block_size Y」 | 命令行的 `--block_size` 比 ckpt 里的大，按 ckpt 的 `model_args` 填 |
| 一开训 lr 就等于 min_lr | 余弦衰减终点默认 = `max_iters`，而续训起始 iter 已经接近它；把 `--max_iters` 给大些或显式传 `--lr_decay_iters=` |
| 界面中文是方块 | 系统里找不到那四个候选字体，改 `gui.rs` 的字体列表 |
| 界面文字发灰、按钮上的字几乎看不见 | 两个坑，都已在 `gui.rs` 的 `apply_look` 里兜住：① egui 0.38 按主题存了 Light/Dark 两套 style，`set_visuals` 只写当前那套，Windows 是浅色主题就会切到 Light、深底配色整套失效（现在两套都写、主题钉死 Dark）；② `RichText` 不给颜色时用的是 egui 的占位中灰，不跟着 `override_text_color` 走，所以按钮里的 `RichText` 必须显式 `.color(TEXT)` |
| 日志一行行居中、不像表 | 别用 `Ui::put` 画整行文字，它内部是 `centered_and_justified` 布局。要左对齐就用 `allocate_ui_with_layout(size, Layout::top_down(Align::LEFT), ..)`（`log_row` 里踩过） |
| 左侧面板一打开就停在半路，看不见第一张卡片 | `Frame` 套在 `ScrollArea` 里时，头几帧内容高度还没量准。`App` 用 `pin_side_top` 计数，前几帧强制 `.scroll_offset(Vec2::ZERO)` 钉住顶部 |
| 删不掉旧的编译目录 | `rust-analyzer` 或杀毒软件占着 `target/`，关掉 IDE 的 Rust 插件再删 |
| gradcheck 报某个分量超容差 | 该算子的反向公式错了，按报错里的参数名回 `tensor.rs` 找对应 `Op` 分支 |

## 8. 已知限制

- 只有 f32，没有 webGPT 那套 worker 线程池 + SharedArrayBuffer；矩阵乘用 rayon 按输出行切
- 注意力是单线程实现（和 JS 版一样，只有 linear 走并行）
- `block_size` 受训练时的 checkpoint 限制，续训不能改大
