//! gui.rs —— 对应 webGPT 的 public/index.html + app.js，桌面版
//!
//! 视觉：深色 + 圆角卡片。底色分三档（窗口 / 卡片 / 输入框）靠明暗拉开层级，
//! 控件 7px 圆角、卡片 12px 圆角，参数排成「标签 | 控件」两列，
//! 日志用等宽字体把 `iter NNNN` 补齐成定宽，整块就是一张对齐的表。
//! 交互结构和网页版一致：左边选工作目录 / 选数据集 / 填参数 / 三个动作，中间实时日志，右边生成结果。

use crate::jobs::{self, DatasetInfo, ModelInfo, Progress, Reporter};
use crate::optim::LrConfig;
use anyhow::Result;
use eframe::egui::{self, Color32, FontData, FontFamily, RichText, ScrollArea, Stroke, Vec2};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};

/// 底色只有这三档：BG 是窗口和面板，CARD 是卡片和日志行，FIELD 是输入框里的井。
/// 分层全靠明暗，不靠描边和阴影。文字一律往亮了调：BG 才 21 的灰度，
/// TEXT 不到 240、MUTED 不到 170 就发闷看不清。
const BG: Color32 = Color32::from_rgb(21, 23, 27);
const CARD: Color32 = Color32::from_rgb(31, 34, 40);
const CARD_ALT: Color32 = Color32::from_rgb(37, 41, 48); // 日志斑马纹 / 禁用态
const FIELD: Color32 = Color32::from_rgb(15, 17, 21);
const LINE_C: Color32 = Color32::from_rgb(52, 57, 66);
const TEXT: Color32 = Color32::from_rgb(240, 242, 246);
const MUTED: Color32 = Color32::from_rgb(172, 180, 192);
const ACCENT: Color32 = Color32::from_rgb(96, 165, 250);
/// 强调色压暗一档：主按钮描边、序号小块、选中态底
const ACCENT_DIM: Color32 = Color32::from_rgb(52, 82, 118);
/// 强调色这支蓝本身够亮，主按钮上的字必须是深色，白字压上去对比不足
const ON_ACCENT: Color32 = Color32::from_rgb(11, 13, 17);
const WARN: Color32 = Color32::from_rgb(240, 190, 110);
const ERR: Color32 = Color32::from_rgb(245, 130, 130);
const OK: Color32 = Color32::from_rgb(112, 202, 148);

/// 圆角两档：卡片 12、控件 7。下拉菜单和 tooltip 跟着这两档走，
/// 否则卡片是圆的、弹出来一层方盒子，很割裂
const R_CARD: u8 = 12;
const R_WIDGET: u8 = 7;

/// 日志最多留这么多行，否则训练几千轮以后界面会越来越卡
const MAX_LOG_LINES: usize = 2500;
/// 但一屏只画最近这么多行：几千行全铺出来既卡，也是一堵看不完的文字墙
const LOG_VIEW: usize = 800;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Info,
    Ok,
    Warn,
    Err,
    Muted,
}

impl Level {
    fn color(self) -> Color32 {
        match self {
            Level::Ok => OK,
            Level::Warn => WARN,
            Level::Err => ERR,
            Level::Muted => MUTED,
            Level::Info => TEXT,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Preparing,
    Training,
    Sampling,
    Checking,
}

enum Msg {
    Line(Level, String),
    Prog(usize, usize, f32),
    Curve(Vec<f32>),
    Result(String),
    /// focus：完成后「模型」下拉框选中它；pick：完成后「数据集」下拉框选中它
    Finished {
        ok: bool,
        what: String,
        focus: Option<String>,
        pick: Option<String>,
    },
}

/// 下拉框里能删的两类东西：数据集（连带同名的 output 模型）和模型（只删 output 里的）
#[derive(Clone, Copy, PartialEq, Eq)]
enum DelKind {
    Dataset,
    Model,
}

/// 训练 / 生成参数。默认值只写在 `Default` 这一处：
/// App::new 初始化拿 `Params::default()`，顶栏「重置参数」也是赋回 `Params::default()`，
/// 以后加参数或改默认值都只改这里
struct Params {
    // 训练参数
    batch_size: usize,
    grad_accum: usize,
    block_size: usize,
    n_layer: usize,
    n_head: usize,
    n_embd: usize,
    dropout: f32,
    bias: bool,
    learning_rate: f32,
    max_iters: usize,
    eval_interval: usize,
    log_interval: usize,
    resume: bool,
    seed: String,
    // 生成参数
    num_samples: usize,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    sample_seed: String,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            batch_size: 12,
            grad_accum: 1,
            block_size: 128,
            n_layer: 4,
            n_head: 4,
            n_embd: 128,
            dropout: 0.2,
            bias: false,
            learning_rate: 1e-3,
            max_iters: 2000,
            eval_interval: 500,
            log_interval: 10,
            resume: false,
            seed: "1337".into(),
            num_samples: 2,
            max_new_tokens: 200,
            temperature: 0.8,
            top_k: 200,
            sample_seed: String::new(),
        }
    }
}

pub struct App {
    /// 真正在用的工作目录：`<root>/data/<名字>/` 读词表，`<root>/output/<名字>/` 写模型。
    /// 每个项目各用各的目录，默认就是 RustGPT 自己这一层，不借用 webGPT 的
    root: PathBuf,
    /// 界面上「工作目录」输入框里的内容。和 root 分开存：按了「应用」才真的切目录，
    /// 否则边打字边重扫 data/ 列表会一直闪
    root_draft: String,
    phase: Phase,
    datasets: Vec<DatasetInfo>,
    dataset: String,
    models: Vec<ModelInfo>,
    model: String,

    /// 训练 / 生成参数，默认值见 `Params::default`
    params: Params,
    prompt: String,

    // 导入文本
    import_path: String,
    paste_text: String,

    /// 数字参数框里的草稿。参数本体还是 usize/f32，草稿只管「正在打的字」：
    /// 打字过程中草稿能解析成合法数就实时回写，解析不了就保留旧值，
    /// 失焦时草稿回填成参数真值 —— 这样删空后框里能显示「范围 x~y」的占位提示
    num_drafts: HashMap<String, String>,

    // 输出
    log: Vec<(Level, String)>,
    result: String,
    curve: Vec<f32>,
    progress: (usize, usize),
    prog_loss: f32,
    /// 左侧面板的滚动位置还要不要钉在顶部（还剩这么多帧）。卡片是 Frame 套 ScrollArea，
    /// 头几帧内容高度还没量准，滚动区会停在中间，一打开就看不见第一张「数据集」卡片
    pin_side_top: u8,

    /// 「停止」按钮的协作式取消标志：训练循环每个 iter 开头看一眼，命中就存盘退出
    cancel: std::sync::Arc<AtomicBool>,
    /// 训练线程是不是还活着。单独记一份，不跟 phase 混：梯度自检是旁路任务，
    /// 它跑起来不能把「训练中」这个状态和停止按钮一起清掉
    train_on: bool,
    /// 下拉框里点了 ✕ 之后待确认的删除目标；None = 没有确认弹窗
    del_target: Option<(DelKind, String)>,
    /// 顶栏「参数说明」那个窗开着没有
    help_open: bool,
    /// 说明窗刚打开时给滚动区钉顶用几帧：内容高度要几帧才量准，
    /// 不钉的话一打开会停在中间，看不见第一组参数
    help_pin: u8,

    tx: Sender<Msg>,
    rx: Receiver<Msg>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> App {
        apply_style(&cc.egui_ctx);
        let (tx, rx) = channel();
        let root = crate::default_root();
        let root_draft = root.display().to_string();
        let mut app = App {
            root,
            root_draft,
            phase: Phase::Idle,
            datasets: vec![],
            dataset: String::new(),
            models: vec![],
            model: String::new(),
            params: Params::default(),
            prompt: String::new(),
            import_path: String::new(),
            paste_text: String::new(),
            num_drafts: HashMap::new(),
            log: Vec::new(),
            result: String::new(),
            curve: Vec::new(),
            progress: (0, 0),
            prog_loss: 0.0,
            pin_side_top: 4,
            cancel: std::sync::Arc::new(AtomicBool::new(false)),
            train_on: false,
            del_target: None,
            help_open: false,
            help_pin: 0,
            tx,
            rx,
        };
        app.refresh_list();
        app.line(Level::Muted, &format!("工作目录：{}", app.root.display()));
        app.line(Level::Muted, "每个项目各用各的目录，不往 webGPT 里写");
        app.line(
            Level::Muted,
            "ckpt 格式和网页版相同，两边的 output/<数据集> 目录可以直接拷来拷去",
        );
        if app.datasets.is_empty() {
            app.line(
                Level::Warn,
                "这个目录的 data/ 下还没有数据集，请先导入一份 .txt / .md",
            );
        }
        app
    }

    /* ---------------- 小工具 ---------------- */

    fn line(&mut self, level: Level, s: &str) {
        if self.log.len() >= MAX_LOG_LINES {
            let drop = self.log.len() - MAX_LOG_LINES + 1;
            self.log.drain(..drop);
            self.log
                .insert(0, (Level::Muted, format!("…（前面 {} 行已截断）", drop)));
        }
        for sub in s.lines() {
            self.log.push((level, sub.to_string()));
        }
    }

    fn refresh_list(&mut self) {
        self.datasets = jobs::list_datasets(&self.root);
        if !self.datasets.iter().any(|d| d.name == self.dataset) {
            self.dataset = self
                .datasets
                .iter()
                .find(|d| d.has_bins)
                .or(self.datasets.first())
                .map(|d| d.name.clone())
                .unwrap_or_default();
        }
        self.models = jobs::list_models(&self.root);
        if !self.models.iter().any(|m| m.name == self.model) {
            self.model = self
                .models
                .last()
                .map(|m| m.name.clone())
                .unwrap_or_default();
        }
    }

    /// 下拉选项行尾那个 ×：推到行最右，但整体从右缘让开「滚动条 + 一条缝」——
    /// 浮动滚动条（项目默认）画在视口右缘、hover 还压着 bar_width，贴死就被它盖住
    fn del_mark(&mut self, ui: &mut egui::Ui, kind: DelKind, name: &str) {
        let btn_w = 20.0;
        let rest = ui.available_width();
        ui.add_space((rest - scroll_reserve(ui) - btn_w).max(2.0));
        let btn = egui::Button::new(RichText::new("×").color(ERR).size(15.0))
            .frame(false)
            .min_size(Vec2::new(btn_w, btn_w));
        let resp = ui.add_enabled(!self.busy(), btn).on_hover_text(match kind {
            DelKind::Dataset => "删除数据集（data 目录 + output 里的同名模型）",
            DelKind::Model => "删除模型（output 里的 ckpt）",
        });
        if resp.hovered() && !self.busy() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if resp.clicked() {
            self.del_target = Some((kind, name.to_string()));
            ui.close(); // 下拉先收起来，弹窗盖上来
        }
    }

    /// 弹层里的一行：名字（点它就选中）+ 行尾 ×。名字宽度先扣掉 × 和滚动条要让的位置，
    /// 太长的名字截断，不会把 × 顶到滚动条底下
    fn dd_row(&mut self, ui: &mut egui::Ui, kind: DelKind, name: &str, selected: bool) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let btn_w = 20.0;
            let name_w = (ui.available_width() - scroll_reserve(ui) - btn_w - 4.0).max(60.0);
            // 单独开一个定宽子区，把名字靠左摆（add_sized 会把字居中），
            // 名字超出就截断，不会把 × 顶到滚动条底下
            let picked = ui
                .allocate_ui_with_layout(
                    Vec2::new(name_w, 22.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.add(egui::Button::selectable(
                            selected,
                            RichText::new(name).size(14.0),
                        ))
                        .clicked()
                    },
                )
                .inner;
            if picked {
                match kind {
                    DelKind::Dataset => self.dataset = name.to_string(),
                    DelKind::Model => self.model = name.to_string(),
                }
                ui.close();
            }
            self.del_mark(ui, kind, name);
        });
    }

    /// 真删：数据集删 `data/<名字>` 连带 `output/<名字>`（模型离开词表也生成不了）；
    /// 模型只删 `output/<名字>`
    fn delete_target(&mut self, kind: DelKind, name: &str) {
        let dirs = match kind {
            DelKind::Dataset => vec![
                crate::data::data_dir(&self.root, name),
                self.root.join("output").join(name),
            ],
            DelKind::Model => vec![self.root.join("output").join(name)],
        };
        let mut errs = Vec::new();
        for dir in dirs.iter().filter(|d| d.exists()) {
            if let Err(e) = std::fs::remove_dir_all(dir) {
                errs.push(format!("{}：{e}", dir.display()));
            }
        }
        self.refresh_list();
        let what = match kind {
            DelKind::Dataset => "数据集",
            DelKind::Model => "模型",
        };
        if errs.is_empty() {
            self.line(Level::Ok, &format!("已删除{}：{}", what, name));
        }
        for e in errs {
            self.line(Level::Err, &format!("删除失败 — {e}"));
        }
    }

    /// 删除确认小窗。egui 没有内置 modal，居中小窗 + 两个按钮就够
    fn ui_delete_dialog(&mut self, ctx: &egui::Context) {
        let Some((kind, name)) = self.del_target.clone() else {
            return;
        };
        let (title, targets) = match kind {
            DelKind::Dataset => (
                format!("删除数据集「{}」？", name),
                vec![
                    format!("data\\{name}\\  →  词表、train/val、input.txt"),
                    format!("output\\{name}\\  →  训练出的模型"),
                ],
            ),
            DelKind::Model => (
                format!("删除模型「{}」？", name),
                vec![format!("output\\{name}\\  →  训练出的 ckpt")],
            ),
        };
        let mut confirm = false;
        let mut cancel = false;
        egui::Window::new("删除确认")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_max_width(420.0);
                ui.label(RichText::new(&title).color(TEXT).size(15.0));
                ui.add_space(6.0);
                let mut body = String::from("会一并删掉：\n");
                for t in &targets {
                    body.push_str(t);
                    body.push('\n');
                }
                ui.label(RichText::new(body.trim_end()).color(MUTED).size(13.0));
                ui.add_space(4.0);
                ui.label(RichText::new("删掉就找不回来了").color(ERR).size(13.0));
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("删除").color(ERR))
                                .min_size(Vec2::new(76.0, 30.0)),
                        )
                        .clicked()
                    {
                        confirm = true;
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new("取消").color(MUTED))
                                .min_size(Vec2::new(76.0, 30.0)),
                        )
                        .clicked()
                    {
                        cancel = true;
                    }
                });
            });
        if confirm {
            self.delete_target(kind, &name);
            self.del_target = None;
        } else if cancel {
            self.del_target = None;
        }
    }

    /// 顶栏「重置参数」：直接赋回 `Params::default()`，默认值的定义只在那一处。
    /// 目录、数据集、粘贴内容、提示词这些不是参数，不动
    fn reset_params(&mut self) {
        self.params = Params::default();
        // 数字框的草稿缓存也要清掉，否则输入框里还显示重置前敲的字
        self.num_drafts.clear();
        self.line(Level::Muted, "参数已重置为默认值");
    }

    /// 参数说明窗：顶栏按钮开的，居中、固定尺寸，里面一个滚动区。
    /// 每行是「参数名（中文）：默认值｜说明」，四段各一色，扫一眼就能分清
    fn ui_help(&mut self, ctx: &egui::Context) {
        if !self.help_open {
            return;
        }
        // 0.38 里 Context::screen_rect 没了，改用 content_rect：主窗口里能画的那块
        let scr = ctx.content_rect();
        let w = (scr.width() * 0.60).clamp(560.0, 760.0);
        let h = (scr.height() * 0.66).clamp(340.0, 700.0);
        let mut open = true;
        egui::Window::new(RichText::new("参数说明").size(16.0).strong().color(TEXT))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(w, h))
            .frame(
                egui::Frame::new()
                    .fill(CARD)
                    .corner_radius(egui::CornerRadius::same(R_CARD))
                    .stroke(Stroke::new(1.0, LINE_C))
                    .inner_margin(egui::Margin::symmetric(16, 12)),
            )
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("蓝字是参数名，绿字是默认/参考值；改之前先扫一眼")
                        .size(13.0)
                        .color(MUTED),
                );
                ui.add_space(8.0);
                let mut sa = ScrollArea::vertical().auto_shrink([false; 2]);
                if self.help_pin > 0 {
                    self.help_pin -= 1;
                    sa = sa.scroll_offset(Vec2::ZERO);
                }
                sa.show(ui, |ui| {
                    ui.set_width(ui.available_width());

                    help_section(ui, "数据与显存");
                    help_line(
                        ui,
                        "batch_size",
                        "批大小",
                        "默认 12",
                        "一次喂几条样本，8~64 常用；显存不够先降它，越大梯度越稳",
                    );
                    help_line(
                        ui,
                        "grad_accum",
                        "梯度累积",
                        "默认 1",
                        "攒几批梯度再更新一次，有效 batch ≈ batch_size × grad_accum",
                    );
                    help_line(
                        ui,
                        "block_size",
                        "上下文长度",
                        "默认 128",
                        "一次回看的 token 数；越大上下文越长，显存和耗时也跟着涨",
                    );

                    help_section(ui, "模型结构");
                    help_line(
                        ui,
                        "n_layer",
                        "层数",
                        "默认 4",
                        "叠几层 Transformer；越深越强也越慢，小语料 4~6 层够用",
                    );
                    help_line(
                        ui,
                        "n_head",
                        "注意力头数",
                        "默认 4",
                        "必须整除 n_embd：128 ÷ 4 头 = 每头 32 维，头多能关注不同模式",
                    );
                    help_line(
                        ui,
                        "n_embd",
                        "隐藏维度",
                        "默认 128",
                        "每个 token 的向量宽度，决定模型容量；取 64 的倍数好拆头数",
                    );
                    help_line(
                        ui,
                        "dropout",
                        "丢弃率",
                        "默认 0.2",
                        "训练时随机丢掉的比例；数据越少越要调大，0 表示不丢",
                    );
                    help_line(
                        ui,
                        "bias",
                        "偏置项",
                        "默认关",
                        "线性层的偏置 b；GPT-2 之后一般不开，参数更少、效果基本不变",
                    );

                    help_section(ui, "训练过程");
                    help_line(
                        ui,
                        "max_iters",
                        "训练步数",
                        "默认 2000",
                        "看右侧 loss 走平就停；太少欠拟合，一味加只是白费时间",
                    );
                    help_line(
                        ui,
                        "eval_interval",
                        "验证间隔",
                        "默认 500",
                        "每这么多步在验证集算一次 loss；调小曲线更细，但训练更慢",
                    );
                    help_line(
                        ui,
                        "log_interval",
                        "日志间隔",
                        "默认 10",
                        "每这么多步往中间日志打一行；调大日志更清爽，调小更密",
                    );
                    help_line(
                        ui,
                        "learning_rate",
                        "学习率",
                        "默认 1e-3",
                        "常用 3e-4 ~ 3e-3；太大 loss 上下跳飞，太小收敛极慢",
                    );
                    help_line(
                        ui,
                        "seed",
                        "随机种子",
                        "默认 1337",
                        "初始化权重与打乱顺序都用它；同 seed 重跑结果基本可复现",
                    );
                    help_line(
                        ui,
                        "resume",
                        "续训",
                        "默认关",
                        "从 output 里已有 ckpt 接着练，训练按钮同时变成「继续训练」",
                    );

                    help_section(ui, "生成文本");
                    help_line(
                        ui,
                        "num_samples",
                        "生成条数",
                        "默认 2",
                        "一次生成几段，结果并排放在右侧「生成结果」里",
                    );
                    help_line(
                        ui,
                        "max_new_tokens",
                        "生成长度",
                        "默认 200",
                        "每段最多生成多少 token；设太长容易跑成碎话，设短了话没说完",
                    );
                    help_line(
                        ui,
                        "temperature",
                        "温度",
                        "默认 0.8",
                        "小于 1 更稳更贴近语料，大于 1 更放飞，0 等于只取概率最高",
                    );
                    help_line(
                        ui,
                        "top_k",
                        "采样范围",
                        "默认 200",
                        "每步只在概率最高的 k 个里挑；k 小更稳、k 大更多样",
                    );
                    help_line(
                        ui,
                        "seed",
                        "生成种子",
                        "默认空",
                        "留空每次结果都不同，填整数可复现同一段生成",
                    );
                });
            });
        if !open {
            self.help_open = false;
        }
    }

    fn busy(&self) -> bool {
        self.phase != Phase::Idle
    }

    /// 输入框里的路径是不是已经等于当前工作目录
    fn root_applied(&self) -> bool {
        let draft = self.root_draft.trim();
        !draft.is_empty() && PathBuf::from(draft) == self.root
    }

    /// 把输入框里的路径变成真正的工作目录：换 root、回写输入框、重扫数据集和模型列表。
    /// 目录必须已经存在 —— 打错一个字母就新建一个空目录去训，比报错难查得多
    fn apply_root(&mut self) {
        let draft = self.root_draft.trim().to_string();
        let p = PathBuf::from(&draft);
        if draft.is_empty() || !p.is_dir() {
            self.line(Level::Err, &format!("工作目录无效或不存在：{draft}"));
            self.root_draft = self.root.display().to_string();
            return;
        }
        self.root = p;
        self.root_draft = self.root.display().to_string();
        self.refresh_list();
        self.line(Level::Ok, &format!("工作目录切到：{}", self.root.display()));
        if self.datasets.is_empty() {
            self.line(
                Level::Warn,
                "这个目录的 data/ 下还没有数据集，先导入一份 .txt / .md",
            );
        }
    }

    fn drain(&mut self) {
        // 先取出来再处理：self.rx.try_iter() 会在循环里借住 self
        let mut msgs = Vec::new();
        while let Ok(m) = self.rx.try_recv() {
            msgs.push(m);
        }
        for msg in msgs {
            match msg {
                Msg::Line(level, s) => self.line(level, &s),
                Msg::Prog(i, t, l) => {
                    self.progress = (i, t);
                    self.prog_loss = l;
                }
                Msg::Curve(v) => self.curve = v,
                Msg::Result(t) => self.result = t,
                Msg::Finished {
                    ok,
                    what,
                    focus,
                    pick,
                } => {
                    // 梯度自检是旁路任务：训练在跑时它结束，不能把 phase 清成 Idle，
                    // 否则停止按钮变灰、进度条消失，而训练其实还跑着
                    let check = what.starts_with("梯度自检");
                    if what.starts_with("训练") {
                        self.train_on = false;
                    }
                    if !check || !self.train_on {
                        self.phase = Phase::Idle;
                    }
                    if !check {
                        self.refresh_list();
                    }
                    if let Some(p) = pick {
                        self.dataset = p;
                    }
                    if let Some(f) = focus {
                        self.model = f;
                    }
                    self.line(
                        if ok { Level::Ok } else { Level::Err },
                        &format!("{}完成：{}", what, if ok { "✅" } else { "❌" }),
                    );
                }
            }
        }
    }

    fn train_opts(&self) -> jobs::TrainOpts {
        let mut o = jobs::TrainOpts::default();
        o.data_root = self.root.clone();
        o.dataset = self.dataset.clone();
        // 产物目录就用数据集名：output/<数据集>，和 data/<数据集> 一一对应
        o.out_dir = self.root.join("output").join(&self.dataset);
        // 「停止」按钮：把取消标志递给训练循环
        o.cancel = Some(std::sync::Arc::clone(&self.cancel));
        o.batch_size = self.params.batch_size;
        o.gradient_accumulation_steps = self.params.grad_accum;
        o.block_size = self.params.block_size;
        o.n_layer = self.params.n_layer;
        o.n_head = self.params.n_head;
        o.n_embd = self.params.n_embd;
        o.dropout = self.params.dropout;
        o.bias = self.params.bias;
        o.learning_rate = self.params.learning_rate;
        o.max_iters = self.params.max_iters;
        o.eval_interval = self.params.eval_interval;
        o.log_interval = self.params.log_interval;
        o.resume = self.params.resume;
        o.seed = self.params.seed.trim().parse().unwrap_or(1337);
        o.lr = LrConfig {
            learning_rate: self.params.learning_rate,
            warmup_iters: (self.params.max_iters / 20).max(1),
            lr_decay_iters: self.params.max_iters,
            min_lr: self.params.learning_rate / 10.0,
            decay_lr: true,
        };
        o
    }

    /* ---------------- 三个动作 ---------------- */

    fn start_train(&mut self) {
        if self.dataset.is_empty() {
            self.line(Level::Err, "还没有数据集，请先导入文本建词表");
            return;
        }
        // 新任务先把上一次的停止请求清掉
        self.cancel.store(false, Ordering::Relaxed);
        let opts = self.train_opts();
        let out_name = opts
            .out_dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string());
        let tx = self.tx.clone();
        self.phase = Phase::Training;
        self.train_on = true;
        self.progress = (0, opts.max_iters);
        self.curve.clear();
        self.line(
            Level::Ok,
            &format!("开始训练：{} → {}", opts.dataset, opts.out_dir.display()),
        );
        std::thread::spawn(
            move || match jobs::train(&opts, &mut reporter(tx.clone())) {
                Ok(o) => {
                    let _ = tx.send(Msg::Curve(o.curve));
                    if o.stopped {
                        let _ = tx.send(Msg::Line(
                            Level::Warn,
                            format!(
                                "训练停止：已跑 {} iters，进度已存盘，勾上「续训」可接着跑",
                                o.iters
                            ),
                        ));
                    } else {
                        let _ = tx.send(Msg::Line(
                            Level::Ok,
                            format!("共 {} iters，最好 val loss {:.4}", o.iters, o.best_val_loss),
                        ));
                    }
                    if !o.sample.trim().is_empty() {
                        let _ = tx.send(Msg::Result(o.sample));
                        let _ = tx.send(Msg::Line(
                            Level::Muted,
                            "训练末尾的采样预览已放到右侧「生成结果」".into(),
                        ));
                    }
                    let _ = tx.send(Msg::Finished {
                        ok: true,
                        what: if o.stopped {
                            "训练（已停止）"
                        } else {
                            "训练"
                        }
                        .into(),
                        focus: out_name,
                        pick: None,
                    });
                }
                Err(e) => fail(tx, "训练", e),
            },
        );
    }

    fn start_sample(&mut self) {
        if self.model.is_empty() {
            self.line(Level::Err, "还没有训练好的模型，请先训练");
            return;
        }
        let mut o = jobs::SampleOpts::default();
        o.data_root = self.root.clone();
        o.out_dir = self.root.join("output").join(&self.model);
        o.prompt = self.prompt.clone();
        o.num_samples = self.params.num_samples;
        o.max_new_tokens = self.params.max_new_tokens;
        o.temperature = self.params.temperature;
        o.top_k = self.params.top_k;
        o.seed = self.params.sample_seed.trim().parse().ok();
        let tx = self.tx.clone();
        self.phase = Phase::Sampling;
        self.result.clear();
        std::thread::spawn(move || match jobs::sample(&o, &mut reporter(tx.clone())) {
            Ok(text) => {
                let _ = tx.send(Msg::Result(text));
                let _ = tx.send(Msg::Finished {
                    ok: true,
                    what: "生成".into(),
                    focus: None,
                    pick: None,
                });
            }
            Err(e) => fail(tx, "生成", e),
        });
    }

    fn start_prepare(&mut self) {
        let mut path = self.import_path.trim().to_string();
        let pasted = self.paste_text.clone();
        // 没给新文件、也没粘贴文字：如果选中的数据集目录里有上次建词表存下的 input.txt，
        // 就原地重建那个数据集（名字不重新算，写回它自己）
        let mut rebuild_name = String::new();
        if path.is_empty() && pasted.trim().is_empty() {
            let selected = if self.dataset.trim().is_empty() {
                "custom".to_string()
            } else {
                self.dataset.clone()
            };
            let fallback = crate::data::data_dir(&self.root, &selected).join("input.txt");
            if fallback.is_file() {
                path = fallback.display().to_string();
                rebuild_name = selected;
                self.line(
                    Level::Muted,
                    &format!("没选新文件，用 {} 重建词表", fallback.display()),
                );
            }
        }
        let (root, pasted) = (self.root.clone(), pasted);
        let tx = self.tx.clone();
        self.phase = Phase::Preparing;
        std::thread::spawn(move || {
            let txc = tx.clone();
            let mut emit = move |s: &str| {
                let _ = txc.send(Msg::Line(Level::Info, s.to_string()));
            };
            let r: Result<(usize, String)> = (|| {
                if !path.is_empty() {
                    // 重建写回原目录；新文件不传名字，按「文件名__内容hash」自动落目录
                    let name = if rebuild_name.is_empty() {
                        None
                    } else {
                        Some(rebuild_name.as_str())
                    };
                    jobs::prepare_from_file(&root, name, &PathBuf::from(&path), &mut emit)
                } else if !pasted.trim().is_empty() {
                    if let Some(why) = jobs::garbled_reason(&pasted) {
                        anyhow::bail!("内容看起来是乱码：{}", why);
                    }
                    // 粘贴的文本：目录名 = 文本_hash前6位_导入时间（老目录不动，新加的按这个格式）
                    let name = jobs::pasted_dataset_name(pasted.as_bytes());
                    let dir = crate::data::data_dir(&root, &name);
                    let v = crate::data::prepare(&dir, &pasted, 0.1)?;
                    emit(&format!("用粘贴的文本建词表，数据集 {}", name));
                    jobs::report_prepared(&dir, &pasted, &v, None, &mut emit)?;
                    Ok((v.size(), name))
                } else {
                    anyhow::bail!(
                        "请先点「浏览…」选一个文本文件，或把文字粘贴到输入框里；\
                         要重建旧数据集就先在下拉框选中它（用目录里存的 input.txt）"
                    )
                }
            })();
            match r {
                Ok((n, name)) => {
                    let _ = tx.send(Msg::Line(
                        Level::Ok,
                        format!("词表建立完成：{} 个字符，数据集 {}", n, name),
                    ));
                    let _ = tx.send(Msg::Finished {
                        ok: true,
                        what: "建词表".into(),
                        focus: None,
                        pick: Some(name),
                    });
                }
                Err(e) => fail(tx, "建词表", e),
            }
        });
    }

    fn start_gradcheck(&mut self) {
        let tx = self.tx.clone();
        // 自检只是旁路算一遍数值梯度，训练并不停：所以训练在跑时不动 phase，
        // 状态药丸继续显示训练进度，停止按钮也照常可点
        if self.phase == Phase::Idle {
            self.phase = Phase::Checking;
        } else {
            self.line(Level::Muted, "训练不受影响，自检在后台并行跑（结果看日志）");
        }
        std::thread::spawn(move || {
            let txc = tx.clone();
            let mut emit = move |s: &str| {
                let _ = txc.send(Msg::Line(Level::Info, s.to_string()));
            };
            match crate::gradcheck::run(&mut emit) {
                Ok(ok) => {
                    let _ = tx.send(Msg::Finished {
                        ok,
                        what: "梯度自检".into(),
                        focus: None,
                        pick: None,
                    });
                }
                Err(e) => fail(tx, "梯度自检", e),
            }
        });
    }
}

fn fail(tx: Sender<Msg>, what: &str, e: anyhow::Error) {
    // anyhow 的多层上下文用 \n 串起来，逐行显示更好读
    let _ = tx.send(Msg::Line(Level::Err, format!("{}失败：{}", what, e)));
    let _ = tx.send(Msg::Finished {
        ok: false,
        what: what.into(),
        focus: None,
        pick: None,
    });
}

impl eframe::App for App {
    /// eframe 0.38 把原来 update() 干的两件事拆开了：
    /// logic() 只做「每帧逻辑」（收后台消息、催重绘），ui() 才允许画界面
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain();
        // 后台线程随时可能有新日志，主动定时重绘（不靠鼠标移动触发）
        ctx.request_repaint_after(std::time::Duration::from_millis(80));
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // 兜底：万一 eframe 又按系统主题把当前那套 style 换掉了，立刻贴回来。
        // apply_look 里 Light/Dark 两套都写过，所以正常情况下这个判断永远为假
        if ui.ctx().global_style().visuals.panel_fill != BG {
            apply_look(ui.ctx());
        }
        // egui 0.38 把 SidePanel / TopBottomPanel 合并成了 Panel::left/right/top，
        // 每块面板自己带 frame，内边距统一 14/12，卡片之间靠 item_spacing 撑开
        egui::Panel::top("head")
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(16, 10)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("RustGPT").size(19.0).strong().color(TEXT));
                    ui.label(RichText::new("训练控制台").size(13.0).color(MUTED));
                    ui.add_space(12.0);
                    status_pill(ui, self.phase, self.progress, self.prog_loss);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // right_to_left：先加的贴最右 —— 「停止」在最右。
                        // 只看训练线程在不在：梯度自检、生成这些旁路任务不该让它变灰
                        if ui
                            .add_enabled(
                                self.train_on,
                                egui::Button::new(RichText::new("停止").color(if self.train_on {
                                    ERR
                                } else {
                                    MUTED
                                })),
                            )
                            .clicked()
                        {
                            self.cancel.store(true, Ordering::Relaxed);
                            self.line(
                                Level::Warn,
                                "已请求停止：当前这一轮跑完就存盘退出（已保存的进度不丢）",
                            );
                        }
                        if ghost(ui, "刷新").clicked() {
                            self.refresh_list();
                        }
                        ui.add_space(4.0);
                        if ghost(ui, "梯度自检").clicked() {
                            self.start_gradcheck();
                        }
                        ui.add_space(4.0);
                        // 「参数说明」在它左边：点一下开窗，再点收起（窗口右上角也有 ×）
                        if ghost(ui, "参数说明").clicked() {
                            self.help_open = !self.help_open;
                            if self.help_open {
                                self.help_pin = 4; // 打开的这几帧把滚动区钉回顶部
                            }
                        }
                        ui.add_space(4.0);
                        // 「重置参数」再往左：训练/生成参数一键回默认值
                        if ghost(ui, "重置参数").clicked() {
                            self.reset_params();
                        }
                    });
                });
            });

        egui::Panel::left("side")
            // 固定宽、不许拖：可拖面板会被内容撑开 —— 行里哪怕溢出一两个像素，
            // 每帧都会把面板拉宽一点，看起来就像有隐形的手在拖（踩过）。
            // 宽 420：最挤的是「工作目录」行（输入框 + 两个按钮）和带滑条的参数行，
            // 360 装不下全冒到卡片外面去
            .resizable(false)
            .default_size(420.0)
            .min_size(420.0)
            .max_size(420.0)
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ui, |ui| {
                let mut scroll = ScrollArea::vertical().auto_shrink([false; 2]);
                if self.pin_side_top > 0 {
                    self.pin_side_top -= 1;
                    scroll = scroll.scroll_offset(Vec2::ZERO);
                }
                scroll.show(ui, |ui| {
                    card(ui, "0", "工作目录", |ui| self.ui_root(ui));
                    card(ui, "1", "数据集", |ui| self.ui_dataset(ui));
                    card(ui, "2", "训练", |ui| self.ui_train(ui));
                    card(ui, "3", "生成文本", |ui| self.ui_sample(ui));
                });
            });

        egui::Panel::right("result")
            .resizable(true)
            // 左侧固定 420 之后，右侧默认拿剩余空间的一半，跟中间日志区平分；
            // 用户拖过就以拖的宽度为准（egui 自己会记）
            .default_size((ui.max_rect().width() - 420.0) / 2.0)
            .min_size(280.0)
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ui, |ui| self.ui_result(ui));

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ui, |ui| self.ui_log(ui));

        // 删除确认窗：面板都画完了再叠上去，保证在最上层
        self.ui_delete_dialog(ui.ctx());
        // 参数说明窗：同样叠在最上层
        self.ui_help(ui.ctx());
    }
}

/* -------------------------------------------------------------------- */
/* 三个面板                                                              */
/* -------------------------------------------------------------------- */

impl App {
    /// 工作目录：数据集和模型产物都在这里找。默认是本项目的目录，可以在这里改到别处，
    /// 但两个项目不该共用一份 data/ —— 谁写的词表、谁的 ckpt 覆盖谁，事后根本查不清
    fn ui_root(&mut self, ui: &mut egui::Ui) {
        // 面板宽度已经锁死，从 available 里扣按钮宽不会再撑着面板变宽。
        // 按钮改成定宽 + 局部把 item_spacing 压到 6：原来按钮贴右、余量全空在
        // 输入框和按钮之间，中间那一大截空隙就是这么来的。扣 126 = 应用 48 + 间 6 + 浏览 64 + 间 6
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.spacing_mut().button_padding = Vec2::new(10.0, 4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.root_draft)
                    .desired_width((ui.available_width() - 126.0).max(140.0))
                    .frame(field_frame()),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.spacing_mut().button_padding = Vec2::new(10.0, 4.0);
                // right_to_left：先加的贴最右 —— 所以先加「应用」（最右），「浏览…」在它左边
                // 跑着任务的时候不给切：下一个动作会悄悄写到别的目录去
                let can_apply = !self.busy() && !self.root_applied();
                if ui
                    .add_enabled(
                        can_apply,
                        egui::Button::new(RichText::new("应用").color(ACCENT))
                            .min_size(Vec2::new(48.0, 30.0)),
                    )
                    .clicked()
                {
                    self.apply_root();
                }
                if ui
                    .add(
                        egui::Button::new(RichText::new("浏览…").color(MUTED))
                            .min_size(Vec2::new(64.0, 30.0)),
                    )
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new()
                        .set_directory(&self.root)
                        .pick_folder()
                    {
                        self.root_draft = p.display().to_string();
                        self.apply_root();
                    }
                }
            });
        });
        // 状态只在有事要说的时候占一行；目录布局的说明交给 README
        if self.busy() {
            ui.label(RichText::new("任务跑完再切").color(MUTED).size(13.0));
        } else if !self.root_applied() {
            ui.label(RichText::new("改了路径，未应用").color(WARN).size(13.0));
        }
    }

    fn ui_dataset(&mut self, ui: &mut egui::Ui) {
        let names: Vec<String> = self.datasets.iter().map(|d| d.name.clone()).collect();
        let selected = if self.dataset.is_empty() {
            "（还没有数据集）".to_string()
        } else {
            self.dataset.clone()
        };
        // 下拉框铺满卡片宽（留 16 余量，它自己带内边距，给满会冒边）
        let combo_w = ui.available_width() - 16.0;
        let pick = self.dataset.clone();
        dropdown_ui(ui, &selected, combo_w, |ui| {
            for n in &names {
                self.dd_row(ui, DelKind::Dataset, n, pick == *n);
            }
        });
        if let Some(d) = self.datasets.iter().find(|d| d.name == self.dataset) {
            ui.label(
                RichText::new(format!(
                    "{} tokens / 词表 {} / {}",
                    jobs::fmt(d.chars),
                    d.vocab,
                    if d.has_bins {
                        "已就绪"
                    } else {
                        "缺 train.bin，请重新建词表"
                    }
                ))
                .color(if d.has_bins { MUTED } else { WARN })
                .size(13.0),
            );
        }
        ui.label(RichText::new("训练文件").color(MUTED).size(13.0));
        // 路径框吃掉剩余宽、「浏览…」贴右边，间距同样压紧（扣 76 = 浏览 64 + 间距 6 + 余量 6）
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.spacing_mut().button_padding = Vec2::new(10.0, 4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.import_path)
                    .hint_text("文本文件路径（.txt / .md）")
                    .desired_width((ui.available_width() - 76.0).max(140.0))
                    .frame(field_frame()),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add(
                        egui::Button::new(RichText::new("浏览…").color(MUTED))
                            .min_size(Vec2::new(64.0, 30.0)),
                    )
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("文本", &["txt", "md", "text"])
                        .pick_file()
                    {
                        self.import_path = p.display().to_string();
                    }
                }
            });
        });
        // 文件名：文本_hash_时间
        ui.label(RichText::new("训练文本").color(MUTED).size(13.0));
        // 粘贴框：起步 4 行，最多长到 8 行（当前高度的一倍）就框内滚动 ——
        // 整段长篇粘进来时不能让它把这栏一路顶下去
        let line_h = ui.text_style_height(&egui::TextStyle::Body);
        egui::ScrollArea::vertical()
            .id_salt("paste_scroll")
            .max_height(line_h * 8.0 + 32.0) // 8 行 + field_frame 上下内边距与描边
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.paste_text)
                        .hint_text("录入一段文本创建词表...(需清空训练文件目录)")
                        .desired_rows(4)
                        .desired_width(ui.available_width())
                        .frame(field_frame()),
                );
            });
        if primary(ui, "建词表", !self.busy()).clicked() {
            self.start_prepare();
        }
    }

    fn ui_train(&mut self, ui: &mut egui::Ui) {
        num_row(
            ui,
            "batch_size",
            &mut self.params.batch_size,
            1..=64,
            &mut self.num_drafts,
        );
        num_row(
            ui,
            "grad_accum",
            &mut self.params.grad_accum,
            1..=16,
            &mut self.num_drafts,
        );
        num_row(
            ui,
            "block_size",
            &mut self.params.block_size,
            16..=1024,
            &mut self.num_drafts,
        );
        num_row(
            ui,
            "n_layer",
            &mut self.params.n_layer,
            1..=12,
            &mut self.num_drafts,
        );
        num_row(
            ui,
            "n_head",
            &mut self.params.n_head,
            1..=12,
            &mut self.num_drafts,
        );
        num_row(
            ui,
            "n_embd",
            &mut self.params.n_embd,
            16..=1024,
            &mut self.num_drafts,
        );
        num_row(
            ui,
            "max_iters",
            &mut self.params.max_iters,
            1..=200000,
            &mut self.num_drafts,
        );
        num_row(
            ui,
            "eval_interval",
            &mut self.params.eval_interval,
            1..=20000,
            &mut self.num_drafts,
        );
        ui.horizontal(|ui| {
            label_cell(ui, "learning_rate");
            ui.add_sized(
                Vec2::new(180.0, ROW_H),
                egui::DragValue::new(&mut self.params.learning_rate)
                    .speed(0.0001)
                    .max_decimals(6),
            );
        });
        ui.horizontal(|ui| {
            label_cell(ui, "dropout");
            ui.add_sized(
                Vec2::new(240.0, ROW_H),
                egui::Slider::new(&mut self.params.dropout, 0.0..=0.8),
            );
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.add_sized(
                Vec2::new(70.0, ROW_H),
                egui::Checkbox::new(&mut self.params.bias, "bias"),
            );
            ui.add_sized(
                Vec2::new(70.0, ROW_H),
                egui::Checkbox::new(&mut self.params.resume, "续训"),
            );
            label_cell(ui, "seed");
            ui.add_sized(
                Vec2::new(72.0, ROW_H),
                egui::TextEdit::singleline(&mut self.params.seed).frame(field_frame()),
            );
        });
        ui.label(
            RichText::new("输出到 output\\<数据集名>\\")
                .color(MUTED)
                .size(13.0),
        );
        if primary(
            ui,
            if self.params.resume {
                "继续训练"
            } else {
                "开始训练"
            },
            !self.busy(),
        )
        .clicked()
        {
            self.start_train();
        }
    }

    fn ui_sample(&mut self, ui: &mut egui::Ui) {
        let names: Vec<String> = self.models.iter().map(|m| m.name.clone()).collect();
        let selected = if self.model.is_empty() {
            "（还没有模型）".to_string()
        } else {
            self.model.clone()
        };
        let combo_w = ui.available_width() - 16.0;
        let pick = self.model.clone();
        dropdown_ui(ui, &selected, combo_w, |ui| {
            for n in &names {
                self.dd_row(ui, DelKind::Model, n, pick == *n);
            }
        });
        if let Some(m) = self.models.iter().find(|m| m.name == self.model) {
            ui.label(
                RichText::new(format!(
                    "iter {} / val loss {:.3} / 词表来自 {} / {}",
                    m.iter_num,
                    m.best_val_loss,
                    if m.dataset.is_empty() {
                        "?"
                    } else {
                        &m.dataset
                    },
                    jobs::human_size(m.size)
                ))
                .color(MUTED)
                .size(13.0),
            );
        }
        ui.add_space(4.0);
        ui.add(
            egui::TextEdit::singleline(&mut self.prompt)
                .hint_text("开头文字（留空 = 从换行开始）")
                .desired_width(ui.available_width() - 24.0)
                .frame(field_frame()),
        );
        num_row(
            ui,
            "num_samples",
            &mut self.params.num_samples,
            1..=20,
            &mut self.num_drafts,
        );
        num_row(
            ui,
            "max_new_tokens",
            &mut self.params.max_new_tokens,
            8..=2000,
            &mut self.num_drafts,
        );
        ui.horizontal(|ui| {
            label_cell(ui, "temperature");
            ui.add_sized(
                Vec2::new(240.0, ROW_H),
                egui::Slider::new(&mut self.params.temperature, 0.1..=2.0),
            );
        });
        num_row(
            ui,
            "top_k",
            &mut self.params.top_k,
            1..=5000,
            &mut self.num_drafts,
        );
        ui.horizontal(|ui| {
            label_cell(ui, "seed（空=随机）");
            ui.add_sized(
                Vec2::new(180.0, ROW_H),
                egui::TextEdit::singleline(&mut self.params.sample_seed).frame(field_frame()),
            );
        });
        if primary(ui, "生成文本", !self.busy()).clicked() {
            self.start_sample();
        }
    }

    fn ui_log(&mut self, ui: &mut egui::Ui) {
        // loss 曲线放最上面：训练时抬头就是走势，不用把几千行日志滚到底再找
        egui::Frame::new()
            .fill(CARD)
            .corner_radius(egui::CornerRadius::same(R_CARD))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("loss 曲线").size(15.0).strong().color(TEXT));
                ui.add_space(8.0);
                if self.curve.len() < 2 {
                    ui.label(
                        RichText::new("跑起来之后这里画 loss 走势。")
                            .color(MUTED)
                            .size(13.0),
                    );
                } else {
                    draw_curve(ui, &self.curve);
                }
            });
        ui.add_space(12.0);

        let lines = std::mem::take(&mut self.log);
        let mut cleared = false;
        egui::Frame::new()
            .fill(CARD)
            .corner_radius(egui::CornerRadius::same(R_CARD))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new("运行日志").size(15.0).strong().color(TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // right_to_left：先加的贴最右 —— 「清空」在最右，「N 行」在旁边
                        if ghost(ui, "清空").clicked() {
                            cleared = true;
                        }
                        ui.label(
                            RichText::new(format!("{} 行", lines.len()))
                                .color(MUTED)
                                .size(13.0),
                        );
                    });
                });
                ui.add_space(8.0);
                let skip = lines.len().saturating_sub(LOG_VIEW);
                ScrollArea::vertical()
                    .auto_shrink([false; 2])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        if skip > 0 {
                            ui.label(
                                RichText::new(format!(
                                    "（上面 {} 行没画，只留最近 {} 行）",
                                    skip, LOG_VIEW
                                ))
                                .color(MUTED)
                                .size(12.5),
                            );
                        }
                        for (i, (level, text)) in lines[skip..].iter().enumerate() {
                            log_row(ui, *level, text, i % 2 == 1);
                        }
                    });
            });
        self.log = lines;
        if cleared {
            self.log.clear();
        }
    }

    fn ui_result(&mut self, ui: &mut egui::Ui) {
        egui::Frame::new()
            .fill(CARD)
            .corner_radius(egui::CornerRadius::same(R_CARD))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("生成结果").size(15.0).strong().color(TEXT));
                ui.add_space(8.0);
                if self.result.is_empty() {
                    ui.label(
                        RichText::new("点左边的「生成文本」，结果会显示在这里（日志里也有）。")
                            .color(MUTED)
                            .size(13.0),
                    );
                } else {
                    ScrollArea::vertical()
                        .auto_shrink([false; 2])
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            // 一段一段贴，段与段之间留 item_spacing：整块糊在一起就是这个原因
                            for para in self.result.split('\n') {
                                if para.trim().is_empty() {
                                    ui.add_space(8.0);
                                } else {
                                    ui.label(RichText::new(para).size(14.5).color(TEXT));
                                }
                            }
                        });
                }
            });
    }
}

/* -------------------------------------------------------------------- */
/* 样式与绘制                                                            */
/* -------------------------------------------------------------------- */

/// 深色 + 圆角卡片这套外观的入口
fn apply_style(ctx: &egui::Context) {
    apply_look(ctx);
    apply_fonts(ctx);
}

/// 一次把颜色、圆角、间距、字号全部贴好。eframe 会在应用建好之后按系统主题重置 style，
/// 所以这个函数可能被反复调用，必须便宜 —— 读字体那种要啃十几 MB 文件的活儿绝对不能放进来
fn apply_look(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.window_fill = BG;
    v.panel_fill = BG;
    v.extreme_bg_color = FIELD;
    v.faint_bg_color = CARD;
    v.override_text_color = Some(TEXT);
    v.hyperlink_color = ACCENT;
    v.window_corner_radius = egui::CornerRadius::same(R_CARD);
    v.menu_corner_radius = egui::CornerRadius::same(R_WIDGET);
    // 滑轨左半段填强调色：一根纯灰沟看不出拖到哪儿了
    v.slider_trailing_fill = true;
    v.widgets.noninteractive.bg_fill = CARD;
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE_C);
    // bg_fill 是「控件上的实心块」：滑块手柄、复选框的方框都从它取色。压成 FIELD 的话
    // 手柄就成了空心框（填充和底同色，只剩描边）；提到 74 以上复选框又会看着像已勾选。
    // 按钮/输入框真正的底色走 weak_bg_fill，那个才保持 FIELD
    v.widgets.inactive.bg_fill = Color32::from_rgb(62, 69, 80);
    v.widgets.inactive.weak_bg_fill = FIELD;
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, LINE_C);
    v.widgets.hovered.bg_fill = Color32::from_rgb(82, 92, 106);
    v.widgets.hovered.weak_bg_fill = CARD_ALT;
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.active.bg_fill = ACCENT;
    v.widgets.active.weak_bg_fill = ACCENT_DIM;
    v.widgets.active.fg_stroke = Stroke::new(1.0, ON_ACCENT);
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    v.widgets.open.weak_bg_fill = ACCENT_DIM;
    v.widgets.open.fg_stroke = Stroke::new(1.0, TEXT);
    v.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    v.selection.bg_fill = ACCENT_DIM;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = egui::CornerRadius::same(R_WIDGET);
    }
    // egui 0.38 内部按主题存了两套 style（Light / Dark），而 set_visuals 只写「当前那套」。
    // Windows 用的是浅色主题，eframe 起来之后会把主题切成 Light，于是写在 Dark 槽里的配色
    // 整套失效 —— 白底配上按深底调的近白色文字，看起来就是「字全看不见」。
    // 所以：两套都写一遍，再把主题钉成 Dark，系统主题怎么变都不影响我们。
    ctx.set_theme(egui::Theme::Dark);
    for theme in [egui::Theme::Light, egui::Theme::Dark] {
        ctx.set_visuals_of(theme, v.clone());
    }
    // 间距和字号。之前左侧清一色 .small()（12.5px）加 4px 行距，按钮内边距 8x2，
    // 所有东西都糊成一小坨 —— 正文 15、按钮 14.5、行距 8、按钮内边距 14x7 才有体量
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = Vec2::new(10.0, 8.0);
        s.spacing.button_padding = Vec2::new(14.0, 7.0);
        s.spacing.menu_margin = egui::Margin::same(8);
        // 滑条缩到 150：Grid 第一列被 learning_rate 这个最长标签撑着，滑条再宽就冒卡片
        s.spacing.slider_width = 150.0;
        s.spacing.slider_rail_height = 7.0;
        s.spacing.combo_width = 200.0;
        s.spacing.icon_width = 17.0;
        s.spacing.icon_width_inner = 10.0;
        s.spacing.icon_spacing = 7.0;
        s.spacing.extra_text_line_spacing = 3.0;
        s.spacing.scroll.bar_width = 10.0;
        for (style, size) in [
            (egui::TextStyle::Small, 13.0),
            (egui::TextStyle::Body, 15.0),
            (egui::TextStyle::Button, 14.5),
            (egui::TextStyle::Heading, 19.0),
        ] {
            s.text_styles
                .insert(style, egui::FontId::proportional(size));
        }
        // 日志、曲线数字走等宽；apply_fonts 把黑体同时挂进了两个 family，汉字不会变方块
        s.text_styles
            .insert(egui::TextStyle::Monospace, egui::FontId::monospace(13.5));
    });
}

/// 挂中文字体：egui 自带字体没有汉字，必须读一个系统字体
fn apply_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    for candidate in [
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/NotoSansSC-VF.ttf",
        "C:/Windows/Fonts/STZHONGS.TTF",
        "C:/Windows/Fonts/simsun.ttc",
    ] {
        if let Ok(bytes) = std::fs::read(candidate) {
            fonts.font_data.insert(
                "hei".to_owned(),
                std::sync::Arc::new(FontData::from_owned(bytes)),
            );
            for fam in [FontFamily::Proportional, FontFamily::Monospace] {
                let list = fonts.families.entry(fam).or_default();
                if !list.iter().any(|n| n == "hei") {
                    list.push("hei".to_owned());
                }
            }
            break;
        }
    }
    ctx.set_fonts(fonts);
}

/// 左侧一个分组做成一张卡片：铺满面板宽、12px 圆角、内边距 14，
/// 标题行是「序号小块 + 标题」，比原来光秃秃一行彩色字更像分块
fn card(ui: &mut egui::Ui, badge: &str, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(CARD)
        .corner_radius(egui::CornerRadius::same(R_CARD))
        .inner_margin(egui::Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                egui::Frame::new()
                    .fill(ACCENT_DIM)
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        ui.label(RichText::new(badge).size(13.0).strong().color(ACCENT));
                    });
                ui.label(RichText::new(title).size(16.0).strong().color(TEXT));
            });
            ui.add_space(14.0);
            add(ui);
        });
    ui.add_space(12.0);
}

/// 输入框那口「井」：比卡片底再暗一档 + 圆角，靠明暗而不是描边把可输入区域分出来。
/// TextEdit 的底色走的是控件 visuals，跟滑块手柄共用一个数，所以这里直接给它套 frame 说清楚
fn field_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(FIELD)
        .corner_radius(egui::CornerRadius::same(R_WIDGET))
        .inner_margin(egui::Margin::symmetric(10, 7))
        .stroke(Stroke::new(1.0, LINE_C))
}

/// 主按钮：一个卡片里只有一个，居中、宽度吃到卡片两侧只留 12 余量（最宽 320）、
/// 32 高、强调色实心、深色字。原来铺满整行 —— 行宽一旦算岔就直接冒出卡片，
/// 居中定宽最稳当；40 高又太胖，压到 32 和输入框一个体量
fn primary(ui: &mut egui::Ui, text: &str, enabled: bool) -> egui::Response {
    let (fill, fg) = if enabled {
        (ACCENT, ON_ACCENT)
    } else {
        (CARD_ALT, MUTED)
    };
    let w = (ui.available_width() - 24.0).min(320.0);
    let mut resp = None;
    ui.vertical_centered(|ui| {
        resp = Some(
            ui.add_enabled(
                enabled,
                egui::Button::new(RichText::new(text).size(15.0).strong().color(fg))
                    .fill(fill)
                    .min_size(Vec2::new(w, 32.0))
                    .stroke(Stroke::NONE),
            ),
        );
    });
    resp.unwrap()
}

/// 次要按钮：不填色、字压成次要色，跟主按钮拉开层级
fn ghost(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add(egui::Button::new(RichText::new(text).color(MUTED)))
}

/// 说明窗里的小节标题：用琥珀色，跟下面蓝色的参数名区分开
fn help_section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(9.0);
    ui.label(RichText::new(title).size(12.5).strong().color(WARN));
    ui.add_space(4.0);
}

/// 说明窗里的一条参数：`名字（中文）：默认值｜说明` 挤在一行里，放不下才自动折行。
/// 四段各用各的颜色：参数名蓝、中文名灰、参考值绿、说明亮色 —— 扫一眼就能分清哪段是哪段
fn help_line(ui: &mut egui::Ui, name: &str, cn: &str, val: &str, desc: &str) {
    ui.horizontal_wrapped(|ui| {
        // 每段自己带颜色，段与段之间不该再空出间距，否则一句话被拆成好几截
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.label(RichText::new(name).monospace().size(13.0).color(ACCENT));
        ui.label(RichText::new(format!("（{cn}）：")).size(13.0).color(MUTED));
        if !val.is_empty() {
            ui.label(RichText::new(val).size(13.0).color(OK));
            ui.label(RichText::new("｜").size(13.0).color(MUTED));
        }
        ui.label(RichText::new(desc).size(13.0).color(TEXT));
    });
    ui.add_space(3.0);
}

/// 下拉行右侧要让开多少：浮动滚动条（项目默认）画在视口右缘还压着 bar_width，
/// 占位式的已经吃掉了自己的宽度 —— 两种都再留一条缝给 ×
fn scroll_reserve(ui: &egui::Ui) -> f32 {
    const GAP: f32 = 2.0;
    let s = ui.spacing().scroll;
    if s.floating {
        s.bar_width + s.bar_inner_margin + GAP
    } else {
        s.bar_outer_margin + GAP
    }
}

/// 自绘下拉：定宽按钮 + 弹层 + 自己铺的列表。
/// 不用 ComboBox 是因为它内部的 ScrollArea 会随内容收缩，滚动条于是画在「内容右缘」
/// 而不是弹层右缘，右边总留一条空白；这里把视口宽钉死，滚动条就贴着弹层最右
fn dropdown_ui(
    ui: &mut egui::Ui,
    selected: &str,
    combo_w: f32,
    contents: impl FnOnce(&mut egui::Ui),
) -> Option<egui::InnerResponse<()>> {
    // 外观照着 ComboBox 的按钮来：定宽、左字右三角
    let btn = egui::Button::new(RichText::new(selected).size(15.0))
        .shortcut_text(RichText::new("▾").size(11.0))
        .min_size(Vec2::new(combo_w, 30.0));
    let resp = ui.add(btn);
    // 弹层内边距比默认的 menu_margin 小：右边只留 4，滚动条才能靠到弹层边上
    let frame = egui::Frame::popup(ui.style()).inner_margin(egui::Margin {
        left: 6,
        right: 4,
        top: 6,
        bottom: 6,
    });
    egui::Popup::menu(&resp)
        .width(combo_w)
        .frame(frame)
        .show(|ui| {
            egui::ScrollArea::vertical()
                .max_height(240.0)
                // 视口宽不跟着内容缩：滚动条才会一直贴在弹层右缘
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                    contents(ui)
                });
        })
}

/// 顶部状态做成一颗药丸：空闲时灰底，跑起来换成蓝底 + spinner + 进度 + loss
fn status_pill(ui: &mut egui::Ui, phase: Phase, progress: (usize, usize), loss: f32) {
    let busy = phase != Phase::Idle;
    let name = match phase {
        Phase::Idle => "空闲",
        Phase::Preparing => "建词表中",
        Phase::Training => "训练中",
        Phase::Sampling => "生成中",
        Phase::Checking => "自检中",
    };
    egui::Frame::new()
        .fill(if busy { ACCENT_DIM } else { CARD })
        .corner_radius(egui::CornerRadius::same(99))
        .inner_margin(egui::Margin::symmetric(12, 5))
        .stroke(Stroke::new(1.0, if busy { ACCENT } else { LINE_C }))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if busy {
                    ui.spinner();
                }
                ui.label(
                    RichText::new(name)
                        .size(13.5)
                        .color(if busy { ACCENT } else { MUTED }),
                );
                let (i, t) = progress;
                if busy && t > 0 {
                    ui.label(
                        RichText::new(format!("{i} / {t}"))
                            .monospace()
                            .size(13.5)
                            .color(TEXT),
                    );
                    ui.add(
                        egui::ProgressBar::new(i as f32 / t as f32)
                            .desired_width(190.0)
                            .desired_height(8.0)
                            .fill(ACCENT),
                    );
                }
                if loss > 0.0 {
                    ui.label(
                        RichText::new(format!("loss {loss:.4}"))
                            .monospace()
                            .size(13.5)
                            .color(ACCENT),
                    );
                }
            });
        });
}

/// 参数行左标签的定宽。learning_rate 是最长的一个，量出来 100 出头
const LABEL_W: f32 = 112.0;
/// 参数行统一行高：标签、输入框、滑条、复选框都按这个高度排版。
/// 各控件内部的留白不一样（滑条只有一条细轨、输入框带 7px 内边距），
/// 不统一高度，一行里就会一边高一边低 —— 光靠 horizontal 的对齐救不回来
const ROW_H: f32 = 32.0;

/// 参数行的左标签：定宽定高，add_sized 会把文字在框里居中
fn label_cell(ui: &mut egui::Ui, text: &str) {
    ui.add_sized(
        Vec2::new(LABEL_W, ROW_H),
        egui::Label::new(RichText::new(text).color(MUTED)),
    );
}

/// 参数行：「定宽标签 + 输入框」一行，行内上下居中，一列下来左边是齐的。
/// 用文本框不用 DragValue：后者没有占位提示（0.38 连 hint_text 都没有），
/// 而参数范围得让用户看得见。占位文字不包 RichText 写死颜色 —— 占位色交给
/// egui 的 placeholder 样式，双主题下都对
fn num_row(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut usize,
    range: std::ops::RangeInclusive<usize>,
    drafts: &mut HashMap<String, String>,
) {
    ui.horizontal(|ui| {
        label_cell(ui, label);
        let draft = drafts
            .entry(label.to_string())
            .or_insert_with(|| v.to_string());
        let resp = ui.add_sized(
            Vec2::new(180.0, ROW_H),
            egui::TextEdit::singleline(draft)
                .hint_text(format!("范围 {}~{}", range.start(), range.end()))
                .frame(field_frame()),
        );
        // 打字过程中能解析成数就实时回写（夹进范围，和原来 DragValue 的 .range 一个意思）；
        // 删空或打到一半解析不了就保留旧值，失焦后把框里的字回填成参数真值
        if let Ok(n) = draft.trim().parse::<usize>() {
            *v = n.clamp(*range.start(), *range.end());
        }
        if resp.lost_focus() {
            *draft = v.to_string();
        }
    });
}

/// `iter 570: loss …` 里的序号补齐到 4 位。日志用等宽字体，补齐之后 loss、time、lr
/// 各列自然对齐成表 —— 原来那种一堵文字墙，一半问题是数字位数变了把后面全顶歪。
/// 别补更宽：右边全是空格，用户嫌 iter 后面空隙太长（补到 4 位，千轮以内都是紧的）
fn align_log_line(text: &str) -> String {
    for key in ["iter ", "step "] {
        if let Some(rest) = text.strip_prefix(key) {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                if let Some(tail) = rest.get(digits.len()..) {
                    return format!("{key}{digits:>4}{tail}");
                }
            }
        }
    }
    text.to_owned()
}

/// 一行日志。等宽 13.5、行高留到字号 + 5，隔行垫一条更亮的底给眼睛一个落脚点；
/// iter 行压成次要色（它是噪音），step / 评估行提亮加粗（那才是结论）
fn log_row(ui: &mut egui::Ui, level: Level, text: &str, striped: bool) {
    let is_step = text.starts_with("step ");
    let color = if is_step { ACCENT } else { level.color() };
    let line = align_log_line(text);
    let mut rt = RichText::new(line).monospace().size(13.5).color(color);
    if is_step {
        rt = rt.strong();
    }
    let h = ui.text_style_height(&egui::TextStyle::Monospace) + 5.0;
    // 用 top_down(LEFT) 的子 ui 而不是 ui.put：put 是 centered_and_justified，
    // 日志会被摆成一行行居中的样子。先垫底色再放文字，文字才压在上面
    ui.allocate_ui_with_layout(
        Vec2::new(ui.available_width(), h),
        egui::Layout::top_down(egui::Align::LEFT),
        |ui| {
            if striped {
                ui.painter().rect_filled(
                    ui.max_rect().expand2(Vec2::new(8.0, 1.0)),
                    egui::CornerRadius::same(5),
                    CARD_ALT,
                );
            }
            // 定宽一行，超出的截断成 …，鼠标停上去看全文：日志最怕折行，一折就对不齐
            ui.add(
                egui::Label::new(rt)
                    .truncate()
                    .show_tooltip_when_elided(true),
            );
        },
    );
}

/// loss 曲线：不额外引绘图 crate，直接用 painter 画折线。
/// 底是 FIELD 那口井（跟卡片拉开一档），加三条横向网格线给眼睛定位，折线 2px 才压得住
fn draw_curve(ui: &mut egui::Ui, curve: &[f32]) {
    if curve.len() < 2 {
        return;
    }
    let w = ui.available_width();
    let (rect, _resp) = ui.allocate_exact_size(Vec2::new(w, 132.0), egui::Sense::hover());
    let painter = ui.painter();
    let min = curve.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = curve.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let span = (max - min).max(1e-3);
    painter.rect_filled(rect, egui::CornerRadius::same(R_WIDGET), FIELD);
    for i in 1..4 {
        let y = rect.top() + rect.height() * i as f32 / 4.0;
        painter.line_segment(
            [
                egui::pos2(rect.left() + 1.0, y),
                egui::pos2(rect.right() - 1.0, y),
            ],
            Stroke::new(1.0, LINE_C),
        );
    }
    let pts: Vec<egui::Pos2> = curve
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            let x = rect.left() + rect.width() * i as f32 / (curve.len() - 1) as f32;
            let y = rect.bottom() - rect.height() * (l - min) / span;
            egui::pos2(x, y)
        })
        .collect();
    painter.add(egui::Shape::line(pts, Stroke::new(2.0, ACCENT)));
    let font = egui::FontId::monospace(12.5);
    painter.text(
        rect.left_bottom() + egui::vec2(6.0, -6.0),
        egui::Align2::LEFT_BOTTOM,
        format!("{min:.2}"),
        font.clone(),
        MUTED,
    );
    painter.text(
        rect.left_top() + egui::vec2(6.0, 6.0),
        egui::Align2::LEFT_TOP,
        format!("{max:.2}"),
        font.clone(),
        MUTED,
    );
    painter.text(
        rect.right_top() + egui::vec2(-6.0, 6.0),
        egui::Align2::RIGHT_TOP,
        format!("{} 个点 · 当前 {:.4}", curve.len(), *curve.last().unwrap()),
        font,
        ACCENT,
    );
}

fn reporter(tx: Sender<Msg>) -> Reporter {
    let tx2 = tx.clone();
    Reporter {
        on_log: Box::new(move |s: &str| {
            let level = if s.starts_with("训练结束")
                || s.starts_with("保存 checkpoint")
                || s.starts_with("最终")
            {
                Level::Ok
            } else if s.starts_with("step ") || s.starts_with("iter ") {
                Level::Muted
            } else {
                Level::Info
            };
            let _ = tx.send(Msg::Line(level, s.to_string()));
        }),
        on_progress: Box::new(move |p: Progress| {
            let _ = tx2.send(Msg::Prog(p.iter, p.total, p.loss));
        }),
    }
}

pub fn run() -> Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180.0, 760.0])
            .with_min_inner_size([900.0, 620.0])
            .with_title("RustGPT · 训练控制台"),
        ..Default::default()
    };
    eframe::run_native("RustGPT", opts, Box::new(|cc| Ok(Box::new(App::new(cc)))))
        .map_err(|e| anyhow::anyhow!("界面启动失败: {}", e))
}
