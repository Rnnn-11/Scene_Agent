# Code World Model (CWM) 关键 Setting 决策总结与主流方法全景对比

本报告基于 **XM-World** 近期本地实测经验，系统梳理影响 3D 代码世界生成与下游神经渲染协同的核心 Setting 维度，并与 **Matrix-Game 4.0**、**SolarRenderer**、**CWM 2.0**、**GameWM**、**MAVE** (`arXiv:2611.22464`)、**3DCodeVerse** (`arXiv:2610.22341`)、**EdenLive / EdenGolem**、**AgentGarten** (`arXiv:2610.12374`) 及 **PrevisWorld** (`PrevisWorld/PrevisWorld`) 进行横向对比，最后重点拆解 **PrevisWorld** 的 Skill/规范机制、T2C/I2C 最优配置及可直接参照对比的开源 T2C 框架清单。

---

## 一、影响生成效果的 9 大核心 Setting 决策要素（含 XM-World 现状）

除了你提到的 4 个核心要素（Harness、Prompt/Skill、多轮回看 vs. 直出、建模环境），我们在 XM-World 实测与近期文献对比中还识别出 **5 个同样决定成败的隐藏关键 Setting**：

| # | Setting 维度 | 核心选项 / 权衡 | 我们在 XM-World 的当前做法与实测发现 |
| :-: | :--- | :--- | :--- |
| **1** | **Harness（执行框架）** | 统一开源 Harness（如 AA-3D `Stirrup`）vs. 各模型原生 CLI（`Claude Code` / `Codex` / `Antigravity`） | **IDC 跨厂正式评测**：统一使用 `ArtificialAnalysis/Stirrup` + 手术级文件工具 + `verify_scene` + `view_image`，消除 Harness 偏差。<br>**本地 Gemini 同系对比**：在 Antigravity 内用自定义隔离 subagent (`xm-bench-runner`)，同系内绝对公平，但**不可与 Stirrup 跨框架混比**。 |
| **2** | **Prompt 与 Skill 体系** | 极简开放 Prompt vs. 结构化空间规格 Prompt；无 Skill vs. 领域规范 Skill | 采用官方 `threejs-skills`（几何/材质/光照/动画）+ 极薄边界契约 `skills/xm-world-contract/SKILL.md`（仅锁死 `index.html`、`WASD` + `window.__WORLD__.step`、`userData.semantic`）。<br>**实测发现**：[benchmarks_15.yaml](file:///Users/kj/Documents/Codex/Xiaomi-World/configs/benchmarks_15.yaml) 的几何/运镜约束较具体，虽提升可控性，但也让同家族模型产出外观趋同。 |
| **3** | **多轮回看 vs. 一次直出** | `oneshot`（1 轮直出）vs. `stirrup_fast`（1–2 轮自检修复）vs. 深度多轮/DAG 多 Agent | 双模式并跑对比。**实测发现**：1 轮视觉回看（`diagnostic_grid.png`）即可将 `Carbon High` Pass@1 从 2/3 拉到 3/3，并修复 `D2` 高架桥箱梁与路面共面覆盖 `road` 语义的致命问题；但每增加 1 轮回看，累计输入 token 会因重传 2,000+ 行代码而放大 **8×–16×**。 |
| **4** | **建模与运行环境** | **Three.js / WebGL**（轻量实时交互、零依赖浏览器沙箱）vs. **Blender `bpy`**（离线高质量预演、丰富修改器/物理/动画、需 GPU/MCP）vs. **UE / Unity**（工业级游戏逻辑，但重度桌面开销） | **纯 `Three.js` (`three@0.186.1`) + Headless Chromium (`SwiftShader WebGL2`)**。天然支持实时 `WASD` 交互与多通道离线确定性录制，非常适合 Stage 4 实时流式交互闭环。 |
| **5** | **资产范式（新增）** | **纯程序化几何**（Pure Procedural）vs. **预制资产库 / Prefab**（如 EdenGolem）vs. **3D 生成模型/检索资产** | **严格纯程序化建模（零 Prefab）**，避免资产摆拍掩盖模型空间几何能力；但纯程序化在无 `InstancedMesh` 约束时易产生 1,500–2,000 draw calls，拖慢 CPU SwiftShader 帧率。 |
| **6** | **几何抽象粒度（新增）** | **L1 粗模 Blockout** vs. **L2 结构/关节模** vs. **L3 精细细节模** | 当前 XM-World 未显式分层（默认让模型尽力做精细，单场景 1,000–2,000 meshes / 70k–115k tris）。**PrevisWorld 实证表明，过细代理（L3）会反而拉低端到端视频真实感**，这是 Stage 3 消融的核心变量。 |
| **7** | **输入条件模态（新增）** | **T2C**（纯文本）vs. **I2C**（首帧/多视角参考图约束）vs. **V2C**（参考视频反演） | 当前仅支持 **T2C（纯文本）**，无首帧参考图约束。若下游 DiT 采用 I2V + Control 范式，需扩展可选 `--ref-image` 首帧对齐闭环。 |
| **8** | **推理预算与输出上限（新增）** | `max_tokens` 上限、Thinking Effort（Low/Med/High/XHigh）、上下文截断策略 | **关键实测踩坑**：2,000–2,600 行 Three.js 代码 + 推理链单轮消耗 **38k–64k tokens**，原 `max_tokens: 16384` 会直接截断（已全量修正为 `65536`）。`Neon High` 比 `Carbon High` 快 **2.0×** 且省 **62%** 总 token。 |
| **9** | **验证与条件通道设计（新增）** | 无验证 vs. 单图 RGB VLM Judge vs. **程序化运行/空间/运动学校验 + 多通道（RGB/Depth/Normal/Semantic）** | 采用 **确定性 JS/WebGL 运行检查 + Ego 位移/语义覆盖率程序化验证 + 2×2 四通道拼图自检**，并导出像素对齐的 5 路条件流 + `camera_poses.json`。 |

---

## 二、主流世界模型与 3D 代码生成框架 Setting 全景对比

> [!IMPORTANT]
> 下表涵盖了 **三类不同架构定位** 的工作，阅读时需区分其主攻阶段：
> - **端到端解耦游戏/世界全栈（引擎 + Coding Agent + 实时神经渲染）**：`XM-World`、`Matrix-Game 4.0`、`EdenLive + EdenGolem`、`CWM 1.0/2.0`；
> - **偏下游通用结构渲染器 / 引擎-视频协同**：`SolarRenderer`、`GameWM`、`AgentGarten`；
> - **偏上游 3D/4D 代码生成 Harness 与评测基准**：`MAVE`、`3DCodeVerse`、`PrevisWorld`、`BlenderWorld`。

| 方法 / 基准 | 架构定位 | Harness / Agent 框架 | 建模 / 仿真环境 | 输入模态 | 多轮回看 / 验证闭环 | 代理粒度 & 下游条件接口 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **XM-World** *(本项目)* | 高效解耦 CWM（上游代码 + 下游通用 DiT） | 统一 `Stirrup`（IDC）/ 隔离 subagent（本地） | **Three.js (WebGL2)** 纯程序化，零 Prefab | **T2C**（纯文本，待扩 I2C） | `oneshot` vs. `stirrup_fast`（1–2 轮 `verify_scene` + 2×2 四通道图自检） | 精细程序化几何；导出 `Shaded RGB + Clay + Depth + Normal + ADE20K Semantic + Poses` |
| **Matrix-Game 4.0** *(Skywork AI, Apache-2.0)* | 解耦实时游戏世界模型（引擎 + Coding Agent + 480p@60FPS 神经渲染） | 内置 **Multimodal Coding Agent**（将玩家自然语言转为引擎代码修改与动态 Caption） | **轻量可执行游戏引擎**（确定性物理/碰撞/血量/输入，HUD 与音频独立成层） | 自然语言玩法/场景指令 + 实时键鼠交互 | 引擎确保规则/状态 100% 精确；相比 v3 纯视频模型，v4 正式转向解耦 CWM | **Low-poly RGB 代理流** + 动态 Caption + 记忆参考；1–2 步蒸馏因果 DiT（RTX 5090 ~112ms 延迟） |
| **EdenLive + EdenGolem** *(VAST AI Research)* | 实时解耦世界渲染器（720p@24.7FPS）+ Three.js 游戏生成 Skill | `Claude Code` + **`EdenGolem` Skill**（预制模块组装） | **Three.js + Node.js**（依赖 `VisualFactory` 预制积木库） | **T2C**（文本生成粗模可玩游戏）+ 实时交互 | Skill 引导代码生成与本地运行 | 粗模 RGB / 灰模 / Normal 代理流，实时接 LightX2V 加速的 EdenLive 5B/14B 渲染 |
| **AgentGarten** *(MirroS Lab, `arXiv:2610.12374`)* | 代码世界 + 共享神经渲染器 + 文本 Playbook 进化 | 代码仿真器 + 多轮实践进化闭环（4–10 轮提炼文本 **Playbooks**） | **规则精确的 Code Worlds 仿真器**（输出几何真值） | 交互动作 + 任务反馈 | 以轻量 Playbook 文本迭代替代百万局 RL；下游用 **Adversarial Forcing** 蒸馏 | 导出 **Depth + Surface Normals** 等结构条件，送入 Cosmos3-Nano 基座实时渲染 |
| **SolarRenderer** *(SolarWM)* | 通用结构条件视频渲染器（4-step 实时 768p） | 下游渲染器，不绑定特定上游 Harness（可接任意引擎/Agent） | 兼容 **Three.js / Blender / 游戏引擎 / 仿真器** | 结构代理视频 + **首帧参考图** + 文本风格提示 | 下游无 Agent 迭代；专注 4 步流式控制 LoRA（MiniMax-H3 基座） | **通用任意结构代理**（灰模、Depth、线框、点云、语义图、骨骼均免类型标识输入） |
| **CWM 1.0 / 2.0** *(arXiv:2608.25927 / 2611.22925)* | 解耦代码世界模型（World Brain + `Invoker-Render`） | 上游通用 Coding Agent（维护世界状态/规则/相机代码） | 轻量符号/代码仿真器（兼容 Blender / Unity / Three.js 等结构代理导出） | 文本 + **首帧外观参考图** + 代理流 | 上游代码维护精确世界状态；下游 `ProForcing` 4 步因果流式渲染（30 分钟无漂移） | 支持**粗到细（Coarse-to-Fine）多种代理粒度**，兼顾控制与长程一致性 |
| **GameWM** *(腾讯光子)* | 交互中心游戏世界模型（`GameWM-Engine` + `GameWM-VM`） | 确定性引擎 + 生成式视频核心（5B–33B，Wan2.2 / MiniMax-H3） | **轻量确定性游戏引擎**（负责碰撞、血量、命中帧、镜头与事件日志） | 引擎代理视频 + 事件日志 + 首帧 + 角色/技能设定图 | 引擎保证规则 100% 精确，VM 负责多风格/多技能视觉具象化 | 轻量低多边形/结构代理 + 精确事件时间戳（同逻辑可一键换皮/换技能表现） |
| **MAVE** *(arXiv:2611.22464)* | 影视镜头反演可编辑 3D Blockout 框架 | 三段式 Agent 管线（Metric Observation → Agentic Modeling → Evidence-based Verification） | **Blender**（输出原生 `.blend` 与帧对齐灰模视频） | **V2C**（真实影视单镜头视频反演，50 镜头 / 416 关键帧） | **强多轮证据验证闭环**：先恢复统一尺度相机/人体/几何，再由程序化检查尺度、位置与对齐误差并驱动 Agent 迭代修复 | **帧对齐动画 3D Blockout（灰模）**，专攻镜头调度与角色走位还原 |
| **3DCodeVerse** *(arXiv:2610.22341)* | 多语言 3D 代码生成生态 + 2M 数据集 | **多 Agent DAG Harness**（Planner 拆解 + 并行 Sub-agents，可插件化接入 `Claude Code` / `Codex`） | 多引擎全覆盖：**Blender `bpy`、Three.js、CadQuery、OpenSCAD、URDF、GLSL/OpenGL** | **T2C** / **I2C**（物体、关节机器人、场景、Shader） | **三轨自动闭环门控**：① 执行日志 ② 空间尺寸/碰撞/关节扫掠数值测量 ③ Rubric 引导的多视角 VLM 裁判 | 偏**高保真可编辑 3D 资产与场景代码**（非专门面向下游 DiT 灰模渲染） |
| **PrevisWorld** *(Qwen 团队, 2026.11)* | 多粒度 3D 预演驱动视频创作全链路基准（615 任务） | **Harbor 0.23.0** 容器框架：`Codex`（GPT 系）+ `Claude Code`（其余 6 模型） | **Blender 4.5.3 LTS** + `clay-blender-mcp` (stdio MCP) + Blender CLI（含 1×GPU） | **T2C** (105) + **I2C** (50) + **V2C** (50)，各分 **L1 / L2 / L3** 三档 | 容器内允许长程多轮写脚本、渲染 `/workspace/work/` 中间预览并视觉自检（`timeout=10h`） | **显式三档 Clay 灰模视频（L1 Blockout / L2 Structured / L3 Detailed）**，接 6 个主流视频模型做 V2V 与端到端评测 |

---

## 三、PrevisWorld 评测专题：T2C / I2C Setting 拆解与最优结论

以下数据全部提取自官方仓库 `PrevisWorld/PrevisWorld`（`tools/prepare_harbor.py`、`clay/docs/harbor.md`、`clay/README.md`）与官方榜单数据包（`previsworld.github.io/showcase-bundle.js`）。

### 1. PrevisWorld 有没有用 Skill？与 XM-World 的核心区别

经直接核查 `PrevisWorld/PrevisWorld` 的 `tools/harbor/Dockerfile.agent` 与任务输入 `data/tasks/previsworld_t2c_L1_001/query.md`：

- **没有外部 `skills/` 目录，且明令禁止读取外部 Skill**：`query.md` 首段明确规定——*“本 MD 是制作 agent 的唯一场景内容输入，包含本 S0 与一个案例 Q0……不得读取其他 skill、原视频、参考图片、Q3、旧代码、其他案例或外部隐含导演计划补充场景。”*
- **但它把一套极重的“领域制作规范 `S0`”直接内联进每个任务的 `query.md`**：例如 L1（内部代号 `L0`）的 `S0` 长达百余行，严格规定了**功能几何白名单**（只允许 `identity / route / camera_anchor / occlusion / support / state_event` 入场，窗格/砖缝/衣褶/装饰件一律禁止建）、**人物代理规范**（无肢体封闭钝体，局部 `-Y` 朝前，固定 `scale=(1,1,1)` 与低饱和身份色）、**摄影与时间合同**（切点、fps、禁静默变速）以及**事件因果链**（不可刚体表达的记 `SEMANTIC_ONLY`），并要求维护 `GEOMETRY_DECISIONS` 与 `geometry_manifest`。

| 对比维度 | **PrevisWorld (`S0` 内联规范 + MCP)** | **XM-World (`skills/` 模块化技能)** |
| :--- | :--- | :--- |
| **规范形式** | 无外部 Skill 文件；把超详细导演/几何抽象规范 `S0` 内联在每个任务 `query.md` 头部 | 模块化 `skills/`（官方 `threejs-*` 技术文档 + 薄边界契约 `xm-world-contract/SKILL.md`） |
| **规范侧重点** | **重“建什么 / 不建什么”的几何裁剪与事件因果契约**；不教 Blender API 怎么写 | **重“Three.js API 写法 + 运行/导出接口契约”**；不限制几何细节上限，任由模型发挥 |
| **工具依赖** | 依赖 `clay-blender-mcp` (stdio MCP) + Blender CLI | 纯本地文件读写 + Headless Chromium `verify_scene` |
| **优缺点** | 极强控制力、避免冗余建模；但规范极长且偏影视分镜导向，迁移到实时交互游戏成本高 | 轻量、无资产偏置、易跨模型公平对比；但缺少“几何白名单”约束，易出现过密建模拖慢帧率 |

### 2. PrevisWorld 的 T2C / I2C / V2C 具体执行 Setting

- **统一容器与建模栈**：基于 **Harbor 0.23.0** + Docker（每任务 `24 CPU / 64GB RAM / 1×NVIDIA GPU`，超时 `36000s`），运行 **Blender 4.5.3 LTS**，同时向 Agent 暴露 **Blender MCP (`clay-blender-mcp`)** 和 **Blender CLI**，允许 Agent 在 `/workspace/work/` 渲染中间帧/接触表多轮自检，最终交付 `/workspace/exports/clay.mp4`。
- **Harness 分配（非完全同一 Harness）**：
  - `GPT-6 Astra`、`GPT-6.1 Sol` 使用 **`Codex` (`v0.153.4`)**；
  - `Claude Opus 5.5`、`Gemini-4-Argon`、`Kimi-K3.1-Pro`、`DeepSeek-Flash`、`Qwen3.8 Max`、`GLM-5.3-Flash` 统一使用 **`Claude Code` (`v2.1.263`)**。
- **三种模态的输入封装差异**：
  - **T2C（105 任务 × 3 粒度 = 315 项）**：提供 `/workspace/inputs/query.md` 纯文本任务书（含明确 L1/L2/L3 几何与时序交付要求）。评测时采用按 Checkpoint 定制抽帧 + 原始无缩放图片字节送入 Vision Judge（`effort=xhigh`）。
  - **I2C（50 任务 × 3 粒度 = 150 项）**：在 `query.md` 外挂载 `/workspace/reference/` 有序参考图（总计 62 张），在 Prompt 中显式标注每张图的 `index`、`in_output`（是否出现在输出中）和 `t_output`（对应输出时间点），并将首张图映射为 `input.png` / `reference.png`。评测时按有序参考图与渲染视频时间窗配对打分。
  - **V2C（50 任务 × 3 粒度 = 150 项）**：额外提供 `reference.mp4` 及自动生成的时间戳概览拼图 `sheet_full.jpg`。

### 3. 上游 8 大 Agent 完整实测榜（Proxy Rubric Pass Rate, %）

| 排名 | 模型 | Harness | 全任务 Overall | **T2C Overall** *(L1 / L2 / L3)* | **I2C Overall** *(L1 / L2 / L3)* | **V2C Overall** |
| :-: | :--- | :--- | :-: | :---: | :---: | :-: |
| 1 | **GPT-6 Astra** | `Codex` | **58.94%** | **66.12%** *(78.33 / 66.07 / 57.95)* | 63.64% *(70.95 / 64.59 / 55.39)* | **39.17%** |
| 2 | **Claude Opus 5.5** | `Claude Code` | 58.69% | 65.98% *(77.54 / 65.95 / 58.22)* | **65.57%** *(74.55 / 64.00 / 58.16)* | 36.50% |
| 3 | **GPT-6.1 Sol** | `Codex` | 54.61% | 60.17% *(70.45 / 60.24 / 53.18)* | 61.83% *(72.09 / 57.92 / 55.48)* | 35.73% |
| 4 | **Gemini-4-Argon** | `Claude Code` | 46.46% | 49.86% *(65.72 / 50.61 / 38.49)* | 55.80% *(63.53 / 56.28 / 47.60)* | 30.00% |
| 5 | **Kimi-K3.1-Pro** | `Claude Code` | 40.20% | 47.16% *(61.94 / 46.16 / 38.12)* | 45.97% *(53.25 / 47.50 / 37.15)* | 19.83% |
| 6 | **DeepSeek-Flash** | `Claude Code` | 31.68% | 35.37% *(50.75 / 34.22 / 26.09)* | 40.71% *(47.88 / 37.62 / 36.64)* | 14.90% |
| 7 | **Qwen3.8 Max** | `Claude Code` | 31.38% | 34.78% *(53.43 / 35.72 / 21.37)* | 38.34% *(51.15 / 40.46 / 23.40)* | 17.30% |
| 8 | **GLM-5.3-Flash** | `Claude Code` | 23.61% | 24.84% *(38.61 / 23.60 / 16.70)* | 31.74% *(46.37 / 31.23 / 17.63)* | 12.90% |

### 4. 什么 Setting 效果最好？（PrevisWorld 核心实证结论）

1. **上游模型 + Harness 最优组合**：
   - **T2C（纯文本）与总榜最优**：**`GPT-6 Astra + Codex`**（T2C `66.12%`，L1 达 `78.33%`），与 `Claude Opus 5.5 + Claude Code`（T2C `65.98%`）几乎打平。
   - **I2C（参考图对齐）最优**：**`Claude Opus 5.5 + Claude Code`**（I2C `65.57%`，L1 `74.55%` / L3 `58.16%`），明显领先 `GPT-6 Astra + Codex`（`63.64%`），体现出更强的视觉反演与构图还原力。
   - **关键观察**：`Gemini-4-Argon` 在 `Claude Code` 下反而 I2C (`55.80%`) 高于 T2C (`49.86%`)，说明多模态参考图对视觉强模型有显著正向锚定作用。
2. **几何粒度 Setting（L1 vs. L2 vs. L3）——最关键的端到端权衡**：

| 代理粒度 Setting | 上游 T2C 均分趋势 | 6 视频后端均值：Proxy 保真度 (`R1–R7`) | 6 视频后端均值：真实感 (`Realism`) | 6 视频后端均值：画质 (`Q1–Q3`) | 端到端 7 维总分（Seedance 2.5 / Kling 4.0 / Wan 3.0 / MiniMax H3） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **L1 Blockout（空间粗模）** | **最高**（Top 模型 ~78%） | 3.97 / 5 | **3.95 / 5** | **4.28 / 5** | **3.45 / 3.27 / 3.08 / 3.06**（**代理组全部第一**） |
| **L2 Structured（结构动作模）** | 降 ~12 pp | 4.11 / 5 | 3.53 / 5 | 4.08 / 5 | 3.23 / 3.23 / 2.95 / 2.83 |
| **L3 Detailed（精细细节模）** | 降 ~20–29 pp | **4.17 / 5** | 2.96 / 5 | 3.82 / 5 | 2.99 / 3.05 / 2.81 / 2.61 |

> [!TIP]
> **PrevisWorld 最核心的结论（直接指导 XM-World Stage 3）**：
> - **端到端综合视频质量最优 Setting = `L1 Blockout` 粗模**（在全部 4 个视频后端上夺冠）：只把**布局、全局轨迹、遮挡、支撑与运镜**在 3D 里定死，把表观材质和局部自然微动作留给下游视频模型补全，避免过细的 L3 几何把真实感锁死（Realism 从 `3.95` 掉到 `2.96`）。
> - **强原图/原视频结构保真最优 Setting = `L2 / L3`**（如 Wan 3.0 的原图参考保真分随粒度单调上升：`L1=3.13 → L2=3.39 → L3=3.52`），但需以牺牲画面自然度为代价。
> - **混合最优原则**：*"Allocate detail where it resolves the task. Build the spatial plan. Verify it. Let the video model complete the rest."* —— **大场景用 L1 粗模，仅在决定交互成败的主体/关键部件上给 L2 结构**。

---

## 四、可供直接对比参照的现成开源 T2C / CWM 框架清单

如果你想找现成的开源 T2C（Text-to-Code 3D/World）框架作为 **XM-World 的直接 Baseline 或架构对照**，按与 XM-World 的技术贴近度分为三档：

### 第一梯队：最值得直接拿来与 XM-World 对照的开源 T2C 框架（可直接跑 Three.js 或端到端评测）

| 框架 / 仓库 | 开源状态 & 引擎 | 核心特色与可参照点 | 与 XM-World 的对照价值 |
| :--- | :--- | :--- | :--- |
| **1. `3DCodeVerse`**<br>`gaoypeng/3dcodeverse` (`arXiv:2610.22341`) | **全开源**（Harness + 2M 数据集 + Claude Code / Codex 插件）；原生支持 **Three.js**、Blender `bpy`、CadQuery、URDF、GLSL | **Planner + 并行 Sub-agent DAG Harness** + 三轨自动闭环门控（执行日志 + 尺寸/碰撞/关节数值测量 + 多视角 VLM Rubric） | **最高价值对照**：同样支持 **Three.js 纯代码生成**，可直接与我们单 Agent `Stirrup` 对比「单 Agent 轻量快速」vs.「多 Agent DAG 深度验证」的速度/质量 Pareto 前沿！ |
| **2. `EdenLive` (`EdenGolem`)**<br>`VAST-AI-Research/EdenLive` | **全开源**（含我们本地 `third_party/EdenLive`）；**Three.js + Node.js** + LightX2V 5B/14B 渲染器 | `Claude Code` + `EdenGolem` Skill（基于 `VisualFactory` 预制积木资产库快速拼装可玩 Three.js 粗模） | **最佳范式消融对照**：同为 Three.js 实时交互，正好与 XM-World 构成 **「Prefab 积木库组装」vs.「纯程序化几何建模」** 的对照实验。 |
| **3. `PrevisWorld`**<br>`PrevisWorld/PrevisWorld` | **全开源**（615 任务、Harbor Docker、Blender MCP、Clay + V2V + E2E 三阶段评测器）；**Blender 4.5.3** | 行业最完整的 **T2C / I2C / V2C + L1/L2/L3 三档粒度** 全链路基准，以及 `S0` 几何白名单规范 | **最佳方法论与粒度消融参照**：可直接借鉴其 `S0` 几何极简白名单、I2C 参考图协议与 V2V/E2E 评测 Rubric。 |
| **4. `AA-3D / Stirrup`**<br>`ArtificialAnalysis/Stirrup` | **全开源**（已集成在 XM-World `third_party/Stirrup`）；**Three.js** 离线沙箱 | 统一无偏置 Agent 执行框架，剥离各厂 CLI 差异 | XM-World 已将其作为跨模型公平评测底座。 |

### 第二梯队：Blender / 特定引擎 T2C 基准与游戏引擎 CWM 框架

| 框架 / 仓库 | 开源状态 & 引擎 | 核心特色与局限 |
| :--- | :--- | :--- |
| **5. `Matrix-Game 4.0`**<br>`SkyworkAI/Matrix-Game` (`Matrix-Game-4/`) | **开源 (Apache-2.0)**；轻量游戏引擎 + Multimodal Coding Agent + 480p@60FPS 因果渲染器 | 强在实时游戏闭环与运行时自然语言改玩法，但 Coding Agent 偏**在预置游戏工程（古堡/埃及/赛车）上增量改代码**，并非零起步通用 T2C 造世界。 |
| **6. `BlenderWorld`**<br>`QwenLM/BlenderWorld` | **全开源**；**Blender 4.2** + Harbor 容器 + 223 任务 / 2,651 二元 Rubric | PrevisWorld 姐妹项目，专注离线 `.blend` 资产/场景创作质量，不测交互控制或下游视频渲染。 |
| **7. `VibePrevisBench`**<br>天津大学 & Kling AI (2026) | 论文 + 基准；**Blender** 4D 灰模代理（242 任务：剧本/图/续写/视频） | 强在“规则化 3D 场景检查 + VLM 画面检查”双轨评测，面向影视多镜头而非实时 `WASD` 交互。 |

### 第三梯队：开源重点在“下游神经渲染器”的 CWM 项目（上游 T2C 非独立基准）

- **`CWM 2.0` (`inclusionAI/CodeWorldModel`)**：核心开源的是下游 4 步流式渲染器 `Invoker-Render`（`ProForcing`、30 分钟无漂移、任意粒度代理），未提供独立开箱即用的通用 T2C 评测框架。
- **`AgentGarten` (`MirroS-Lab/AgentGarten`)**：核心开源的是 `Adversarial Forcing` 共享神经渲染器（Cosmos3-Nano 基座，消费 Depth + Normal），显式 Code Worlds 与 Agent Playbook 闭环仍在逐步释放。
- **`SolarRenderer` (`Enderfga/SolarRenderer`) & `GameWM` (`game-world-model/GameWM`)**：均以通用结构渲染/游戏引擎-视频解耦为核心，上游不提供独立 T2C 场景生成框架。

---

## 五、对 XM-World 下一步演进的 3 条直接建议

1. **Stage 2 评测补充“轻量 L1 粗模档”对比**：目前我们默认让 Three.js Agent 生成 1,000–2,000 个 mesh 的偏 L3 精细场景（单次生成 6–18 分钟）。结合 PrevisWorld 的 `L1 > L2 > L3` 结论，建议在 Stage 3 DiT 消融中**显式对比 `L1 极简灰模` vs. `当前精细程序化场景`**——若 L1 在你的 DiT 上同样既保控制又提真实感，上游生成延迟可从 ~6 分钟直接压缩到 **30–60 秒**，直接打透 `Efficient CWM` 的核心卖点！
2. **可选接入 `I2C`（首帧参考图约束）通道**：借鉴 PrevisWorld 的 `ref_01.png` + `t_output=0` 协议，在 `xm_world.py` 中增加 `--ref-image` 并在 `verify_scene` 增加 `Ref vs. Render t=0` 并排对比图，同时解锁 I2V+Control 下游管线与多模态空间反演评测。
3. **坚持 `Stirrup` 统一 Harness 做跨模型公平评测**：PrevisWorld 中 GPT 系用 `Codex`、其余用 `Claude Code`，会引入 Harness 混淆因子；我们在 IDC 上用统一 `Stirrup`（且已将 `max_tokens` 提至 `65536`）能得出比混用 CLI 更干净的模型裸能力排序。
