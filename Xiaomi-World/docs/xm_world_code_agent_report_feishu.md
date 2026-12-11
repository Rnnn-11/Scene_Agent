# XM-World 前期调研与能力评测汇报（Code Agent 专题）

> 📋 **项目**：XM-World（Efficient Code World Model）
> 🎯 **汇报聚焦**：上游 Code Agent 场景生成范式、开源生态与数据调研、多维度 API 实测对比（下游 DiT 暂略）
> 📅 **日期**：2026-12-02

---

## ⚡ 一分钟速览（核心结论）

- **Condition 粒度定调**：结合 PrevisWorld 实证（`L1 > L2 > L3`），下游 DiT 代理不应盲目堆砌高面数精雕，而应采用 **「大场景 L1 粗模定空间/透视/遮挡 + 交互主体 L2 结构」**，兼顾真实感与分钟级生成效率。
- **开源数据现状**：`3DCodeFactory`（Three.js + bpy 多轮轨迹）与 `3DCodeVerse-2M` 可作基础语法预热，但均缺乏 `WASD/step` 确定性接口、ADE20K 语义与高效短轮收敛，需采用 **「开源预热 + 前沿教师短轨迹蒸馏 + 沙箱 RL」** 自建数据。
- **最优模型与范式**：综合效率与质量由 **`GPT-6.2 Astra (High/XHigh)`** 与 **`Gemini 4 Neon (High/XHigh)`** 领跑；**`Pure I2C`（单图生 3D 世界）** 的空间结构对齐度达 `T2C` 的 **3.2 倍**，`GPT-6.2 Astra High` 单轮 `I2C Pass@1`（197s）即超越其余家族多轮终版。
- **Harness 与引擎结论**：原生 CLI（尤其 **`Codex CLI`** 分块写代码）可显著提升同模型上限，但跨模型公平评测应坚持统一 `Stirrup`；**`Three.js` 与 `Blender` 的核心瓶颈均在 LLM 空间规划能力**，实时交互闭环坚持以 `Three.js` 为主力。

---

## 一、现有 Code Agent 场景生成范式与 Condition 粒度

### 1.1 场景生成标准 Pipeline

上游 Code Agent 构建可控 3D 代理世界，可拆解为 **前置任务分流（Task）+ 4 个核心配置轴**：

```mermaid
flowchart TB
    subgraph Task["前置任务分流 (Task)"]
        T2C["T2C: 文生世界 (纯文本)"]
        I2C["I2C: 图生世界 (首帧图锚定)"]
        V2C["V2C: 视频反演 (如 MAVE)"]
    end

    T2C --> M
    I2C --> M
    V2C --> M

    subgraph Pipe["Code Agent 3D 场景生成主链路"]
        direction LR
        M["Model / Thinking 强度"] --> H["Harness (Stirrup / 原生CLI / Skill & Prompt)"]
        H --> E["工作环境 (Three.js / Blender)"]
        E --> L["Loop 闭环 (One-shot / 快修 / 多轮DAG)"]
    end

    L --> Out["多通道代理流: RGB / Clay / Depth / Normal / ADE20K / Poses"]
    Out --> DiT["下游通用条件 DiT 渲染"]
```

- **Task 分流**：`T2C` 灵活但易陷入中心对称模板且首帧风格漂移；`I2C` 锁死首帧相机外参与透视，天然契合下游 `I2V + Multi-Control DiT`。
- **4 轴权衡**：`Model/Thinking` 决定空间推理上限；`Harness + Skill/Prompt` 决定工程规范与工具链适配；`工作环境` 区分实时交互（Three.js）与离线预演（Blender）；`Loop` 权衡有效通过率与耗时/Token 成本。

### 1.2 结合 PrevisWorld 协议：确定下游 Condition 粒度

**PrevisWorld**（Qwen 团队，615 任务，Blender 4.5 + Harbor + `clay-blender-mcp`）对「3D 预演代理 → 下游视频模型」做了最系统的全链路验证：

- **协议设计**：禁用外部 Skill，将百余行 `S0` 功能几何白名单直接内联进 `query.md`，显式划分 **L1（纯功能粗模，禁装饰） / L2（结构关节模） / L3（精细细节模）** 三档；`I2C` 挂载有序参考图并标定 `t_output` 时间锚点。
- **跨 4 大视频后端实证结果**：

| 代理粒度 | 上游 T2C 均分 | 视频真实感 Realism | 视频画质 Q1-Q3 | 端到端总分 (Seedance 2.5 / Kling 4.0 / Wan 3.0 / MiniMax H3) |
| :--- | :---: | :---: | :---: | :---: |
| **L1 Blockout（空间粗模）** | **最高 (~78%)** | **3.95 / 5** | **4.28 / 5** | **3.45 / 3.27 / 3.08 / 3.06（全部第一）** |
| **L2 Structured（结构模）** | 降 ~12 pp | 3.53 / 5 | 4.08 / 5 | 3.23 / 3.23 / 2.95 / 2.83 |
| **L3 Detailed（精细模）** | 降 ~20–29 pp | 2.96 / 5 | 3.82 / 5 | 2.99 / 3.05 / 2.81 / 2.61 |

> 💡 **XM-World Condition 粒度定调**：过细的 L3 代理不仅拖慢上游速度、拉低通过率，反而会锁死下游 DiT 真实感（`3.95 → 2.96`）。推荐采用 **「大场景 L1 粗模定空间/遮挡/运镜 + 动态交互主体 L2 刚体关节」** 的混合粒度，有望将上游生成耗时从 6–10 分钟压缩至 **1 分钟级**。

---

## 二、开源生态调研：Harness、Skill/Prompt 与 3D 训练数据

### 2.1 主流开源 Harness 及 Skill / Prompt 设计

| 项目 / 框架 | 引擎与定位 | Harness 架构 | Skill & Prompt 设计 | 闭环验证与参考点 |
| :--- | :--- | :--- | :--- | :--- |
| **AA-3D (`Stirrup`)** | Three.js / Blender 跨模型评测 | 统一轻量离线沙箱，单 Agent 剥离各厂 CLI 差异 | 仅给自然语言 Brief，无强绑定 Skill | 离线截图自检（上限 250 轮/3h）；**公平评测底座** |
| **EdenLive (`EdenGolem`)** | Three.js 可玩粗模 + 实时渲染 | `Claude Code` + `EdenGolem` 技能包 | **状态机 Skill**：`SKILL.md` + `grimoire/` 分阶段指令 + `VisualFactory` 预制积木 | `forge/` 门控（静态+键鼠回放+胜负闭环）；适合做 Prefab 消融对照 |
| **AgentGarten** | Code Worlds + 共享渲染器 | 确定性仿真器 + 4–10 轮策略演进 | 提炼文本 **Playbooks** 进化策略，非 3D 建模 Skill | 导出 `Depth + Normal` 给 Cosmos3-Nano；偏策略学习而非 T2C |
| **Matrix-Game 4.0** | 轻量游戏引擎 + 1-2 步因果 DiT | 内置 Multimodal Coding Agent + 游戏引擎 | 面向**预置工程（古堡/埃及/赛车）增量改规则**与动态 Caption | 引擎硬保规则，实时吐低模 RGB（480p@60FPS）；不支持零起步 T2C |
| **MAVE** | Blender 影视镜头反演 (`V2C`) | 三段式管线（观测 → 建模 → 证据校验） | 围绕相机/人体尺度反演的结构化 Prompt | **数值证据闭环**（尺度/位置误差驱动修正）；可借鉴对齐度指标 |
| **PrevisWorld** | Blender 4.5 多粒度预演基准 | Harbor 容器 + `Codex` / `Claude Code` + MCP | **禁外部 Skill**，任务头内联 `S0` 几何白名单与镜头合同 | 允许长程渲染接触表自检；**L1/L2/L3 与 I2C 协议标杆** |
| **3DCodeVerse** | 多语言 3D 代码生态（含 Three.js/bpy） | **多 Agent DAG**（Planner 拆解 + 并行 Sub-agent） | Planner 拆解组件/尺寸/空间关系，子 Agent 分模块编码 | **三轨自动门控**（日志 + 3D 数值测量 + VLM）；单 Agent vs DAG 最佳对照 |
| **XM-World** *(本项目)* | Three.js / Blender 通用高效 CWM | `Stirrup`（评测）+ 隔离原生 CLI（上限探索） | 官方 `threejs-*` Skill + **极薄边界契约**（`WASD/step`、ADE20K、I2C），零 Prefab | 确定性校验 + 1–2 轮 2×2 四通道拼图自检；兼顾高效与零资产偏置 |

### 2.2 开源 3D Code Agent 训练数据调研与适配性

目前公开生态中与 3D Code Agent 最直接相关的 5 个数据集如下，**均无法直接开箱适配 XM-World**：

| 数据集 | 规模与形态 | 覆盖引擎 / 语言 | 适配度 | 缺口与复用方式 |
| :--- | :--- | :--- | :---: | :--- |
| **`3DCodeFactory`** *(小红书 Dots Studio)* | **5,045 条**多轮轨迹（SFT 6,400+；均值 >1M tok / 413 轮工具调用） | **Blender `bpy` (2,920)** + **Three.js 交互 (2,125)** | **中高** | **最接近任务**（含 Playwright 交互验证）；但 400+ 轮过于冗长，缺 `step` 契约、ADE20K 与 L1/L2 控制；可筛选裁切作预热 |
| **`3DCodeVerse-2M`** *(arXiv:2610.22341)* | **203 万条**代码-条件对（~27 万可执行程序，ShareGPT 格式） | `bpy` / `Three.js` / CAD / URDF / GLSL | **中** | 以静态单体/CAD/Shader 为主，缺可漫游动态大场景与多通道语义；仅适合做 3D 语法 Cold-Start |
| **`BlenderFORGE`** *(开源框架 + 合成数据)* | 数千条局部编辑任务 + 沙箱 RL 环境 | `Blender bpy` | **中低** | 偏物体摆放/光照/材质局部修改，非从零建世界；其 **沙箱确定性奖励 + `AgentLoop-RL`** 范式极值得借鉴 |
| **`Sand3D`** *(Sandflow)* | **10.6 万**静态 3D 物体 | 自定义参数化代码语言 | **低** | 非原生 Three.js / bpy，且仅限静态单体 |
| **`MAVEData-3K`** *(arXiv:2611.22464)* | **3,000 对**灰模-实拍视频 | `Blender` 灰模 | **低** | 面向 V2C 反演与下游 V2V 渲染器训练，不适配 Code Agent SFT |

> 💡 **XM-World 数据构造建议（三段式）**：
> 1. **语法预热**：筛选 `3DCodeFactory` / `3DCodeVerse` 的 `Three.js` 场景子集做基础空间编码 Cold-Start；
> 2. **短轨蒸馏**：用实测最强教师（`GPT-6.2 Astra + Codex` / `Gemini 4 Neon XHigh` / `Opus 5.5 + Claude Code`）在 XM-World 契约下合成 **1–2 轮高质短轨迹**（覆盖 T2C/I2C 与 L1/L2）做 SFT；
> 3. **确定性 RL**：借鉴 `BlenderFORGE`，用无头 Chromium/Blender 校验指标（通过率、语义覆盖、位移、首帧对齐分）驱动轻量 `AgentLoop-RL`。

---

## 三、前期批量实测结果汇总与分析

> 📌 **统一测试协议**：3 个跨领域代表场景（`R3_alpine_village` 户外漫游、`D2_elevated_highway` 自动驾驶、`G1_cyberpunk_megacity` 开放世界），单轨迹双阶段（`oneshot` Pass@1 首稿快照 + 至多 2 轮 `stirrup_fast` 视觉自检修复），统一录制 `720p@24fps` 六通道流。累计完成 **23 组模型配置 / 170 组评测卡片**。

### 3.1 跨模型综合排行（Three.js · 统一 Stirrup / 本地隔离）

**核心结论**：**`GPT-6.2 Astra (High/XHigh)`** 与 **`Gemini 4 Neon (High/XHigh)`** 处于 S 级断层领先（均 90+ 分、双阶段 100% 通过）；`GPT-6.2 Astra` 速度更快且新增 Token 仅为 Gemini 4 的 **1/3**，`Gemini 4 Neon` 的手工级建筑构件密度最高；国产第一为 **`Qwen4-Max`**（85.0 分）；极致低延迟为 **`GPT-6 Sol`**（`Pass@1` 仅 **84s**）。

| 排名 | 模型配置 | 通过率 (`P@1 → 修`) | 均时 (`P@1 → 修`) | 新增 Token | 网格 / 三角面 / FPS | 综合分 (100) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **`gpt-6.2-astra-xhigh`** | **3/3 → 3/3** | 231s → 489s | **75k** | 601 / 237k / 2.1 | **91.8** |
| **2** | **`gpt-6.2-astra-high`** | **3/3 → 3/3** | **168s → 375s** | **68k** | 421 / **291k** / 3.8 | **90.8** |
| **3** | `gemini-4-neon-xhigh` *(本地)* | **3/3 → 3/3** | 444s → 683s | 230k | **1,586** / 72k / 2.9 | **90.5** |
| **4** | `gemini-4-neon-high` *(本地)* | **3/3 → 3/3** | 369s → 565s | 178k | 1,306 / 75k / 5.5 | **90.2** |
| **5** | `gpt-6.2-astra` *(默认)* | **3/3 → 3/3** | **144s → 348s** | 93k | 501 / 185k / 2.6 | **89.4** |
| **6** | `claude-opus-5-5` *(默认)* | **3/3 → 3/3** | 508s → 780s | 634k | 1,272 / 78k / 5.2 | **87.6** |
| **7** | `gpt-6-sol-xhigh` *(2/2)* | **2/2 → 2/2** | **131s → 303s** | **65k** | **2,179** / 83k / 5.7 | **86.5** |
| **8** | `qwen4-max` *(国产第一)* | **3/3 → 3/3** | 217s → 356s | **66k** | 429 / 55k / 5.9 | **85.0** |
| **9** | `gemini-4-argon` | **3/3 → 3/3** | 275s → 355s | 73k | 854 / 41k / 6.3 | **84.8** |
| **10** | `gpt-6-astra-high` | **3/3 → 3/3** | 222s → 419s | 211k | 391 / 245k / 2.0 | **84.6** |
| **11** | `gpt-6-sol` *(极速王)* | **3/3 → 3/3** | **84s** → 288s | **58k** | 2,521 / 52k / 2.8 | **84.5** |
| **12** | `claude-haiku-5-5-high` | 2/3 → **3/3** | 531s → 788s | 792k | 576 / 92k / 5.4 | **82.6** |
| **13** | `claude-opus-5-5-high` | 2/3 → **3/3** | 867s → 1,401s | 1,074k | 1,063 / 64k / **8.2** | **82.5** |
| **14** | `deepseek-v4.1-flash` | **3/3 → 3/3** | 228s → 302s | 160k | 451 / 45k / **7.4** | **81.6** |
| **15** | `claude-sonnet-5-5-high` | 2/3 → **3/3** | 986s → 1,445s | 1,072k | 887 / 75k / **9.9** | **80.8** |

*注：补充对照中 `gemini-4-carbon-high`（Pass@1 2/3, 1,130s）被 `Neon` 全面帕累托支配；`kimi-k3.1-pro`（3/3, 806s）稳健偏慢；`qwen3.8-flash`（2/3）与 `deepseek-v4-pro`（1/3）可靠性不足。*

### 3.2 Thinking 强度消融规律（Default vs. High vs. XHigh）

**核心结论**：不同家族对推理预算的缩放曲线完全不同——**GPT-6 精炼单调正向缩放，Gemini 4 Neon 全面支配 Carbon，Claude 5.5 中轻杯大幅受益、超大杯边际递减**。

| 模型家族 | 档位变化 | 思考开销 / 耗时变化 | 质量与工程表现变化 | 推荐配置 |
| :--- | :--- | :--- | :--- | :--- |
| **GPT-6.2 Astra** | 默认 → `high` → `xhigh` | 仅增 **1.7k–3.2k** 精炼思考 Token；348s → 489s | 代码 `20.9 → 32.4 KB`，三角面 `185k → 291k`，三档均 **3/3 全过** | 在线用 **`high`**，离线用 **`xhigh`** |
| **GPT-6 Astra / Sol** | 默认 → `high` / `xhigh` | 仅增 **3.0k–3.9k** 思考 Token；耗时增幅温和 | `gpt-6-astra` `Pass@1` 由 2/3 → **3/3**；`sol-xhigh` 达 2,179 网格 / 5.7 FPS | 开启 `high / xhigh` 性价比极高 |
| **Gemini 4** | `Carbon High` vs. `Neon High / XHigh` | `Neon High` 快 **2.0×**、省 **62%** 总 Token | `Neon` 均 **3/3 全过**；`Neon XHigh` 首稿即零共面 Bug、细节全场最佳 | 全面弃用 Carbon，选 **`Neon High / XHigh`** |
| **Claude 5.5** | 默认 → `high / 32k` | 思考暴涨 **49k–146k** Token；耗时翻倍至 ~1,400s | `Haiku` 修平歪斜视角且语义飙至 **23 类**；`Sonnet` 模块化令 FPS 翻倍至 **9.9**；`Opus` 收益饱和 | `Haiku/Sonnet` 开 `high`；**`Opus` 用默认档** |

### 3.3 Harness 消融：统一 `Stirrup` vs. 原生 `Claude Code` / `Codex CLI`

**核心结论**：固定同一底层模型（`R3_alpine_village`，严格四层隔离），切至原生 Harness 后**视觉与四通道质量均有肉眼可见的质变跃升**；其中 **`GPT-6.2 Astra XHigh + Codex CLI`** 为帕累托最优。

| 模型 + Harness 组合 | 代码体积 | 网格 / 三角面 | 耗时 / 轮数 | 四通道质量表现 | 关键机制差异 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Opus 5.5 + `Stirrup`** | 72.7 KB | 1,075 / 119k | 1,015s / 15 轮 | 溪水锯齿穿模、灌木方块化、偏暗 | 单轮整文件写入，仅 1 轮常规修改 |
| **Opus 5.5 + `Claude Code`** | **90.9 KB** | **275 / 179k** | 1,800s / 39 轮 | **精细石砌基座/石阶/车辙，零穿模** | 主动 `node --check` 预检 + PIL 裁图放大 16 次精修（耗 ~183k 思考） |
| **Astra XHigh + `Stirrup`** | 35.8 KB *(压缩)* | 252 / 245k | 499s / 11 轮 | 画面优，但 **Depth 有浮空三角伪影** | 单次 `write_file` 触发代码压缩倾向 |
| **Astra XHigh + `Codex CLI`** | **60.2 KB** | **170 / 396k** | **510s** *(P@1 468s)* | **纯 Pass@1 反超，四通道零伪影** | Shell 分块追加（`cat >>`）解除压缩焦虑 + `InstancedMesh` 批处理 |

*注：Codex 组首检后遇并发网关 429 提前退出，成绩为 0 修复纯 Pass@1。*

> 📌 **工程反哺**：跨模型公平横评继续锁定 `Stirrup`；同时把原生 CLI 验证有效的三项习惯——**分块模块化写入、`node --check` 语法秒检、返回高清独立 `shaded_rgb.png`**——直接反哺进 XM-World 自研轻量 Harness。

### 3.4 Loop 闭环与任务模态对比：`T2C` vs. `Pure I2C`（5 模型 × 3 场景 = 60 组）

**核心结论**：`Pure I2C`（零场景文本剧透，仅给首帧图 + 2 条运动契约）将边缘结构相关系数 `EdgeCorr` 提升 **3.2 倍**，彻底打破 T2C 中心对称模板先验，且生成的程序化代码量反增 **+23%**；**`gpt-6.2-astra-high` 仅靠单轮 `I2C Pass@1`（197s，对齐分 82.0）即超越其余所有模型家族的多轮终版**。

| I2C 排名 | 模型 | I2C 通过率 (`P@1 → 修`) | 首帧对齐 `RefAlign` (`T2C → I2C 终版`) | 边缘相关 `EdgeCorr` (`T2C → I2C`) | I2C 耗时 (`P@1 → 终版`) | I2C 综合分 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **`gpt-6.2-astra-high`** | **3/3 → 3/3** | 75.2 → **84.2** (+9.0) | +0.136 → **+0.409** | **197s → 722s** | **89.0** |
| **2** | **`gpt-6.2-astra-xhigh`** | **3/3 → 3/3** | 76.2 → **87.3** (**+11.1**) | +0.114 → **+0.482** | 348s → 991s | **87.9** |
| **3** | `gemini-4-argon` | **3/3 → 3/3** | 62.5 → **72.2** (+9.7) | -0.043 → +0.120 | 382s → 1,155s | **74.1** |
| **4** | `qwen4-max` | 2/3 → **3/3** | 73.1 → 68.9 (-4.2) | +0.081 → +0.021 | 356s → 743s | **72.4** |
| **5** | `claude-opus-5-5` | **3/3 → 3/3** | 68.6 → 68.8 (+0.2) | +0.060 → +0.100 | 1,234s → 2,018s | **68.4** |
| **均值** | **5 模型平均** | **93.3% → 100%** | **71.1 → 76.3 (+5.2)** | **+0.070 → +0.226 (3.2×)** | **I2C 为 T2C 的 2.39×** | **78.4** |

- **Loop 闭环权衡**：1–2 轮视觉闭环将全员通过率拉至 **100%** 并提升 **11/15** 组 I2C 首帧配准，但耗时增 `1.5×–2.4×`、累计 Token 放大 `4×–10×`。对旗舰模型，**「1 轮生成 + 1 轮快检修复」**即为最优甜点。

### 3.5 工作环境对比：`Three.js (WebGL2)` vs. `Blender 4.5 LTS (bpy)`

**核心结论**：在同题 `R3_alpine_village` 上，**3D 场景质量的决定性瓶颈是 LLM 空间规划能力而非建模软件**——同模型在两套环境下产出的几何完整度与 ADE20K 语义覆盖率高度接近。

| 引擎 × 档位 | 网格 / 三角面 | 语义类数 | 生成耗时 (含 2 修) | 720p 六通道录制 | 实时 `WASD` 交互与特征 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Three.js · `Neon High`** | 1,355 / 102.5k | 16 (100%) | **570s** *(P@1 422s)* | CPU SwiftShader (~7.1 FPS) | **原生零依赖直跑**，直接暴露 `step` 状态机 |
| **Three.js · `Neon XHigh`** | **1,992** / 127.4k | **17** (100%) | **660s** *(P@1 478s)* | CPU SwiftShader (~4.7 FPS) | 细部极密，高 draw call 需引导 `InstancedMesh` |
| **Blender 4.5 · `Neon Medium`** | 380 / 81.7k | 15 (100%) | ~614s | **M5 Metal 96.4s** *(600 帧)* | 离线渲染快；实时漫游需导 `scene.glb` 桥接页 |
| **Blender 4.5 · `Neon XHigh`** | 347 / **178.2k** | 16 (100%) | ~915s *(P@1 ~428s)* | **M5 Metal 91.5s** *(600 帧)* | 3D Voronoi/Wave 材质细腻；导 glTF 需自动折平节点防发白 |

> 💡 **引擎选型结论**：实时流式交互闭环坚持以 **`Three.js`** 为主力（原生 WebGL 状态机、零桌面重依赖）；**`Blender`** 作为离线高质量影视预演与 L1–L3 数据合成补充引擎。

---

## 四、下一步行动建议（Action Items）

- [ ] **P0 · 启动 L1+L2 极简代理粒度消融（衔接 Stage 3 DiT）**：借鉴 PrevisWorld `S0` 白名单新增极简粗模契约，与当前 L3 精细场景的 6 通道视频包共同喂给下游 DiT，验证「降模提速 5× 且提升真实感」的核心假设。
- [ ] **P0 · 锁定双模前端路由**：在线交互试跑 **`T2I (~3s) → GPT-6.2 Astra High (I2C Pass@1, ~197s)`**；离线教师数据采集采用 **`GPT-6.2 Astra XHigh + Codex CLI`** 与 **`Gemini 4 Neon XHigh`**。
- [ ] **P1 · 升级自研轻量 Harness**：在 `xm_world.py` 中吸收原生 CLI 三项最佳实践（分块/模块化写入、`node --check` 预检、高清独立 `shaded_rgb.png` 反馈），同时保留标准 `Stirrup` 做跨模型公平评测。
- [ ] **P1 · 启动专用 Code Agent 数据构造**：基于 `3DCodeFactory` / `3DCodeVerse` 做 Three.js 基础语法预热，重点通过自研契约蒸馏前沿教师的 **1–2 轮短轨迹**，并结合沙箱确定性奖励探索 `AgentLoop-RL`。
