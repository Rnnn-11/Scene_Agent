# XM-World 前期调研与能力评测汇报（Code Agent 场景生成专题）

> **研究定位**：构建高效解耦的 Code World Model（`Code Agent 构造 3D WorldState + 条件流` → `通用 DiT 神经渲染`）。本汇报聚焦**上游 Code Agent 环节**，统筹前期跨会话批量 API 实验与开源生态调研，覆盖：① 范式抽象与条件粒度共识；② 开源 Harness、Skill/Prompt 及 3D 训练数据调研；③ 多模型/推理强度/Harness/引擎/模态实测对比。

---

## 一、现有 Code Agent 场景生成范式与 Condition 粒度决策

### 1.1 场景生成标准 Pipeline（含 Task 分流）

上游 Code Agent 生成可控 3D 代理世界的全流程可解耦为 **1 个前置任务分流（Task）+ 4 个核心设计轴**：

```mermaid
flowchart TB
    subgraph Task["前置任务分流 (Input Modality)"]
        T2C["T2C: 文生世界 (纯文本场景指令)"]
        I2C["I2C: 图生世界 (首帧参考图 + 运动契约, 适配 I2V+Control)"]
        V2C["V2C: 视频反演 (影视/实拍镜头 -> 3D 灰模, 如 MAVE / PrevisWorld)"]
    end

    T2C --> M
    I2C --> M
    V2C --> M

    subgraph Pipeline["Code Agent 3D 场景生成主链路"]
        direction LR
        M["1. Model / Thinking 强度\n(基座模型家族 x 推理深度:\nDefault / Medium / High / XHigh)"]
        H["2. Harness 执行框架\n(AA-3D 统一 Stirrup vs.\nClaude Code / Codex / Antigravity;\n是否挂载 Skill 与 Prompt 契约)"]
        E["3. 3D 工作环境\n(Three.js WebGL 实时交互\nvs. Blender bpy / MCP 离线预演)"]
        L["4. Loop 闭环策略\n(One-shot 直出 vs. 1-2 轮快修\nvs. 长程多轮 / DAG 多 Agent)"]
        M --> H --> E --> L
    end

    L --> Out["同步多通道结构代理流 (Condition)\nShaded RGB / Clay / Depth / Normal / ADE20K Semantic / Poses"]
    Out --> DiT["下游通用条件 DiT 神经渲染"]
```

- **T2C vs. I2C 的下游映射**：`T2C` 仅靠文本驱动，灵活但易陷入中心对称构图且首帧外观漂移；`I2C` 通过单张首帧图锁死相机针孔外参与空间透视，天然对齐 `I2V + Multi-Control DiT` 管线。
- **4 个核心控制轴权衡**：`Model/Thinking` 决定空间推理上限；`Harness + Skill` 决定工程规范、工具分布对齐与评测公平性；`工作环境` 决定实时交互 vs. 离线渲染属性；`Loop` 决定可靠率与延迟/Token 的帕累托边界。

### 1.2 结合 PrevisWorld 协议与结论：确定下游 Condition 粒度

**PrevisWorld**（Qwen 团队，615 任务，Harbor 容器 + Blender 4.5.3 + `clay-blender-mcp`）是目前最系统的「3D 预演代理 → 下游视频模型渲染」全链路基准，其两项核心设计与实证结论直接指导 XM-World 的 Condition 粒度设计：

1. **输入与几何白名单协议（`S0` 内联契约）**：
   - **I2C 协议**：挂载有序参考图（`reference/ref_01.png`），显式标注 `t_output` 时间锚点，强制 `t=0` 构图配准。
   - **三档几何抽象粒度**：在任务头内联 `S0` 规范（禁用外部 Skill），强制区分 **`L1 Blockout`（纯功能粗模白名单：只建定位/路径/遮挡/支撑/事件刚体，禁装饰细节）**、**`L2 Structured`（结构与关节动作模）**、**`L3 Detailed`（精细细节模）**。
2. **PrevisWorld 端到端实证结论（跨越 4 大视频后端）**：

| 代理粒度 | 上游 Agent T2C 均分 | 视频端 Proxy 保真度 (5分) | 视频端真实感 Realism (5分) | 视频端画质 Q1-Q3 (5分) | 端到端总分 (Seedance 2.5 / Kling 4.0 / Wan 3.0 / MiniMax H3) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **L1 Blockout（空间粗模）** | **最高（Top ~78%）** | 3.97 | **3.95** | **4.28** | **3.45 / 3.27 / 3.08 / 3.06（全后端第一）** |
| **L2 Structured（结构模）** | 降 ~12 pp | 4.11 | 3.53 | 4.08 | 3.23 / 3.23 / 2.95 / 2.83 |
| **L3 Detailed（精细模）** | 降 ~20–29 pp | **4.17** | 2.96 | 3.82 | 2.99 / 3.05 / 2.81 / 2.61 |

> [!IMPORTANT]
> **对 XM-World 的粒度定调**：过细的 L3 几何不仅令上游耗时暴增、通过率大降，反而会把下游视频模型真实感锁死（`3.95 → 2.96`）。XM-World 的理想 Condition 粒度应定位于 **「大场景 L1 粗模（精准锁定布局、透视、遮挡与运镜）+ 交互主体/关键动态体 L2 结构（刚体轮子/肢体摆动）」**；同时结合下游 DiT 消融验证最小有效几何复杂度，有望将上游生成耗时从 6–10 分钟压缩至 **1 分钟级**。

---

## 二、开源生态调研：Harness、Skill/Prompt 设计与 3D 训练数据

### 2.1 开源 Code Agent Harness 与 Skill / Prompt 设计对比

| 框架 / 项目 | 核心定位 & 引擎 | Harness 架构 | Skill 与 Prompt 设计特征 | 闭环验证机制 | 对 XM-World 的参考价值 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AA-3D (`Stirrup`)** | 跨模型 3D 评测底座 (`Three.js` / Rapier / Blender) | 统一开源轻量沙箱，单 Agent，剥离各厂 CLI 差异 | 仅给自然语言 Brief，无强绑定领域 Skill | 离线无头渲染截图自检（上限 250 轮 / 3h） | **公平评测底座**（XM-World 已采用） |
| **EdenLive (`EdenGolem`)** | 实时解耦游戏世界 (`Three.js` + LightX2V 渲染) | `Claude Code` + `EdenGolem` 技能包 | **重度状态机 Skill**：`SKILL.md` 路由 + `grimoire/` 分阶段 Prompt + `VisualFactory` 预制积木目录；强约束 4 阶段（`intake → scene → behavior → acceptance`） | `forge/` 自动门控（静态画布检查 + 真实键鼠操作回放 + 胜负/重启闭环） | 适合做「Prefab 积木拼装 vs. 纯程序化」消融对照；但积木偏置重、仅限有胜负小游戏 |
| **AgentGarten** | 代码世界 + 演化智能体 + 共享渲染器 (Cosmos3-Nano) | 确定性 Code Worlds 仿真器 + 策略进化闭环 | 用 4–10 轮交互提炼文本 **Playbooks** 指导策略，非 3D 建场景 Skill | 仿真规则精确真值 + 导出 `Depth + Normal` 供下游渲染 | 偏 Agent 策略学习与渲染蒸馏，非通用 T2C 造场景框架 |
| **Matrix-Game 4.0** | 实时可玩游戏世界模型 (轻量游戏引擎 + 1-2步 DiT) | 内置 Multimodal Coding Agent + 可执行游戏引擎 | Prompt 面向**在预置工程（古堡/埃及/赛车）上增量注册新玩法代码与动态 Caption** | 引擎硬约束碰撞/血量/输入，实时吐低模 RGB 代理（480p@60FPS） | 展示了运行时增量改玩法形态，但不支持零起步通用 T2C 造世界 |
| **MAVE** | 影视单镜头反演 3D 灰模 (`Blender`) | 三段式 Agent 管线（Metric 观测 → 建模 → 证据校验） | 围绕相机/人体尺度反演的定向结构化 Prompt | **数值证据驱动闭环**：程序化计算尺度/位置/对齐误差驱动修正 | 专攻 `V2C` 离线反演，可借鉴其量化对齐度指标 |
| **PrevisWorld** | 多粒度 3D 预演评测 (`Blender 4.5` + Harbor) | `Codex` (GPT 系) + `Claude Code` (其余) + `clay-blender-mcp` | **禁外部 Skill**；将百余行 `S0` 几何白名单与镜头合同内联进每个 `query.md` | 允许长程渲染中间帧/接触表视觉自检（timeout 10h） | **最佳实践参照**：`S0` 几何极简白名单、I2C 参考图协议与 L1/L2/L3 消融 |
| **3DCodeVerse** | 多语言 3D 代码生态 (`Three.js` / `bpy` / CAD / URDF / GLSL) | **多 Agent DAG Harness**（Planner 拆解 + 并行 Sub-agents，可挂 Claude Code / Codex） | Planner 负责组件/尺寸/拓扑拆解 Prompt，Sub-agent 分模块编码 | **三轨自动门控**：执行日志 + 3D 尺寸/碰撞/关节数值测量 + Rubric VLM 裁判 | **最高价值架构对照**（单 Agent 轻量快跑 vs. 多 Agent DAG 深度验证） |
| **XM-World** *(本项目)* | 高效通用 CWM (`Three.js` / `Blender` 双引擎) | `Stirrup`（公平评测）+ 隔离原生 CLI（能力上限探索） | 官方 `threejs-*` 技术 Skill + **极薄边界契约**（`WASD/step`、ADE20K 语义、I2C 针孔标定），零 Prefab | 确定性 JS/Blender 校验 + 1–2 轮 2×2 四通道拼图自检 | 兼顾零资产偏置、实时交互与多通道 DiT 条件对齐 |

### 2.2 开源 3D Code Agent 训练数据调研与任务适配性分析

针对「能否直接拿开源 3D Code 数据训练 XM-World 专用高效 Code Agent」，调研汇总当前最相关的 5 个公开数据集：

| 数据集 / 项目 | 规模与形态 | 覆盖语言 / 引擎 | 核心内容与验证方式 | 对 XM-World 的适配度与缺口 |
| :--- | :--- | :--- | :--- | :--- |
| **`3DCodeFactory`**<br>*(小红书 Dots Studio, HF 开源)* | **5,045 条**多轮 Agent 轨迹（SFT 扩展至 6,400+；中位 4,270 LOC，均值 >1M tok / 413 轮工具调用） | **`Blender bpy` (2,920)** + **`Three.js` 交互场景 (2,125)** | 覆盖 10 域 56 类复合场景；经多视角 VLM + 场景图 + Playwright 交互测试验证 | **中高（最贴近，需裁切改造）**：唯一大规模含 Three.js 交互与多轮工具链的数据；但轨迹极长（400+ 轮，违背 `Efficient` 目标），且缺 `step(dt, input)` 确定性契约、ADE20K 语义与 L1/L2 粒度控制。 |
| **`3DCodeVerse-2M`**<br>*(arXiv:2610.22341, CC BY-NC-SA 4.0)* | **203 万条**代码-条件对（~27 万可执行程序，ShareGPT 格式） | `bpy`、`Three.js`、`CadQuery`、`OpenSCAD`、`URDF`、`GLSL`、`OpenGL` | 4 赛道：静态物体、关节资产、场景、Shader；含执行校验与多类型 Caption | **中（仅作 3D 编程语法与几何预热）**：以静态单体/CAD/Shader 为主，缺少可漫游大场景、`WASD` 动态多智能体运动学及下游 DiT 条件通道标注。 |
| **`BlenderFORGE`**<br>*(开源框架 + 扰动合成数据)* | 数千条状态可验证编辑任务 + 沙箱 RL 环境 | `Blender bpy` | 聚焦物体摆放、形态键、光照、材质 4 类局部编辑；支持冷启动 SFT + `AgentLoop-RL` | **中低（仅适编辑子任务，范式可借鉴）**：偏已有场景局部修改而非零起步建世界；但其**沙箱确定性奖励 + AgentLoop-RL** 路线极适合 XM-World 后期提效训练。 |
| **`Sand3D`**<br>*(Sandflow, HF 开源)* | **106,094** 个 3D 物体 | 统一参数化自定义代码语言 | 聚合 Objaverse / CAD / SimReady 转为统一代码表示 | **低**：非原生 Three.js / bpy，且仅限静态单体物体。 |
| **`MAVEData-3K`**<br>*(arXiv:2611.22464)* | **3,000** 对灰模-实拍视频 | `Blender` 灰模 | 影视单镜头反演的帧对齐 Blockout 与原视频配对 | **低（偏下游渲染器 / V2C）**：适合训 V2V DiT 或视频反演，不适配交互式 Code Agent SFT。 |

> [!TIP]
> **数据构造结论**：目前**没有可直接开箱即用**的开源数据集完全满足 XM-World（高效 1–2 轮收敛 + 实时 `WASD/step` 刚体控制 + 100% ADE20K 语义 + L1/L2 粒度 + I2C 首帧锁相）。推荐采用**三段式自建方案**：① 筛选 `3DCodeFactory` / `3DCodeVerse` 的 `Three.js + bpy` 场景子集做基础空间代码 Cold-Start；② 用实测最强教师组合（`GPT-6.2 Astra + Codex` / `Gemini 4 Neon XHigh` / `Opus 5.5 + Claude Code`）在 XM-World 契约下批量合成 **1–2 轮高质短轨迹**（覆盖 T2C/I2C 与 L1/L2）做蒸馏 SFT；③ 接入无头 Chromium/Blender 确定性校验奖励（通过率、语义覆盖、位移、对齐分）做轻量化 `AgentLoop-RL`。

---

## 三、前期批量实测结果汇总与多维对比分析

**统一评测协议**：覆盖 3 个跨领域代表场景（`R3_alpine_village` 户外漫游、`D2_elevated_highway` 自动驾驶、`G1_cyberpunk_megacity` 开放世界），采用单轨迹双阶段（`oneshot` Pass@1 首稿快照 + 最多 2 轮视觉自修 `stirrup_fast`），统一录制 `720p@24fps` 六通道条件流（累计完成 **23 组模型配置 / 170 组评测卡片**）。

### 3.1 跨模型家族与 Thinking 强度对比（Three.js · 统一 Stirrup / 本地隔离）

| 排名 | 模型配置 ID | 协议 / 推理强度 | Pass@1 通过 | Stirrup 通过 | Pass@1 均时 | Stirrup 均时 | 思考 / 新增 Token | 平均网格 (三角面) | 语义类数 | 渲染 FPS | **综合分 (100)** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`gpt-6.2-astra-xhigh`** | OpenAI (`xhigh`) | **3/3** | **3/3** | 231s | 489s | 3.2k / **75k** | 601 (237k) | 14.0 | 2.1 | **91.8** |
| **2** | **`gpt-6.2-astra-high`** | OpenAI (`high`) | **3/3** | **3/3** | **168s** | **375s** | 1.7k / **68k** | 421 (**291k**) | 13.0 | 3.8 | **90.8** |
| **3** | `gemini-4-neon-xhigh` | Local (`xhigh`) | **3/3** | **3/3** | 444s | 683s | *(含输出)* / 230k | **1,586** (72k) | 16.7 | 2.9 | **90.5** |
| **4** | `gemini-4-neon-high` | Local (`high`) | **3/3** | **3/3** | 369s | 565s | *(含输出)* / 178k | 1,306 (75k) | 16.7 | 5.5 | **90.2** |
| **5** | `gpt-6.2-astra` | Anthropic (默认) | **3/3** | **3/3** | **144s** | **348s** | *(隐藏)* / 93k | 501 (185k) | 13.7 | 2.6 | **89.4** |
| **6** | `claude-opus-5-5` | Anthropic (默认自适应) | **3/3** | **3/3** | 508s | 780s | *(含输出)* / 634k | 1,272 (78k) | 14.3 | 5.2 | **87.6** |
| **7** | `gpt-6-sol-xhigh` *(2/2)* | OpenAI (`xhigh`) | **2/2** | **2/2** | **131s** | **303s** | 3.9k / **65k** | **2,179** (83k) | 12.0 | 5.7 | **86.5** |
| **8** | `qwen4-max` | Anthropic (默认 Think) | **3/3** | **3/3** | 217s | 356s | 14.6k / **66k** | 429 (55k) | 14.3 | 5.9 | **85.0** |
| **9** | `gemini-4-argon` | Anthropic (默认) | **3/3** | **3/3** | 275s | 355s | 0 / 73k | 854 (41k) | 12.0 | 6.3 | **84.8** |
| **10** | `gpt-6-astra-high` | OpenAI (`high`) | **3/3** | **3/3** | 222s | 419s | 3.6k / 211k | 391 (245k) | 15.0 | 2.0 | **84.6** |
| **11** | `gpt-6-sol` | Anthropic (默认) | **3/3** | **3/3** | **84s** | 288s | *(隐藏)* / **58k** | 2,521 (52k) | 11.0 | 2.8 | **84.5** |
| **12** | `claude-haiku-5-5-high` | Anthropic (`budget 32k`) | 2/3 | **3/3** | 531s | 788s | 49.4k / 792k | 576 (92k) | **17.3** | 5.4 | **82.6** |
| **13** | `claude-opus-5-5-high` | Anthropic (`effort high`) | 2/3 | **3/3** | 867s | 1,401s | **137.7k** / 1,074k | 1,063 (64k) | 14.0 | **8.2** | **82.5** |
| **14** | `deepseek-v4.1-flash` | Anthropic (默认 Think) | **3/3** | **3/3** | 228s | 302s | 40.0k / 160k | 451 (45k) | 13.0 | **7.4** | **81.6** |
| **15** | `claude-sonnet-5-5-high` | Anthropic (`effort high`) | 2/3 | **3/3** | 986s | 1,445s | **146.5k** / 1,072k | 887 (75k) | 16.0 | **9.9** | **80.8** |
| — | *对照：* `gemini-4-carbon-high` | Local (`high`) | 2/3 | **3/3** | 723s | 1,130s | *(含输出)* / 276k | 1,421 (93k) | **19.3** | 5.6 | *(被 Neon 支配)* |
| — | *对照：* `kimi-k3.1-pro` | Anthropic (默认 Think) | **3/3** | **3/3** | 454s | 806s | 21.2k / 98k | 327 (109k) | 14.0 | 3.6 | 稳健但偏慢 |
| — | *对照：* `qwen3.8-flash` / `deepseek-v4-pro` | Anthropic (默认 Think) | 1/3 · 0/3 | 2/3 · 1/3 | 669s · 1630s | 930s · 2073s | 49k · 45k | 314 · 529 | 13 · 12 | 3.5 · 6.5 | 可靠性不足 |

*注：Gemini 4 Carbon/Neon 跑在本地隔离 Subagent，其余均经 Mify 网关统一 Stirrup；所有模型均已扩容 `max_tokens: 65536` 消除长代码截断。*

**核心规律提炼**：
1. **模型梯队分化**：**S 级**为 `GPT-6.2 Astra (High/XHigh)` 与 `Gemini 4 Neon (High/XHigh)`（均 90+ 分、双阶段 100% 通过）；其中 `GPT-6.2 Astra` 速度更快且新增 Token 仅为 Gemini 4 的 **1/3**，而 `Gemini 4 Neon` 的手工级建筑构件细部密度最高。国产梯队中 `Qwen4-Max`（85.0 分）与 `DeepSeek-V4.1-Flash`（81.6 分、7.4 FPS）性价比突出；极致低延迟首选 `GPT-6 Sol`（`Pass@1` 仅 **83.8s**）。
2. **Thinking 强度消融规律（跨家族显著分化）**：
   - **GPT-6 系列呈单调正向缩放**：`default → high → xhigh` 仅增加 `1.7k–3.9k` 精炼 reasoning tokens，代码体量（`20.9 → 24.7 → 32.4 KB`）与视觉/语义质量稳步跃升且零失误；
   - **Gemini 4 同系内 `Neon` 全面帕累托支配 `Carbon`**：`Neon High` 比 `Carbon High` 快 **2.0×**、省 **62%** 总 Token，且 `Pass@1` 从 `2/3` 升至 `3/3`；`Neon XHigh` 仅多花 ~20% 时间即达最高几何上限；
   - **Claude 5.5 呈「中轻杯质变、超大杯饱和」**：`Haiku-high` 彻底修复 `D2` 相机歪斜且 `G1` 语义从 `13 → 23` 类；`Sonnet-high` 自动采用多文件 ES Module + 实例化令帧率翻倍（`4.5 → 9.9 FPS`）；但 `Opus 5.5` 默认自适应档（87.6 分, `780s`）已最优，强开 `effort: high` 消耗 `138k` 思考 Token 使耗时翻倍至 `1,401s` 反而边际递减。

### 3.2 不同 Harness 对比：统一 `Stirrup` vs. 原生 `Claude Code` / `Codex CLI`

在 `R3_alpine_village`（Three.js，同 Prompt/Skills/验证器、参考 PrevisWorld 四层目录与配置隔离）下固定底层模型权重进行对照：

| 模型 + Harness 组合 | Pass@1 | 终版 | 代码行数 / 体积 | 网格 / 三角面 | ADE20K 类别 | 生成耗时 | 轮数 / 修复 | 核心表现差异 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Claude Opus 5.5 + `Stirrup`** | PASS | PASS | 1,645 行 / 72.7 KB | 1,075 / 119k | 18 (100%) | 1,015s | 15 轮 / 1 修 | 溪水三角锯齿穿模路面、灌木方块化、偏暗 |
| **Claude Opus 5.5 + 原生 `Claude Code`** | **PASS** | **PASS** | **2,348 行 / 90.9 KB** | **275 / 179k** | **18 (100%)** | 1,800s *(抢救)* | 39 轮 / 3 检 16 改 | **视觉质变**：石砌基座/石阶/车辙土路、零穿模；主动用 `node --check` 预检 + PIL 裁图放大精修，但耗 ~183k 思考 Token |
| **GPT-6.2 Astra XHigh + `Stirrup`** | PASS | PASS | 91 行 *(压缩)* / 35.8 KB | 252 / 245k | 14 (100%) | 499s | 11 轮 / 2 修 | 画面优秀但 **Depth 通道存在浮空三角截断伪影** |
| **GPT-6.2 Astra XHigh + 原生 `Codex CLI`** | **PASS** | **PASS** | **722 行 / 60.2 KB** | **170 / 396k** | **14 (100%)** | **510s** *(Pass@1 468s)* | 分块 17 步 / **0 修*** | **纯 Pass@1 全面反超**：分块 `cat >>` 写出 39.6 万面 + `InstancedMesh` 满坡草叶，**四通道零伪影** |

*注：Codex 组在首次 `verify_scene` 后遇并发网关 `429` 提前退出，故为 0 修复纯 Pass@1 成绩。*

**Harness 差异根因**：① 原生 `Codex` 通过 Shell **分块追加写入**彻底消除单轮 `write_file` 代码压缩焦虑，在不增加耗时的前提下几何与通道质量全面反超；② 原生 `Claude Code` 因后训练工具链分布对齐，自发执行 `node --check` 预检与高分辨局部裁图精查，质量极高但耗时翻倍；③ **策略建议**：跨模型公平评测继续锁死 `Stirrup`，同时将「分块/模块化写入 + `node --check` 秒检 + 高清单独 `shaded_rgb.png` 反馈」3 项机制反哺进自研轻量 Harness；离线生产高质量蒸馏教师数据时优先使用原生 `Codex` / `Claude Code`。

### 3.3 Loop 闭环策略与任务模态（`T2C` vs. `Pure I2C`）对比

在 5 款多模态主力模型 × 3 场景（60 组双阶段运行，`Pure I2C` 彻底屏蔽 120 词场景文本，仅输入首帧图 + 2 条运动契约）下实测：

| I2C 排名 | 模型 (`Model ID`) | T2C 均分 | **I2C 综合分** | I2C 通过率 (`Pass@1 → Stirrup`) | 首帧对齐 `RefAlign` (`T2C → I2C P@1 → Final`) | 边缘结构相关 `EdgeCorr` (`T2C → I2C`) | 平均耗时 (`T2C → I2C`) | 新增 Token (`T2C → I2C`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`gpt-6.2-astra-high`** | 90.8 | **89.0** | **3/3 → 3/3** | `75.2 → 82.0 → 84.2` (+9.0) | `+0.136 → +0.409` | 375s → **722s** *(P@1 197s)* | 68k → 109k |
| **#2** | **`gpt-6.2-astra-xhigh`** | **91.8** | **87.9** | **3/3 → 3/3** | `76.2 → 82.7 → 87.3` (**+11.1**) | `+0.114 → +0.482` | 489s → 991s *(P@1 348s)* | 75k → 127k |
| **#3** | `gemini-4-argon` | 84.8 | **74.1** | **3/3 → 3/3** | `62.5 → 65.2 → 72.2` (+9.7) | `-0.043 → +0.120` | 355s → 1,155s *(P@1 382s)* | 73k → 152k |
| **#4** | `qwen4-max` | 85.0 | **72.4** | 2/3 → **3/3** | `73.1 → 70.1* → 68.9` (-4.2) | `+0.081 → +0.021` | 356s → 743s *(P@1 356s)* | 66k → **94k** |
| **#5** | `claude-opus-5-5` | 87.6 | **68.4** | **3/3 → 3/3** | `68.6 → 68.5 → 68.8` (+0.2) | `+0.060 → +0.100` | 780s → 2,018s *(P@1 1234s)* | 634k → 955k |
| **均值** | **5 模型平均** | — | **78.4** | **93.3% → 100%** | **`71.1 → 73.7 → 76.3`** | **`+0.070 → +0.226` (3.2×)** | **471s → 1,126s (2.39×)** | **183k → 288k (1.57×)** |

- **Loop 闭环收益与成本**：1–2 轮无头验证 + 视觉自检能将中弱模型与 I2C 的有效率兜底至 **100%**（修复语法报错、高架共面遮挡及 11/15 组 I2C 对齐偏差），但会带来 **1.5×–2.4× 耗时**与 **4×–10× 累计上下文 Token** 开销。对旗舰模型而言，**「1 轮生成 + 1 轮快检修复」**是最佳性价比甜点。
- **T2C vs. Pure I2C 结论**：`Pure I2C` 彻底打破了 T2C 的中心对称构图先验，能从单图精准反推非对称 3D 拓扑、透视消失点甚至路牌文字（`EdgeCorr` 提升 **3.2×**，代码体积反增 **+23%**，且支持向前漫游 200m+）；**`gpt-6.2-astra-high` 的单轮 `I2C Pass@1`（197s，对齐分 82.0）即超越其余所有家族多轮终版**，是「`T2I → I2C → I2V+Control DiT`」交互管线的最优前端基座。

### 3.4 不同工作环境对比：`Three.js (WebGL2)` vs. `Blender 4.5 LTS (bpy)`

在同题 `R3_alpine_village` 上，采用同一模型家族（`Gemini 4 Neon`）与相同纯程序化双阶段契约对比两种 3D 引擎：

| 引擎 × 模型档位 | Pass@1 | 最终网格 / 三角面 | ADE20K 类别 (覆盖率) | 生成耗时 (含 2 修) | 720p@24fps 六通道录制 | 实时 `WASD` 交互 | 视觉与工程特征 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Three.js · `Neon High`** | PASS | 1,355 / 102.5k | 16 (100%) | **570s** *(P@1 422s)* | SwiftShader CPU (~7.1 FPS) | **原生零依赖直跑** | 轻量单 HTML、直接暴露 `window.__WORLD__.step` 状态机，适配实时流式控制 |
| **Three.js · `Neon XHigh`** | PASS | **1,992** / 127.4k | **17** (100%) | **660s** *(P@1 478s)* | SwiftShader CPU (~4.7 FPS) | **原生零依赖直跑** | 建筑细部极密，但高 draw call 拖慢软渲染帧率（需引导 `InstancedMesh`） |
| **Blender 4.5 · `Neon Medium`** | PASS | 380 / 81.7k | 15 (100%) | ~614s | **M5 Metal 96.4s** *(600 帧)* | 需导 `scene.glb` + 桥接页 | 单次构建 1.5s / 4 通道预览 4.3s；离线渲染快、光影好 |
| **Blender 4.5 · `Neon XHigh`** | PASS | 347 / **178.2k** | 16 (100%) | ~915s *(P@1 ~428s)* | **M5 Metal 91.5s** *(600 帧)* | 需导 `scene.glb` + 折平材质 | 原生 3D Voronoi/Wave 程序化材质细腻；但导出 glTF 时程序化节点需自动折平防发白 |

**核心结论**：**3D 世界质量的主要瓶颈在于 LLM 的空间规划与几何编码能力，而非 Three.js vs. Blender 软件本身**——同档位模型在两种环境下产出的拓扑复杂度与 ADE20K 语义完整度高度接近。选型策略：**实时交互与端到端流式 CWM 闭环坚持以 `Three.js` 为主力**（原生状态机、零重型桌面依赖、低延迟交互）；`Blender` 可作为**离线高质量影视预演 / L1-L3 离线数据合成**的补充引擎。

---

## 四、核心结论与下一步行动建议

1. **锁定双模前端基座**：在线极速交互推荐 **`T2I (~3s) → GPT-6.2 Astra High (I2C Pass@1, ~197s)`**（或 T2C 极速档 `GPT-6 Sol / Astra-High`）；离线高质量教师轨迹采集推荐 **`GPT-6.2 Astra XHigh + Codex CLI`** 与 **`Gemini 4 Neon XHigh`**。
2. **启动 L1/L2 代理粒度消融（衔接 Stage 3 DiT）**：借鉴 PrevisWorld `S0` 白名单，新增「极简 L1+L2 粗模契约」，与当前 L3 精细场景的 6 通道视频包同步送入下游 DiT 对比真实感与一致性——验证「降模提速 5× 且反提 DiT 真实感」的 Efficient CWM 核心假设。
3. **升级自研轻量 Harness**：保持 `Stirrup` 作为跨模型公平评测基线，并将原生 CLI 验证有效的三项机制（**分块/模块化写代码、`node --check` 预检、高清单独 `shaded_rgb.png` 视觉反馈**）集成进 `xm_world.py`。
4. **启动专用 Code Agent 数据构造**：以 `3DCodeFactory` / `3DCodeVerse` 的 `Three.js` 场景子集做语法预热，主干数据通过自研契约蒸馏前沿教师的 **1–2 轮短链路轨迹**，并结合无头沙箱确定性指标做 `AgentLoop-RL`。
