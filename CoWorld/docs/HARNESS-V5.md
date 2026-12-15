# CoWorld V5：通用分层多模态双引擎 Harness 方案（定稿）

> **通用性铁律**：遵循仓库根 [AGENTS.md](../../AGENTS.md) 约束——严禁在核心规划、建模、白模校验、巡检、动态取证与对照框架中写死单道题目或单一场景/建筑风格假设。

---

## 一、五层核心架构（L0–L4）

```text
┌─────────────────────────────────────────────────────┐
│                User Prompt                          │
└───────────────────────┬─────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────┐
│ L0  Director · 全局决策层                            │
│ Intent / ScenePlan / BackendChoice / StyleBible V0→1│
└───────────────────────┬─────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────┐
│ L1  World IR · 世界表示层（唯一结构真源）              │
│ Region / PrototypeFamily / Prototype / Instance     │
│ Solid / Void / SpatialRelation / Terrain / Motion   │
│ Materials / CameraGraph / Acceptance / Provenance   │
└───────────────────────┬─────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────┐
│ L2  Agent System · 生成与自适应优化层                 │
│ RecursivePlanner / Builder / Reviewer / Coordinator │
│ Qwen-Image-Edit / ReferenceValidator / WorldModel   │
│ QualityMap / Two-Stage Priority Scheduler           │
└───────────────────────┬─────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────┐
│ L3  Scene Backend · 对称引擎执行层                    │
│    Three.js Adapter          Blender Adapter        │
│    JavaScript / WebGL        Python / bpy           │
└───────────────────────┬─────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────┐
│ L4  Evidence & Evaluation · 证据与独立评价层          │
│ Gates / Masks / Repetition / A/B / GlobalBest       │
│ TemporalEvidence / TokenLedger / IndependentJudge   │
└─────────────────────────────────────────────────────┘
```

---

## 二、完整生成与优化流程（Stage 0 – Stage 7）

```text
Stage 0  Intent 原文锚定 + BackendChoice (Three.js vs 原生 Blender Python)
            │
Stage 1  ScenePlan + StyleBible V0（初版风格规范，防粗模阶段风格分裂）
            ├── 自适应递归空间分解 (L0→L1→L2→按需L3, 工程护栏 max_depth=3)
            ├── 三级原型结构: PrototypeFamily → Prototype (A/B/C) → Instance (+ VariationSpec)
            ├── 一阶段初始 Hero 选择（语义重要性 + 实例覆盖 + 空间位置；动态数量，永不降级动态原型）
            └── Solid / Void + SpatialRelation 白模验证 (Level 1 AABB → Level 2 OBB → Level 3 组合+关系豁免)
            │
Stage 2  全局粗模建模与组装
            ├── parametric 家族 → 对称后端 compile_parametric() 确定性编译多风格模块 + 重复度诊断
            ├── hero_code / motion_code 原型 → 初版手写代码（守白模边界）
            └── assemble() + 工程门禁 + 多视角渲染 + instance_mask 导出
            │
Stage 3  Qwen 全局风格锚定 + 初始 QualityMap
            ├── 渲染初版 3D 粗模主视角 → Qwen-Image-Edit 生成 style_anchor.png
            ├── ReferenceValidator 准入审查（不伪造深度/掩码，缺失证据标 unverified）
            ├── 锁版 StyleBible V1
            └── 生成初始 QualityMap + 二阶段 Hero 优先级重算（允许后排等薄弱对象动态升级为 Hero）
            │
Stage 4  Hero / Motion 原型多视角精修
            ├── 输入: 当前源码 + 白模约束 + StyleBible V1 + 邻居信息 + 真实正/背/侧/顶四视角 + Qwen 目标图
            ├── ReferenceValidator 五级准入 (Geometry+Appearance / Appearance / Material / Lighting / Rejected)
            └── Level 4 真实网格/BVH复验 + 真实 3D 双盲 A/B → 更新 QualityMap
            │
Stage 5  QualityMap 驱动的自适应区域优化
            ├── 证据不足 (unverified) → 先零 Token 补拍多视角，确认缺陷后再精修
            ├── 按收益排序选择薄弱区域/原型 → 真实场景上下文 Qwen Render-to-Edit → 受限精修 → 真实 3D A/B
            └── 满足四种停止条件之一退出（target_reached / converged / evidence_exhausted / repair_exhausted）
            │
Stage 5.5 跨区域协调（Boundary Contract）
            └── 仅向 WorldIR.spatial_relations 显式声明跨区关系的相邻区对授予临时联合编辑权限
                → 联合空间检查 → 修复接缝/连贯性 → 双区与整场复验
            │
Stage 6  L0 整场最终优化、通用动态取证、Global Best 与原生交付 (Three.js / 原生 .blend)
            │
Stage 7  隔离外层独立盲评（强制执行，绝不回传修复或混入 Qwen/内部图）+ Experiment Report
```

---

## 三、核心契约与 10 项关键设计

### 1. 统一 `WorldIR` 与后端产物边界（`world/ir.py`）
- **IR 管理**：`Intent`、`ScenePlan`、`CoordinateSystem`、`Terrain`、`Environment`、`StyleBible`、`Regions`、`PrototypeFamilies`、`Prototypes`（语义、接口契约、`source_ref`、`source_sha256`）、`Instances`（含 `transform`、`solid/void`、`support`、`material_variant`、`variation`、`editable`）、`Materials`、`SpatialRelations`、`MotionGraph`、`CameraGraph`、`AcceptanceCriteria`、`Provenance`。
- **后端管理**：Hero / Motion 的原生 Three.js JavaScript 或 Blender Python (`bpy`) 源码属于后端原生产物，IR 仅保存其语义、空间约束、接口、源码路径引用与内容哈希，避免 IR 退化为文件路径表。

### 2. `SpatialRelation` 合法豁免与四级几何校验（`world/spatial.py`, `world/massing.py`）
- 9 类通用空间关系：`supported_by`、`attached_to`、`embedded_in`、`contained_in`、`crosses`、`floats_on`、`adjacent_to`、`passes_through`、`clearance_from`。
- 支持显式参数（如 `floats_on` 的 `allowed_immersion_m: [0.1, 0.35]`、`crosses` 的 `allowed_regions`、`clearance_from` 的 `min_clearance_m`），避免将船入水、树扎根、门窗嵌墙、地基入土、桥跨多区、椅入桌下误判为非法穿模。
- **四级验证**：Level 1（AABB 快速筛选）→ Level 2（OBB 旋转包围盒）→ Level 3（组合 Solid/Void + `SpatialRelation` 规则）→ Level 4（精模生成后由后端引擎原生网格/射线/BVH 复验）。

### 3. 三级原型结构与确定性重复度诊断（`world/prototype.py`）
- `PrototypeFamily → Prototype (A/B/C) → Instance`，每个实例支持 7 维 `InstanceVariation`（几何尺度/楼层、屋顶形态、立面开窗、材质色板、风化磨损、构件装饰、室内暗示）与确定性种子。
- `diagnose_repetition()` 纯确定性检查相邻同类实例的轮廓、屋顶、材质与开窗相似度，零 Token 发现“复制粘贴感”并写入 `QualityMap`。

### 4. 两阶段 Hero 优先级与动态升级（`optimization/priority.py`）
- **阶段 1（规划阶段，尚无渲染）**：基于 `语义/需求重要性 + 原型实例覆盖 + 空间位置 + 动态标记` 选择初始 Hero，数量随场景复杂度动态决定，永不因配额降级 `motion_code`。
- **阶段 2（粗模渲染后）**：结合真实像素覆盖与巡检缺陷重算：
  `Priority = 0.25*req + 0.20*visual_defect + 0.15*multiview_vis + 0.15*instance_coverage + 0.15*spatial_undercoverage + 0.10*motion_importance`
  允许后排建筑等低覆盖薄弱对象在发现质量缺陷后动态升级为 Hero。

### 5. 诚实的 `ReferenceValidator`（M2，`guidance/reference_validator.py`）
- **严禁伪造几何证据**：Qwen-Image-Edit 输出通常仅为 RGB 图，无可靠深度/实例掩码时必须明确标记为 `unverified`，仅在具备可靠几何证据时验证深度与轮廓一致性。
- 默认语义：**Qwen 指导外观、材质与细节；白模始终拥有结构约束最高优先级**。
- 五级准入：`Geometry + Appearance` / `Appearance Only` / `Material Only` / `Lighting Only` / `Rejected`（自动回退 Code-only），完整归档 `source.png / target.png / instance_mask.png / depth.png / prompt.json / validation.json / admission.json`。

### 6. 多视角 Hero 精修输入 & 7. 两阶段 `StyleBible`（`world/style.py`）
- Hero 精修默认输入：`当前源码 + 白模约束 + StyleBible V1 + 邻居信息 + 真实正/背/侧/顶四视角 + Qwen 目标图`。
- `StyleBible` 包含 10 项规范（建筑语系、几何词汇、材质谱、色板、光照、天气、细节密度、做旧风化、植被、禁用特征），阶段 1 出 `V0`，阶段 3 经准入锚点图锁版为 `V1`。

### 8. 阶段 5.5 跨区域协调 & 9. 持续 `QualityMap`（`optimization/quality_map.py`）
- `QualityMap` 严格区分 **`unverified` 与低分**；证据不足的对象先零 Token 补拍再判断缺陷。
- **四种显式停止原因**（防止无限循环，且非达标停止绝不自动判通过，必须保留未解决问题清单）：
  - `target_reached`：关键维度达标且无未解决硬问题；
  - `converged`：连续两轮有效增益低于阈值；
  - `evidence_exhausted`：补拍达到上限仍无法获得新证据；
  - `repair_exhausted`：同一缺陷反复修复失败。

### 10. 双引擎公平性分轨
- 官方 3DCodeVerse Harness 对照：严格锁定 **Three.js vs Three.js**；
- 多后端通用性验证：Three.js + 原生 Blender Python 分别独立报告；
- 写实离线渲染轨道：Blender 对标同级别离线渲染基线。

---

## 四、Token-Only 记账协议（彻底取消调用次数预算）

V5 默认启用 `budgets.mode = "track_only"`：
- **取消**：模型调用次数上限、Token 消耗上限、终评调用次数预留、固定 Hero 数量上限（独立终评强制执行）。
- **保留**：递归最大深度（`max_depth=3`）、同类错误防死循环重试上限、质量收敛停止条件，以及历史 V3/V4 冻结实验的向后兼容。
- **统一账本导出**（保留 `ledger.sqlite`，自动导出同目录 `usage_ledger.jsonl` 与 `usage_summary.json`）：
  - 每次调用记录：`role`（`coworld` / `native` / `independent_judge`）、`stage`、`target_id`、`model`、`effort`、`input_tokens`、`cached_input_tokens`、`output_tokens`、`reasoning_tokens`、`total_tokens`、`elapsed_s`、`status`。
  - 记账硬规则：
    1. `total_tokens = input_tokens + output_tokens`（`cached_input_tokens` 与 `reasoning_tokens` 为子集，严禁重复计入）；
    2. 中断恢复、缓存复用按唯一调用 `key` 幂等更新，严禁重复记账；
    3. 缺失用量显式标记为 `"unknown"`，禁止伪造记为 `0`；
    4. CoWorld、Native、独立评委统一记录并按角色分别汇总。

---

## 五、消融实验设计（首批四组，不预设胜负）

| 组别 | 系统配置 | 核心验证目标 |
|---|---|---|
| **A** | 3DCodeVerse Native（重新冻结独立生成） | 原生基线（历史 0.8430 仅保留作诊断参考） |
| **C** | V5 纯代码（递归规划 + Solid/Void + SpatialRelation + 三级原型） | 结构化规划与原型复用机制收益 |
| **E** | C + 全局风格锚定 + Hero Render-to-Edit | 多模态上下文视觉引导收益 |
| **G** | 完整 V5（E + 区域优化 + QualityMap + 阶段 5.5 跨区协调） | 质量闭环与跨区协调收益 |

> 实验原则：不预设 `G > E > C > A` 必然成立，如实记录每一组得分、12 项必选通过率、前后排质量差、可达区域完整率、建筑重复度、几何冲突率、动态通过率、Qwen 准入率、参考修改成功率、候选保留率及完整 Token / GPU / 墙钟耗时，允许发现无收益或负收益机制。

---

## 六、分阶段实施里程碑（M1 – M5）

| 里程碑 | 状态 | 核心内容 |
|---|---|---|
| **M1** | ✅ 已完成 (`726db4e`) | `WorldIR` 基础 + 递归规划 + Solid/Void 白模 + 清理 6 处单题特化 |
| **M1.5** | ✅ 已完成 (`c09b1d6`) | 彻底解除隐含次数预算 & Token-Only 全明细记账 + `SpatialRelation` + `PrototypeFamily` 与重复度诊断 + `StyleBible V0/V1` + `QualityMap` 与两阶段 `Priority` |
| **M2** | ✅ 已完成 (`c271033`) | `Qwen-Image-Edit` 常驻服务 + 诚实 `ReferenceValidator` + 多模态参考归档 + `WorldModelGuide` 扩展接口 |
| **M3** | ✅ 已完成 (`2b927a3`) | Three.js / 原生 Blender Python 对称 6 接口后端 + 实例掩码与多视角巡检 + Hero / Region / Boundary 精修 |
| **M4** | ✅ 已完成 | 完整流水线与自动恢复 + 双后端跨场景端到端离线回归 |
| **M5** | 🔄 待实测 | 小米服务器实测与 A / C / E / G 客观消融实验 |
