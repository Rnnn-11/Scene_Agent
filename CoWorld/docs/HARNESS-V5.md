# CoWorld V5：通用自适应递归多模态双引擎 Harness 方案

> 设计原则：遵循仓库根 [AGENTS.md](../../AGENTS.md) 的通用 Harness 约束——严禁在核心规划、建模、白模校验、巡检、动态取证与对照框架中写死单道题目或单一建筑风格假设。

---

## 一、总体架构（引擎无关 IR + 8 阶段闭环）

```text
User Prompt
   │
   ▼ [Stage 0] Intent 原文锚定 + 双引擎自动路由 (Three.js vs 原生 Blender Python)
   │
   ▼ [Stage 1] Top-Down 自适应递归规划 (L0→L1→L2→按需L3, max_depth=3) + 边拆边验 Solid/Void 白模
   │           ├── 三类制作模式: parametric / hero_code / motion_code
   │           ├── 重复对象强制聚类: Prototype + Instances，且受 max_hero_prototypes 预算硬上限
   │           └── 4 条通用几何规则: ①父子包含 ②实心不穿模 ③Solid禁止侵入Void净空 ④贴合支撑面/地形高度场
   │
   ▼ [Stage 2] 初版整场粗模组装（方案 B 第 1 步 LLM）
   │           ├── parametric 原型 → 对称接口 compile_parametric() 确定性编译多风格模块
   │           ├── hero_code / motion_code 原型 → 各 1 次 LLM 手写初版粗模代码（守白模边界）
   │           └── assemble() + validate_gates() → 得到带全局光与邻居上下文的可渲染 3D 粗模世界
   │
   ▼ [Stage 3] Top-Down 全局风格锚定（常驻 Qwen-Image-Edit Daemon #1 + StyleBible 抽取）
   │           ├── 渲染初版 3D 粗模主视角 → 生成 style_anchor.png
   │           ├── 抽取结构化 StyleBible（主色板、光照色温方向、材质语系、写实度）
   │           └── [预留扩展位] WorldModelGuide（后续插拔 6-DoF 世界模型跨视角探索 / 动态先验 / DA3）
   │
   ▼ [Stage 4] Bottom-Up Hero / Motion 原型精修（方案 B 第 2 步 LLM）
   │           └── 对每个 Hero 原型: 带邻居上下文拍粗模近景 → Qwen-Image-Edit(4槽位提示词)
   │               → LLM 照图精修独立模块 → 三道闸门验收(白模结构锁 / 防扩散 / 真实3D双盲A/B)
   │
   ▼ [Stage 5] Bottom-Up L1 区域/房间合成与逐区 Render-to-Edit 精修
   │           └── 全场像素掩码巡检(室外外拍/室内环拍) → 最弱区优先: 真实渲染 → Qwen-Image-Edit
   │               → 区域受限精修 → 三道闸门验收(防扩散 / 工程门禁 / 真实3D双盲A/B + 整场不退步)
   │
   ▼ [Stage 6] L0 整场终装、通用动态取证与引擎原生交付 (Three.js 包或原生 .blend/.mp4)
   │
   ▼ [Stage 7] 隔离外层独立盲评（强制预留 1 次调用，绝不回传修复或混入 Qwen/内部图）
```

---

## 二、核心契约

### 1. 引擎无关统一中间表示（`src/coworld/world/ir.py`）
- **`TerrainProfile`**：通用地面高程基准（`flat` / `slope` / `terrace` / `valley` / `zone_levels`），提供确定性 `elevation(x, z, region=None)`，消除平地假设与底座错位。
- **`Volume`**：每个空间占位体显式标注 `kind: Literal['solid', 'void']`（旋转 OBB：`base`, `size`, `yaw`）与语义用途 `role`（如 `structure` / `walkway` / `doorway` / `portal` / `channel` / `interior_clear` / `camera_path`）。
- **`Prototype` & `Instance`**：
  - `Prototype` 标注 `authoring_mode: Literal['parametric', 'hero_code', 'motion_code']`、多风格原语参数（屋顶形态、立面材质、构件类型）与可观测检查项；
  - `Instance` 记录精确世界位姿 `(x, y, z, yaw, scale)` 与所属节点/区域，所有重复实例共享原型代码并分别参与白模几何校验。
- **`RecursiveNode`**：支持 L0–L3（`max_depth = 3`）非均匀自适应展开；满足任一停止准则（单一语义职责、已归为参数化原型、复杂度达标、或 `ledger` 剩余调用触及预留线）即停止细分。
- **`BackendChoice`**：由 `Intent` 确定性/结构化路由 `threejs` 或 `blender`（原生 `bpy` Python），支持 CLI `--backend` 与冻结协议显式覆写。

### 2. Solid / Void 通用白模 4 条数学规则（`src/coworld/world/massing.py`）
1. **父子包含（`outside_parent` / `outside_region`）**：子节点所有 `solid` 旋转后四角须在父节点/区域包围盒内；
2. **实心不穿模（`overlapping_solids`）**：任意两个独立 `solid` 体块 3D 不相交（允许合法贴合/共墙，容差 `1 mm`）；
3. **净空不可侵犯（`void_intrusion`）**：任意 `solid` 不得侵入任何 `void` 净空体（自然统一解决街道净高、室内门洞、桥拱通道、动体航道与相机 0.35 m 安全通道，零场景特判）；
4. **支撑贴地（`unsupported_base`）**：非悬空对象的底座 `y` 须落在对应 `support_y` 或 `terrain.elevation(x, z)` 容差内。

### 3. 多模态视觉引导与三道安全闸门
- **当前图像后端**：常驻 `/dev/shm/Qwen-Image-Edit` Daemon（单次 25s 加载复用全场；接口同时兼容未来多图版 `Qwen-Image-Edit-2511` / `FLUX.2-klein-9B`）；
- **一致性双组合拳**：全局 `StyleBible` 风格卡 + 全部近景/区域图均在带全局光照与邻居上下文的真实 3D 粗模场景中拍摄；
- **4 槽位通用提示词**：①保构图编辑指令 → ②`StyleBible` 风格与光影锚定 → ③当前画幅可见目标 `brief` → ④当前对象/区域精修重点；
- **三道安全闸门**：
  1. **结构归白模，细节归 Qwen**（禁止照图破坏白模坐标、外包尺寸与 `void` 净空）；
  2. **防扩散核查**（注册表禁止改动未授权邻近对象或共享环境）；
  3. **真实 3D 双盲定胜负**（A/B 盲比与整场复评仅看真实 3D 渲染图，绝不传入 Qwen 图像）。
- **预留世界模型扩展位（`WorldModelGuide`）**：
  - 方案 1：`style_anchor.png` + 6-DoF 探索轨迹 → 跨视角一致探索帧；
  - 方案 2：动态/物理先验 Rollout → 指导 `motion_code` 与 Shader/粒子特效；
  - 方案 3：探索帧 + `DA3` 深度估计 → 自动反哺复杂自然地形 `TerrainProfile`；
  - 方案 4：反事实物理一致性内部诊断。

### 4. 对称双后端 6 接口（`src/coworld/backends/`）
`ThreeJSBackend` 与 `BlenderNativeBackend` 实现完全对称的 6 个方法：`render_proxy`、`compile_parametric`、`assemble`、`validate_gates`、`capture_views_and_masks`、`export_deliverable`，让递归规划、白模校验、视觉引导、像素掩码巡检（含 `interior=True` 室内环拍）、A/B 盲评与账本在两个引擎上 100% 复用。

---

## 三、分阶段实施里程碑

| 里程碑 | 范围 | 验收标准 |
|---|---|---|
| **M1** | 统一引擎无关 IR (`world/ir.py`) + `Solid/Void` & 地形白模校验 (`world/massing.py`) + 自适应递归规划器 (`world/recursive_plan.py`) + 清理 6 处单题特化（保持历史 `canal-v2` 兼容） | 新增 M1 全套单测（室内门洞、拱洞穿行、坡地贴地、预算停拆、任意题目对照）+ 原有 142 项离线测试全过 |
| **M2** | 常驻 `Qwen-Image-Edit` Daemon (`runtime/image/qwen_daemon.py`) + `StyleBible` & 三级视觉引导 (`world/visual_guide.py`) + `WorldModelGuide` 扩展接口 | Mock 端到端闭环单测 + 小米 80GB 实测常驻 Daemon 连续多张编辑耗时与显存 |
| **M3** | 双后端 6 接口 (`backends/{base,threejs,blender}.py`) + 多风格参数化原语 + `interior=True` 室内环拍巡检 | 真实离线跑通 3 类异构场景（室外街区 Three.js + 室内原生 Blender + 庭园/坡地场景） |
| **M4** | `coworld generate --v5` 端到端集成 + 通用多场景配对对照实验 | 全量回归 100% 通过 + 小米服务器真实跨场景对照 |
