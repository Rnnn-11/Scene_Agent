# XM-World 本地同构盲测报告：Gemini 4 Carbon (High) vs. Neon (High) vs. Neon (XHigh)

> [!NOTE]
> **实验公平性控制**：三组测试全部使用完全一致的隔离盲测子 Agent（`xm-bench-runner`）、逐字一致的纯意图 Prompt（仅输出目录不同）、严禁访问任何历史样例或参考目录，并在首稿写完后立即冻结 `index_pass1.html` 作为真实 `Pass@1` 基线，随后限定最多 2 轮快速校验（`--validate-only`）+ 看图自修。耗时的 `720p@24fps` 六路多通道视频全部由主进程统一录制；所有耗时、轮数与 Token 均直接提取自各自 `transcript.jsonl` 并核验每一步均严格运行在目标模型档位上。

---

## 一、 核心结论：速度–质量帕累托前沿已非常清晰

1. **综合画质与几何上限之王：`Gemini 4 Neon (XHigh)`**
   - **三组中最高视觉与空间精雕上限**：平均 **`1,586` meshes**（`R3` 高达 `1,992` meshes，含花箱阳台、木桥石墩灯笼与扎实石阶基础；`D2` 亲手写出参数化曲面的金属汽车引擎盖 + 中英双语高速绿牌；`G1` 写出拱形钢桁架跨街天桥 + 街边霓虹餐台高脚凳），且 **`Pass@1` 达成 `3/3 (100%)`**。
   - **空间几何直觉最稳**：三组中**唯一在 `D2` 首稿就直接规避了「高架箱梁顶面遮挡路面语义」Bug 的档位**——两轮自修全程没有修崩溃或遮挡，而是全部投入到构图、曲面引擎盖和标牌纵横比精雕。
   - **仍比 `Carbon (High)` 快 `1.65×`**：`Pass@1` 均值 `444.0s`（vs `Carbon High` `722.7s`），完整自修均值 `683.3s`（vs `Carbon High` `1,130.0s`），仅比 `Neon (High)` 慢 ~`20%`。
2. **极致性价比与效率之王：`Gemini 4 Neon (High)`**
   - **全场最快、最省 Token**：`Pass@1` 仅 **`369.3s`（6.2 分钟）** 且 **`3/3 (100%)` 一次通过**；完整自修仅 **`565.3s`（9.4 分钟，快 `Carbon High` `2.00×`）**、仅需 **`9.7` 轮 / `1.0` 次自修**、总上下文 Token 仅 `820k`（比 `Carbon High` 省 **`62.2%`**，比 `Neon XHigh` 省 **`45.0%`**）。
   - **对 `Efficient XM-World` 的定位意义**：画质已经极高（尤其 `R3` 黄金晨光、`D2` 清晰路牌与 `G1` 高辨识度飞车），而且单个场景仅 `1,306` meshes，在 CPU SwiftShader 下渲染更流畅，非常适合作为**实时交互/低成本批量产线默认引擎**。
3. **`Gemini 4 Carbon (High)` 的表现定位**：
   - 在 `R3` 地形三角面密度（`186k` 面）和 `G1` 语义细分粒度（`23` 类 ADE20K）上依然很有优势，但在代码世界生成场景下，**思考与重读文件耗时显著偏长（均值 `18.8 分钟`、`2.17M` 累计 Token）**，且 `D2` 首稿出现 `THREE.RoundedBoxGeometry` 命名空间报错导致 `Pass@1` 仅 `2/3`。综合速度、稳定性与视觉完成度，**`Neon (XHigh)` 与 `Neon (High)` 分别在“最高质量档”和“最高效率档”形成了对 `Carbon (High)` 的全面帕累托支配**。

---

## 二、 三组量化指标全面对比

### 1. 模型维度汇总（3 场景均值：`R3` + `D2` + `G1`）

| 模型 | 模式 | 有效通过 | 平均纯生成耗时 | 平均规划轮数 | 平均输出+思考 Tokens | 平均累计总 Tokens (含 Cache) | 平均代码行数 | 平均 Meshes / 三角面 | 平均语义类数 (覆盖率) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemini-4-carbon-high`** | `oneshot` | 2/3 | 722.7s (12.0m) | 2.3 | 57,060 | 131,403 | 2,303 | 1,572 / 108.8k | 22.0 (100%) |
| **`gemini-4-neon-high`** | `oneshot` | **3/3** | **369.3s (6.2m)** | 2.3 | **44,991** | **103,642** | 2,193 | 1,296 / 72.5k | 16.7 (100%) |
| **`gemini-4-neon-xhigh`** | `oneshot` | **3/3** | 444.0s (7.4m) | 3.0 | 56,988 | 178,407 | **2,519** | **1,576** / 70.5k | 16.7 (100%) |
| **`gemini-4-carbon-high`** | `stirrup_fast` | **3/3** | 1,130.0s (18.8m) | 16.7 | 75,377 | 2,170,462 | 2,303 | 1,421 / **93.2k** | **19.3** (100%) |
| **`gemini-4-neon-high`** | `stirrup_fast` | **3/3** | **565.3s (9.4m)** | **9.7** | **56,445** | **820,571** | 2,201 | 1,306 / 74.5k | 16.7 (100%) |
| **`gemini-4-neon-xhigh`** | `stirrup_fast` | **3/3** | 683.3s (11.4m) | 13.3 | 77,415 | 1,492,966 | **2,558** | **1,586** / 71.5k | 16.7 (100%) |

### 2. 分场景详细拆解

| 场景 (领域) | 模型 | Pass@1 结果 | Pass@1 耗时 / Output Tok | 终稿耗时 / Output Tok | 规划轮数 (自修次) | 代码行数 | Meshes / 三角面 | 1s 位移 | 独立验证 FPS | ADE20K 类数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R3_alpine_village`**<br>(通用漫游) | `carbon-high` | PASS | 833s / 64,766 | 1188s / 81,793 | 15 (1) | 2,609 | 1,485 / 186,468 | 2.00m | 6.6 | 21 |
| **`R3_alpine_village`**<br>(通用漫游) | `neon-high` | PASS | **422s / 53,667** | **570s / 64,036** | **10 (1)** | 2,408 | 1,355 / 102,465 | 2.01m | **7.1** | 16 |
| **`R3_alpine_village`**<br>(通用漫游) | `neon-xhigh` | PASS | 478s / 62,103 | 660s / 76,296 | 12 (1) | 2,602 | **1,992** / 127,376 | 2.01m | 4.7 | 17 |
| **`D2_elevated_highway`**<br>(自动驾驶) | `carbon-high` | FAIL | 731s / 54,166 | 1089s / 69,224 | 16 (2) | 2,157 | 1,106 / 49,632 | 15.00m | **11.5** | 14 |
| **`D2_elevated_highway`**<br>(自动驾驶) | `neon-high` | **PASS** | **372s / 43,235** | **674s / 58,258** | **9 (1)** | 2,185 | **1,185** / 66,314 | 15.00m | 7.6 | 14 |
| **`D2_elevated_highway`**<br>(自动驾驶) | `neon-xhigh` | **PASS (零共面 Bug)** | 472s / 58,845 | 788s / 88,326 | 15 (2) | 2,489 | 1,041 / 44,430 | 15.00m | 6.6 | 14 |
| **`G1_cyberpunk_megacity`**<br>(开放游戏) | `carbon-high` | PASS | 604s / 52,247 | 1113s / 75,115 | 19 (2) | 2,143 | 1,672 / 43,520 | 3.20m | 6.5 | 23 |
| **`G1_cyberpunk_megacity`**<br>(开放游戏) | `neon-high` | PASS | **314s / 38,072** | **452s / 47,042** | **10 (1)** | 2,009 | 1,378 / 54,790 | 3.15m | **9.6** | 20 |
| **`G1_cyberpunk_megacity`**<br>(开放游戏) | `neon-xhigh` | PASS | 382s / 50,015 | 602s / 67,622 | 13 (2) | 2,583 | **1,725** / 42,734 | 3.17m | 6.0 | 19 |

---

## 三、 三组四通道条件渲染视觉横评（左右滑动对比）

### 1. `R3_alpine_village` — 山地木屋村落与溪谷坡道（通用漫游）
- **Carbon High**：远景雪山最宏大（`186k` 面），语义最细（21 类），道路视野开阔；
- **Neon High**：黄金晨光侧逆光与木栅栏/柴堆前景质感非常讨喜，速度快 `2.1×`；
- **Neon XHigh**：建筑细部密度全场最高（`1,992` meshes，阳台花箱、百叶窗、石墩桥灯、实心石阶基础与满屏密集针叶林），视觉细节最接近手工低模资产。

````carousel
![Carbon (High) — R3 Alpine Village (1,485 meshes, 186k tris, 21 classes, 1188s)](assets/carbon_high_R3.png)
<!-- slide -->
![Neon (High) — R3 Alpine Village (1,355 meshes, 102k tris, 16 classes, 570s)](assets/neon_high_R3.png)
<!-- slide -->
![Neon (XHigh) — R3 Alpine Village (1,992 meshes, 127k tris, 17 classes, 660s)](assets/neon_xhigh_R3.png)
````

### 2. `D2_elevated_highway` — 多车道城市高架高速（自动驾驶）
- **Carbon High**：首稿因 `THREE.RoundedBoxGeometry` 报错，2 轮自修后三车道车流与双排鹅颈灯完整干净；
- **Neon High**：Pass@1 一次跑通，绿底高速牌清晰度高，1 轮自修彻底消除箱梁共面问题；
- **Neon XHigh（本组最佳）**：Pass@1 即零共面瑕疵；终稿用参数化 `BufferGeometry` 雕出了**带真实曲面法线的流线型汽车引擎盖**、**中英双语高速绿牌**与对称双侧弧形路灯，三通道（RGB/Normal/Semantic）观感明显领先。

````carousel
![Carbon (High) — D2 Elevated Highway (1,106 meshes, 50k tris, 14 classes, 1089s)](assets/carbon_high_D2.png)
<!-- slide -->
![Neon (High) — D2 Elevated Highway (1,185 meshes, 66k tris, 14 classes, 674s)](assets/neon_high_D2.png)
<!-- slide -->
![Neon (XHigh) — D2 Elevated Highway (1,041 meshes, 44k tris, 14 classes, 788s)](assets/neon_xhigh_D2.png)
````

### 3. `G1_cyberpunk_megacity` — 赛博朋克多层立体街区（开放游戏）
- **Carbon High**：23 类语义最细，湿润沥青霓虹倒影极强，3 架飞车层次清晰；
- **Neon High**：仅 `452s` 交付红绿灯龙门架 + 多层天桥 + 高辨识度双飞车，且渲染最快（`9.6` FPS）；
- **Neon XHigh（构图与结构最惊艳）**：独创**拱形钢桁架跨街天桥** + 街边开放式霓虹餐台与高脚凳 + 天桥拱顶正上方双飞车穿行，`Shaded RGB`、`Normal`、`Depth` 与 `ADE20K Semantic` 构图极具赛博电影感。

````carousel
![Carbon (High) — G1 Cyberpunk Megacity (1,672 meshes, 44k tris, 23 classes, 1113s)](assets/carbon_high_G1.png)
<!-- slide -->
![Neon (High) — G1 Cyberpunk Megacity (1,378 meshes, 55k tris, 20 classes, 452s)](assets/neon_high_G1.png)
<!-- slide -->
![Neon (XHigh) — G1 Cyberpunk Megacity (1,725 meshes, 43k tris, 19 classes, 602s)](assets/neon_xhigh_G1.png)
````

---

## 四、 对 `XM-World` Stage 2 / 3 / 4 的四大工程发现

1. **后端 DiT 条件粒度实验绝佳样本已齐备**：目前工作区已落盘 **17 组 `720p@24fps` 六路多通道视频包**（[gallery.html](file:///Users/kj/Documents/Codex/Xiaomi-World/outputs/gallery.html) / [leaderboard_report.md](file:///Users/kj/Documents/Codex/Xiaomi-World/outputs/leaderboard_report.md)），覆盖 `1,041 ~ 1,992` meshes 的连续复杂度梯度，可直接喂给你的 DiT 验证“高面数精雕（`Neon XHigh`） vs. 轻量高效（`Neon High`）”在最终神经渲染画面上的边际收益。
2. **Draw Call 与实时帧率权衡**：`Neon XHigh` 在 `R3` 堆出 `1,992` 个独立 Mesh 后，CPU SwiftShader 帧率从 `7.1 FPS`（`Neon High`）降到 `4.7 FPS`（双并发时降到 `2.9 FPS`）。如果 Stage 4 追求低延迟实时流式交互，可以在契约里引导模型对重复建筑构件优先使用 `InstancedMesh` / `mergeGeometries`。
3. **`models.yaml` 的 `max_tokens` 必须扩容**：三组 High/XHigh 实测单轮输出（思考+代码）达 **`38k ~ 64k` tokens**，上 IDC 网关跑多模型横评前需将 [models.yaml](file:///Users/kj/Documents/Codex/Xiaomi-World/configs/models.yaml) 中强推理模型的 `max_tokens` 从 `16384` 上调至 `65536`。
4. **视觉自检闭环（1 轮足够回本）**：`Neon High` 靠 **1 轮**看图自修解决了全部共面与光照构图问题；`Neon XHigh` 的第 2 轮主要在做锦上添花级精雕。对 `Efficient CWM` 而言，**“1 轮写代码 + 1 轮快速 `--validate-only` 看图修复”** 是延迟与质量的最优甜点。
