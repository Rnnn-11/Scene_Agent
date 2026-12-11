# Co-World 2.0 架构与使用

Co-World 从已验证的 Three.js 源码快照开始，使用固定的 3DCodeVerse checkout 构建、验证、渲染和评分。新版保留原有 CLI 与实验协议，新增可单独启用的自适应策略和全局最优检查点。

```mermaid
flowchart LR
    A[场景快照和注册表] --> B[采集多视角和实例掩码]
    B --> C[缺陷诊断与策略选择]
    C --> D[登记并验证参考图片和关键帧]
    D --> E[Planner]
    E --> F[Editor 或区域位移编译]
    F --> G[重新构建、渲染和工程验证]
    G --> H[独立重复评分]
    H --> I[检查点选择]
    I --> A
```

## 输入与权限

- 每次尝试的 `reference-inputs.json` 记录有序附件、用途、对象、版本和媒体 SHA256。输入包括原场景采样视图、对象裁剪、目标图及合格视频关键帧。Editor 从 `editor-inputs.json` 取得与计划匹配的图片。Codex 回执绑定输入顺序和字节哈希。
- `diagnosis.json` 记录裁判问题、严重程度、真实对象和区域、裁判证据位置及输入快照哈希。诊断只使用可对应到同一场景版本的评分。无法从裁判或注册表确认的类别、对象和置信度保留为未知。
- 对象编辑沿用注册表的路径、稳定对象、几何与像素验证。区域计划必须逐字声明运行配置授权的 `region_permissions`。每个授权点包含 `object_id`、`path`、`template` 和 `max_distance_m`。模板对应已有区域文件中的唯一完整源码行，用 `{x}` 和 `{z}` 标记现有数字字面量。
- 区域编译器只改写声明的水平位移。验证器比较编译得到的精确源码，并检查运行时矩阵、包围盒、对象注册、材质、局部几何、环境和相机。失败的候选留在独立工作区，已有快照仍可通过哈希校验。
- 自适应策略对可执行缺陷按严重程度及预估收益排序，并降低已尝试缺陷的优先级。现有对象路径适用于几何和外观，已授权的区域路径适用于局部布局。全局环境、构图和动画专项如缺少匹配的编辑权限，诊断仍保留这些问题。每轮保存策略、参考及模型账本、实际结果和后续决策。
- 全局最优检查点存于 `checkpoints/best.json`。重复评分的均值与中位数均须超过现有最优，差值必须同时突破预注册最低增益和基线 A/A 极差。裁判必需项出现回归的版本无法晋升。重复不足的条件保留 provisional 标记。离线工程流程可以沿候选继续测试，独立的最优指针遵守评分约束。

## 运行

从服务器现有目录启动。`--run` 使用新的运行名称，`--from-run` 复用已验证的起始场景。

```bash
cd /data5/ddong/CoWorld
.venv/bin/coworld diagnose --run coastal-base --score runs/coastal-base/rounds/r00/attempt-1/workspace/judge/r00/score.json
.venv/bin/coworld loop --run my-adaptive-fixture --from-run coastal-base --adaptive --arm both --backend fixture
.venv/bin/coworld eval run --run my-fixture --experiment configs/experiment-2.0.yaml --stage offline
.venv/bin/coworld --config configs/wan-pilot.yaml eval run --run my-pilot --experiment configs/experiment-2.0.yaml --stage pilot --live
```

`configs/experiment-2.0.yaml` 控制四个固定实验组及额外自适应对照。成对比较只使用相同场景和基线版本。试点配置锁定 FLUX.2 [klein] 4B、Wan2.1 VACE 1.3B 和 Codex CLI 评分模型，保留零按量美元预算。已有的 Solar Adapter 仍可由原配置使用。真实运行前分别检查模型、权重和预算，VACE 启动前检查单卡可用显存。`evaluation/` 持久化冻结协议、逐组记录、统计 JSON 和报告。
