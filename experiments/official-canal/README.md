# 小米服务器上的官方运河小镇对照

一组预实验包含两次从空工作区开始的独立生成。两侧使用 Mify 的 `nxai/gpt-6.2-astra / high` 建模，用同一评分器和采样规则做盲评。正式验收需要三组配对结果。

## 源码和运行环境

在获准的项目目录中检出 Scene_Agent 实验分支。该分支的 `CoWorld/` 导入了提交 `8a081de`。准备两个固定的 3DCodeVerse 工作区。

```bash
git clone -b xiaomi/official-canal-pair https://github.com/Rnnn-11/Scene_Agent.git
cd Scene_Agent
mkdir -p CoWorld/vendor
git clone --no-checkout https://github.com/gaoypeng/3dcodeverse.git CoWorld/vendor/3dcodeverse
git -C CoWorld/vendor/3dcodeverse checkout --detach 55d00d059d6d57a71eae9b73eccb910e773d6166
git -C CoWorld/vendor/3dcodeverse worktree add --detach "$PWD/CoWorld/vendor/3dcodeverse-native" 42677226a856f645304439f7f28a0529cfa028f5
```

CoWorld 需要 Python 3.13。为其安装项目依赖，并为两份 3DCodeVerse 准备与各自锁文件匹配的 Node 依赖、本机 Chrome 和 3DCodeVerse Python 依赖。优先复用小米服务器已有的运行环境或内网依赖来源。把每份 `node_modules` 装在对应的 `harness/runtime_js` 内，渲染服务器只从该目录内读取模块。

## 在小米服务器验通 API

以下两条路径按服务器实际安装位置设置。把密钥留在服务器已有的私有凭证文件中，Git 提交只包含源码和启动配置。

```bash
export MIFY_CODEX_BIN=/absolute/path/to/installed/codex
export C3D_PYTHON=/absolute/path/to/installed/3dcodeverse/python
export MIFY_RESPONSES_BASE_URL=http://model.mify.ai.srv/v1
export XM_API_KEY="$(cat /absolute/path/to/private/api_key.txt)"
export CANAL_TOOLS="$PWD/experiments/official-canal"
export PATH="$CANAL_TOOLS/bin:$PATH"
cd CoWorld
codex --version
codex exec --json --ephemeral --ignore-user-config --skip-git-repo-check \
  -s read-only --disable shell_tool -m nxai/gpt-6.2-astra \
  -c 'model_reasoning_effort="high"' 'Reply with exactly OK.'
```

看到成功的 `turn.completed` 后，检查本机 Chrome 能生成截图，并验证该网关的模型调用能接收图片和使用建模工具。文本连通测试只覆盖 API 路由、认证和文本生成。

## 启动一组

```bash
RUN=official-canal-xiaomi-01
.venv/bin/python "$CANAL_TOOLS/prepare.py" --run "$RUN" \
  --native vendor/3dcodeverse-native --native-python "$C3D_PYTHON"
PROTOCOL="runs/$RUN/frozen.json"
.venv/bin/python -m coworld.cli run-prompt-comparison --run "$RUN" --protocol "$PROTOCOL" --group 1 --side coworld
.venv/bin/python -m coworld.cli run-prompt-comparison --run "$RUN" --protocol "$PROTOCOL" --group 1 --side native
.venv/bin/python -m coworld.cli report-prompt-comparison --run "$RUN" --protocol "$PROTOCOL"
```

默认配置用 Mify 完成规划、建模和视觉评分，场景与渲染在本机运行。若服务器已部署锁定的 FLUX 和 Wan 权重与本地运行环境，冻结前可给 `prepare.py` 传 `--local-media`。配置一经冻结，应选用原定模式跑完这一组。

原题由固定上游版本读取，准备脚本会校验内容哈希和全部 12 项验收要求，并记录 Scene_Agent 提交和其中的 CoWorld 源码树。CoWorld 的历史补评分数仅保留在旧运行记录。新结果保存在 `CoWorld/runs/<run>/comparison-report.json`，每侧的候选、验证、评分和调用原始记录位于同一运行目录。
