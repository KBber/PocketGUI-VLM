# PocketGUI-VLM · Agent guide

端侧界面定位 · Mobile GUI grounding

- 入口 `demo_auto_tap.py`。Windows 运行 `tools\start.cmd`，用 Python 编译检查脚本，不连接设备。
- 验收要求为以下内容。先离线检查入口。真机点击前核对设备、分辨率和目标应用并征得授权。
- 新文档放 docs/，开发工具放 tools/。保留既有路径与上游署名。禁止提交凭据、个人数据、虚拟环境和构建产物。

## 当前分工

- [anti](logs/anti.md) 负责 C09、Android 无障碍桥、动作回读和脱敏控件树，沿用 `feat/cursor-a11y`。
- [Antigravity](logs/antigravity.md) 负责 B04 模型、训练和评测，使用 `feat/antigravity-vlm`。
- [Codex](logs/codex.md) 负责 Hybrid、社媒语音、任务控制和集成，使用 `feat/codex-core`。
- 按任务线更新对应日志。无障碍桥和模型两条线都使用 Antigravity 时，按工作区区分。保留历史署名与数据标识。
- 模型实验仅在项目负责人确认的 Colab 中运行。禁止回退至本机。真机操作须单独授权，合并由项目负责人执行。

## 版本与交接

1. 核对 origin、工作树和 HEAD。先执行 `git fetch origin --prune`，从 `origin/main` 创建独立分支，如 `fix/short-name`。遇到本地改动先停下核对。
2. 使用 Conventional Commits，例如 `fix: handle missing input`。逐文件暂存，检查 `git diff --cached --check` 和内容。运行对应测试并记录命令、结果和未覆盖项。
3. 检查现有 hooks，确认无冲突后执行 `git config --local core.hooksPath .githooks`。只允许同名工作分支快进推送。禁止绕过钩子、强推、删除远端引用及直推默认分支。
4. PR 写明范围、测试、风险和回滚方式。通过检查和人工复核后再合并。发布需单独批准，按 SemVer 区分修复、兼容新增、破坏性变更，仅从已验证的默认分支打不可变 vX.Y.Z 标签。
5. 交接记录负责人、分支、完整 SHA、测试证据、阻塞和下一步。不得把本机路径或私有项目清单提交到公开仓库。
