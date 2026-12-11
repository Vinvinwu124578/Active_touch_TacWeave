# Active Touch TacWeave

**UR5 + TacTip active tactile exploration in MuJoCo.** PPO selects where to probe next using simulated tactile feedback and a map of explored space. The policy does not receive the object's CAD, pose, or rendered images.

这是独立的主动触觉仿真原型。只包含探触、策略训练和评估，**没有接入 TacWeave 重建网络、真机 UR5 或真实双目 marker 时序**。

## 1. 安装环境

已验证：Windows、Python 3.10、MuJoCo 3.8.1、Stable-Baselines3 2.0.0。PPO 用 CPU 即可；实时窗口需要桌面环境和可用的 OpenGL。先安装 Git，从仓库根目录运行：

```powershell
git clone https://github.com/Vinvinwu124578/Active_touch_TacWeave.git
cd Active_touch_TacWeave
conda create -n tacweave-active-touch python=3.10 -y
conda activate tacweave-active-touch
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/fetch_assets.py
```

也可以用 Python 3.10 的 `venv`。Windows/Linux 的 CPU PyTorch 使用上面的 PyTorch wheel 源；其他平台按 PyTorch 官方安装方式获取同一版本。无桌面时可以训练及评估，不必启动查看器。Linux/macOS 未在本次发布中实测；MuJoCo 的 macOS 原生被动查看器需由 `mjpython` 启动。

`fetch_assets.py` 将 [Tactile Gym](https://github.com/ac-93/tactile_gym/tree/e83ac969aac6e19d9106896acd051dc3ca2d411f) 固定版本检出到本地 `vendor/`。这里只需要上游 URDF 和网格，不安装其旧版仿真依赖。启动时从 URDF 在内存中构建 MJCF。已有同版资产时，可设置 `TACTILE_GYM_ASSETS` 指向包含 `robot_assets/` 的 `tactile_gym/assets/` 目录。

## 2. 训练及实时演示

```powershell
python -m unittest projects.tacweave_active_touch.test_env projects.tacweave_active_touch.test_ur5 -v
python -m projects.tacweave_active_touch.run --backend ur5 --steps 128 --budget 8 --seed 31 --out outputs/ppo128
python -m projects.tacweave_active_touch.live --mode fixed --budget 8 --ppo outputs/ppo128/ppo_smoke.zip --log outputs/live.jsonl
```

128 指 PPO 探触决策步数，不是物理积分步数或 episode 数。每轮上限是 8 次探触，实时查看器会自动换物体继续跑。它在未尝试的路径里选 PPO 最高分，和原始 PPO 常规评估的动作选择口径略不同。实机和正式实验不应直接使用这组初步权重。加载 Stable-Baselines3 checkpoint 时只使用自己训练的或可信来源的文件。

| 窗口显示 | 含义 |
| --- | --- |
| 青线 | 当前计划的探测路径 |
| 橙点 | 已测到的接触点 |
| 右下角 | 探头特写和模拟法向力 |
| 按键 | Space 暂停；F 跟随探头；R 换物体；Esc 退出 |

`--mode fixed` 只将物体固定在随机初始位姿，并不把它告知策略；`--mode mobile` 允许推移或滚动。实时入口可通过 `--seed` 重放相同场景随机序列。训练输出目录不能已存在；JSONL 日志追加写入，建议每次运行使用新的文件名。

## 3. 配对评估

```powershell
python -m projects.tacweave_active_touch.run --backend ur5 --steps 2048 --budget 8 --seed 41 --out outputs/ppo2048
python -m projects.tacweave_active_touch.evaluate --ppo128 outputs/ppo128/ppo_smoke.zip --ppo2048 outputs/ppo2048/ppo_smoke.zip --workers 4 --out outputs/paired
```

评估在相同的随机场景中比较两版权重、随机选点、覆盖率启发式和关闭反馈的 PPO。记录有效接触、独立接触体素、受阻、扑空、仿真耗时、移动物体越界和反馈对照。结果写入 `episodes.csv` 和 `evaluation.json`。加 `--live-log outputs/live.jsonl` 可一起汇总实时运行记录；它不会计入配对评估。只跑基线时给训练入口传入 `--steps 0`。

## 4. 代码和物理口径

- [代码执行顺序、策略输入和奖励](docs/code-guide.md)
- [碰撞网格、力值计算与标定限制](docs/contact-model.md)
- [上游资产与许可证](docs/third-party.md)

仓库不提交本地权重、实验日志、论文文件或第三方模型资产。权重和评估结果由上述命令生成。
