# Active Touch TacWeave

UR5 + TacTip 在 MuJoCo 中主动探测固定的 ShapeNet 物体。**使用同一个 160 × 160 × 160 mm 工作区，只从模拟触觉图像判定接触。** PPO 决定下一条探测路径；单独的 approach 安全层在发出动作前检查机械臂本体间隙。

| 项目 | 当前设置 |
| --- | --- |
| 工作区 | X、Y 为 ±80 mm，Z 为桌面上方 0–160 mm；统一映射到 `[-1, 1]³`，不按单个物体尺寸改变 |
| 物体 | ShapeNet 网格，XY 居中、贴桌、轮内固定；以独立的 120 mm 最长边缩放导入，工作区不随之改变 |
| 触觉 | 两帧 24 × 24 的模拟 TacTip 深度变化图；不读接触力 |
| Approach | 先检查预接近姿态和每段关节轨迹，再检查试算的物理子步；只有 TacTip 指尖允许接触目标 |

不接入重建、真机 UR5 或实物双目 marker。仿真几何仅用于渲染、碰撞保护、仿真和离线评分；不会作为策略观察。项目只保留当前的图像反馈路线。

## 1. 安装

以下流程在 Windows、Python 3.10、MuJoCo 3.8.1 上核验。使用 CPU 即可训练；只有实时窗口需要桌面和 OpenGL。

```powershell
git clone https://github.com/Vinvinwu124578/Active_touch_TacWeave.git
cd Active_touch_TacWeave
conda create -n tacweave-active-touch python=3.10 -y
conda activate tacweave-active-touch
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/fetch_assets.py
```

`fetch_assets.py` 将固定版本的 Tactile Gym URDF 和机器人网格检出到本机 `vendor/`，不安装它旧版的仿真依赖。程序从这些资产在内存中生成 MJCF。也可以用 `TACTILE_GYM_ASSETS` 指向同版资产的 `tactile_gym/assets/`。另见[资产说明](docs/third-party.md)。

## 2. 准备 ShapeNet 物体

需要你自己准备有权使用的本地 ShapeNet 网格。目录根下应直接有 `02876657/`、`02880940/`、`02942699/`；支持 ShapeNetCore 和 TouchSDF ShapeNet 子集的常见 `model.obj` / `models/model_normalized.obj` 布局。

```powershell
python -m projects.tacweave_active_touch.prepare_shapenet_search --shapenet "PATH_TO_SHAPENET_ROOT" --out outputs/shapenet_assets
```

脚本准备 3 个训练模型和 3 个留出模型，生成显示网格、多凸体碰撞代理和独立离线表面样本。每个模型 ID 与分组写在 `manifest.json` 中。凸分解可能需要几分钟。仓库不包含第三方 ShapeNet 数据或已生成网格。

## 3. 训练、实时运行和评估

```powershell
python -m projects.tacweave_active_touch.train --manifest outputs/shapenet_assets/manifest.json --steps 1024 --seed 127 --out outputs/optical_train
python -m projects.tacweave_active_touch.live --manifest outputs/shapenet_assets/manifest.json --ppo outputs/optical_train/optical_ppo_001024.zip --log outputs/live.jsonl
python -m projects.tacweave_active_touch.evaluate --manifest outputs/shapenet_assets/manifest.json --ppo outputs/optical_train/optical_ppo_001024.zip --out outputs/optical_eval
```

`--steps` 指策略决策步，不是物理子步。训练和评估输出目录应不存在。实时窗口默认轮换留出模型；**Space** 暂停、**F** 跟随探头、**R** 换物体、**Esc** 退出。青线是计划路径，橙点是图像估计的触点，右下角显示触觉灰度帧。只加载自己训练或可信来源的 PPO checkpoint。macOS 原生被动窗口请尝试 `mjpython -m ...live`；本版未在 macOS 上验证。

运行回归测试：

```powershell
$env:TACWEAVE_OPTICAL_MANIFEST = (Resolve-Path outputs/shapenet_assets/manifest.json).Path
python -m unittest discover -s projects/tacweave_active_touch -t . -v
```

## 4. 文档

- [统一配置](projects/tacweave_active_touch/config.py)
- [代码执行顺序、观测和评估](docs/code-guide.md)
- [纯图像反馈与 approach 防撞](docs/contact-model.md)

不包含实验 checkpoint、私有数据、旧版力反馈运行入口或 TacWeave 论文重建代码。
