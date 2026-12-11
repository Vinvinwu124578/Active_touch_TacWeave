# 接触几何、力值与标定限制

**当前的力来自 MuJoCo 接触求解器，不是从 TacTip marker 位移重建的。**

- 网格来自标准 Tactile Gym TacTip：`skin.obj` 只用于显示；`core.obj` 用于碰撞。它不是实物 StereoTacTip 的变形膜模型。
- `ur5.py` 手动设置探头的 `solref=".044 1"`、`solimp=".60 .88 .004"` 和摩擦 `.55 .004 .001`。探头接触优先级为 1；目标物体的默认优先级为 0。参数不是实物拟合值。
- 每 4 ms 更新一次。MuJoCo 根据接触点、法线、重叠量、速度、惯量和约束参数求解反力。实时面板显示所有探头–目标接触点的法向力标量之和；训练代理和限力逻辑使用当步最强的接触。
- 首次检测到目标接触后停止长行程探测，最多再指令推进 3 mm。5 N 停止继续压入的触发阈值不是硬上限；离散仿真中瞬时峰值可以更高。它不能作为真机安全设置。

如果要把仿真受力与真实 StereoTacTip 比较，先用外部力测量与同步位移记录采集多速度的法向力–压入曲线，再拟合接触参数并独立验证。测量也应区分机械臂刚度、真实皮肤形变与物体移动。当前只可作为同一仿真设置下的行为诊断。

参考：[MuJoCo contact computation](https://mujoco.readthedocs.io/en/stable/computation/index.html)；[soft constraint parameters](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters)。
