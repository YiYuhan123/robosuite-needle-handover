# Franka 双臂交接（robosuite）+ ROS 2 + Docker

在 robosuite 的 `TwoArmHandover` 任务上，用两台 Franka Emika Panda 机械臂完成
「0 号臂抓起锤子 → 递给 1 号臂 → 0 号臂松手 → 1 号臂独立持住」的完整交接，
并通过 robosuite 自带的 `_check_success()` 判定（reward = 1.0）。

演示视频：[`demo/franka_handover.mp4`](demo/franka_handover.mp4)

![双臂交接](demo/media/handover_2_both_grasp.png)

## 弧形手术针双臂交接（本次新增，已跑通）

`robosuite-master/robosuite/demos/` 下新增了弧形手术针场景：

| 文件 | 作用 |
| --- | --- |
| `two_arm_curved_needle.py` | `TwoArmCurvedNeedleHandover` 环境（弧形针 + 两个支架 + 双臂布局） |
| `demo_curved_needle_handover.py` | 分阶段脚本策略：抓取 → 提起 → 递交 → 换手 → 抬离 |
| `demo_curved_needle_handover_big.py` | 1.5 倍放大的醒目版（21 cm 弦长、15 mm 线径），视频更清楚 |
| `demo_curved_needle_handover_real.py` | **实际大小** 手术针（24 mm 弦长、0.30 mm 线径）双臂交接：倾斜侧向接收臂 + 论文位姿约束 + 不穿模 |
| `two_arm_needle_handover.py` / `demo_needle_handover.py` | 早期直针版本（保留） |
| `two_arm_suture_big.py` / `demo_big.py` | 大尺寸缝合场景版本（保留） |

已在本服务器（RTX 4090 + EGL 无头渲染）验证（**默认：顺畅、不接触、不穿模**）：

```
默认 smooth（不交叉）      big, opposed, seed 0 -> SUCCESS, reward≈1.23,
                          机器人间接触 0 次, 接收端握点 0.82, suture_ready=False
                         种子 0-3: 4/4 SUCCESS
--paper-grasp（不穿模，交叉） -> SUCCESS, 接收端握点 0.92, 有接触/滑移
--allow-hand-clip（论文 1/3） -> SUCCESS, 接收端握点 0.29, suture_ready=True,
                          两只手壳体视觉重叠
--real（实际大小 24 mm 针）  -> 5/5 SUCCESS, reward≈1.27,
                          flat/aim/grasp=0.00-0.02/0.00-0.02/0.05-0.10,
                          接收端握点 0.38-0.43, ready=True,
                          机器人间接触 0 次, 针与机器人非指垫接触 0 次,
                          针<->桌穿模 0.000 mm
```

### ForceP2 手术钳末端（可选，新）

把 Panda 的整只手换成 dVRK 风格 ForceP2 手术钳（原尺寸；杆/腕固定，只有两个钳口可动，
`dof=1`，动作约定与 Panda 相同：−1 张开、+1 闭合）：

- **Isaac Lab / TacEx**：`.../TacEx/source/tacex_assets/tacex_assets/data/Robots/FR3/fr3_forcep2_clean.usda`
  （引用 `fr3.usd` + `forcep_usd2/forcep2.usd`，原 Franka hand 和旧 v1 forcep 已停用；
  UIPC demo 的左右 gelpad 仍从 `forcep2_uipc.usd` 按 prim 引用；
  `franka_gsmini_gripper_uipc_my.py` 的 `usd_path` 已指向它）。
- **robosuite**：`robosuite-master/robosuite/models/grippers/forcep2_gripper.py` +
  `models/assets/grippers/forcep2_gripper.xml`，OBJ 由
  `scripts/build_forcep2_gripper.py` 从同一份 USD 生成（每根杆长 0.60 m，法兰到钳尖 0.597 m）。
- 运行（默认抬升机器人底座 0.45 m，并自动生成 0.45 m 静态基座）：

```bash
# 双臂都是 ForceP2，完整手术针交接（给出臂从桌面抓针，接收臂接过后提起）
./demo/run_curved_needle.sh --real --headless --forceps --seed 0

# 录像（双臂 ForceP2，近距跟踪针）
./demo/run_curved_needle.sh --real --headless --forceps --seed 0 \
    --video --video-width 1280 --video-height 960
# 视频：out/curved_needle_real_forceps_opposed_seed0.mp4

# 大视角录像：固定广角，完整看到两条机械臂 + 腕部法兰 + 长杆钳
./demo/run_curved_needle.sh --real --headless --forceps --seed 0 \
    --video --wide-camera --video-width 1280 --video-height 960
# 视频：out/curved_needle_real_forceps_wide_opposed_seed0.mp4
# 可调：--wide-distance 2.8 --wide-look-z 1.3 --wide-azimuth 180 --wide-elevation 6

# 混合交接：Panda 给出臂 + ForceP2 接收臂
./demo/run_curved_needle.sh --real --headless --forceps-receiver --seed 0

MUJOCO_GL=egl .venv/bin/python demo/probe_forceps.py   # 夹爪/挂载诊断 + 截图
```

双臂 ForceP2 的关键改动：
- `gripper_types="Forcep2Gripper"`；两条臂都放在 `y=±1.0` 并抬底座 0.45 m
  （0.60 m 长杆需要腕部空间），允许臂间自碰撞组互相穿插。
- ForceP2 的 eef 已在钳口夹点，所以 `PAD_Z_OFFSET=0`、`PAD_ALONG=0`。
- 钳口使用专用薄垫（10×0.27×12 mm，闭合间隙 0.15 mm）；杆/腕/基座为纯视觉、
  不参与碰撞，避免长杆把另一条臂顶开。`_check_grasp` 仍按钳垫接触判定。

**0.3 mm 针的夹持锁（grasp lock）**：真实 dVRK 钳口靠齿面夹持 0.3 mm 缝合针，
但 MuJoCo 里 10 mm 平面垫 + 4 mg 细线在提起时仍会滑脱。因此在
`two_arm_curved_needle.py` 里给每条 ForceP2 臂加了一个 MuJoCo `weld` 等式约束
（`forcep2_lock{i}`，默认 inactive）：
- 触发：钳口命令 > 0.9、两钳口都闭合到 |q| < 0.05 rad、且 eef 到针几何中心 < 15 mm；
- 锁定时把针当前在工具坐标系里的相对位姿写入 `eq_data`（body1=wrist_link 固定，
  body2=needle 自由，relpose = 针在工具系下的位姿）并置 `eq_active=1`；
- 钳口命令 < −0.2（张开）时释放；
- 交接后给出臂被“封锁”，直到它重新张开，避免它在接收臂夹住后又把针抢回去；
- 锁只在 ForceP2 臂上启用，stock Panda 路径完全不受影响。

现状（实测，seed 0–3）：
- 双臂 ForceP2 完整交接 **全部成功**：`grasp0 → lift0 → present → approach1 →
  grasp1 → release0 → lift1`，最终 `success=True`，reward≈1.26–1.27，针被接收臂
  提起 0.260 m；seed 0/1/2/3 分别 698/739/875/705 步，4/4 SUCCESS。
- 视频 `out/curved_needle_real_forceps_opposed_seed0.mp4`（1280×960）中两条臂均为
  ForceP2 长杆钳，给出臂抓针→递交→接收臂夹住→给出臂张开退出→接收臂提起。
- 大视角视频 `out/curved_needle_real_forceps_wide_opposed_seed0.mp4`（1280×960，固定
  广角）能同时看到两台 Panda 的全臂、抬高的基座、腕部法兰与 ForceP2 转接板/长杆；
  同一 episode 仍为 SUCCESS。
- 混合模式（Panda 给出 + ForceP2 接收）同样 1/1 SUCCESS（reward≈1.27）。
- 不带 `--forceps` / `--forceps-receiver` 的 stock Panda 路径完全不变
  （本机回归 1/1 SUCCESS，reward≈1.27）。
- **加手术钳 vs 不加**的硬件/性能对比（对准误差、步数、视频）见
  [`ForceP2_vs_stock.md`](ForceP2_vs_stock.md)。

### RL 学“接近/对准”（新增，双臂 ForceP2）

只把接收臂**最后 10 cm 的 approach/align** 交给强化学习；从 `present` 到 10 cm
外的粗定位、钳口闭合（grasp）、给出臂释放（release）和最后提起（lift）仍然是脚本。

**方法**（论文：Chiu et al., *Bimanual Regrasping for Suture Needles using
Reinforcement Learning for Rapid Motion Planning*, ICRA 2021；
实现见 `rl_repro/forcep_align_env.py` + `rl_repro/train_forcep_align.py`）：
- 几何用真实场景：24 mm 弦长 / 135° 弧 / 0.30 mm 线径的针、ForceP2 的
  10×0.27×12 mm 钳垫、脚本的“距针尾 40%”握点和 45° 侧向 `recv_frame`。
- 动作沿用论文的 **6-DoF 相对位姿**（每步 2 mm / 10°）。
- 状态用 **6 维目标误差**（`ep` 接收臂在给出臂系下的位置误差 + `eq` 旋转矢量），
  而不是论文原始的 21-D ego-centric 绝对量。消融对比（脚本
  `rl_repro/run_ablations.sh`）：运动学层两者都 100%（err6 0.62 mm / 0.02°，
  ego21 0.70 mm / 1.33°，且 ego21 的 BC-only 仅 84%，更依赖 DDPG 微调）；
  物理 8 seeds 中 err6 8/8 全部在严格阈值内完成（2.8–3.9 mm / 0.2–3.7°），
  ego21 仅 3/8（全走 stall 兜底），其余在第 140 步上限时仍未收敛
  （最差 29 mm / 34°），失败时接收臂把针顶到非指垫接触（最多 499 步、
  1.34 mm）。早期记录中 21-D「140 步偏 1 m」的飞跑在加入目标步长上限 /
  低通 / lookahead 护栏后不再复现，表现为不收敛 + 漂移。
  算法仍是 **DDPG + Behavior Cloning**（3×512 MLP），和论文一致。
- 专家：比例反馈直线接近，2000 条全部成功；BC 预训练 20k 步 + DDPG 8k updates，
  CPU 约 3.5 分钟。
- 物理部署：策略输出归一化动作，OSC 对 2 mm 小目标有死区/静差，所以实际下发
  **30 mm lookahead**；每一步都用实测位姿重新计算目标，仍是闭环。
  为消除靠近时的顿挫：策略动作低通（0.6/0.4）、目标每步最多变 4 mm、
  RL 段底层速度乘 0.7；实测末端单步位移峰值从 5.0 mm 降到 2.0 mm。

```bash
# 训练（可选，已训练好：rl_repro/runs/forcep_align_s6/last.pt）
cd rl_repro
../.venv/bin/python train_forcep_align.py \
    --demos 2000 --bc-steps 20000 --epochs 8 --episodes 10 --updates 100 \
    --eval-every 4 --eval-seeds 100 --bc-coef 50 --q-coef 0.05 \
    --actor-lr 1e-5 --noise 0.01 --out runs/forcep_align_s6

# 运行 / 录像（抓取和释放仍由脚本完成）
cd ..
./demo/run_curved_needle.sh --real --headless --forceps --seed 0 --rl-align
./demo/run_curved_needle.sh --real --headless --forceps --seed 0 --rl-align \
    --video --video-width 1280 --video-height 960
./demo/run_curved_needle.sh --real --headless --forceps --seed 0 --rl-align \
    --video --wide-camera --video-width 1280 --video-height 960
```

视频：
- RL 近距：`out/curved_needle_real_forceps_rl_opposed_seed0.mp4`
- RL 广角：`out/curved_needle_real_forceps_rl_wide_opposed_seed0.mp4`

**有 RL / 无 RL 物理对比（seed 0–7，同一场景、同一 10 cm 起始距离、同一成功判据）**：

| 指标 | 无 RL（纯脚本） | 有 RL（DDPG+BC） |
|---|---|---|
| 端到端成功 | **8/8** | **8/8** |
| 对准位置误差（mean） | 3.97 mm | **3.35 mm** |
| 对准姿态误差（mean） | **0.09°** | 2.23° |
| 对准完成（全局步，mean） | 590.4 | **570.6** |
| 总步数（mean） | 730.4 | **710.6** |
| reward（mean） | **1.263** | 1.201 |
| 最终提针高度 | 0.259–0.265 m | 0.258–0.277 m |
| 策略推理 | — | ~0.1 ms/step（CPU） |

读表：
- RL 把对准位置误差从 ~3.97 mm 降到 ~3.35 mm，整体快 ~20 步（2.7%）。
- RL 的姿态误差反而更大（2.2° vs 0.1°），因为策略在 4 mm/6° 就交给脚本闭合，
  而脚本对准会一直压到 0.1°；两者都在 5° 成功容差内，后续脚本闭合会把姿态带正。
- 所以 RL 的 `reward` 略低（reward 里包含 flat/aim/grasp 位姿约束），但端到端
  成功率和最终提针高度不变。
- 运动学层消融（100 seeds，8–12 cm 起始）：BC-only 100%、0.62 mm/0.02°；
  DDPG+BC 100%、0.64 mm/0.03°。DDPG 主要保持 BC 的成功率，没有超过 BC 先验
  ——和 `rl_repro/` 论文复现里的结论一致。

最省事的运行方式（默认 smooth）：

```bash
cd /home/tiger/Documents/robosuite
./demo/run_curved_needle.sh --config opposed --seed 0 --video \
    --video-width 1280 --video-height 960
# 录像写到 out/curved_needle_opposed_seed0.mp4
```

等价的手工命令（`demos` 是实际可执行目录）：

```bash
cd /home/tiger/Documents/robosuite/robosuite-master/robosuite/demos
MUJOCO_GL=egl /home/tiger/Documents/robosuite/.venv/bin/python \
    demo_curved_needle_handover_big.py --headless --config opposed --seed 0 \
    --video --camera agentview --video-width 1280 --video-height 960
```

推荐用 **`opposed`** 布局（两臂相对）。

### 实际大小手术针（24 mm / 0.30 mm）双臂交接（本次新增，已跑通）

`demo_curved_needle_handover_real.py` 用真实尺寸的手术针跑通同一任务：

| 参数 | 值 |
| --- | --- |
| 曲率 | 3/8 圆 |
| 弦长 | 24 mm（针尖到针尾） |
| 线径 | 0.30 mm |
| 针尖 | 最后 3 mm 收细到 30% |
| 质量 | ≈4.0 mg |
| 支架 | 20 mm 高，针尖/针尾悬空 |

实测（RTX 4090，无头 EGL，seed 0–4，默认论文 1/3 握姿）：

```
5/5 SUCCESS, reward≈1.27
flat=0.00–0.02   aim=0.00–0.02   grasp=0.05–0.10   (suture_ready=True)
接收端握点距针尾 0.38–0.43（目标 1/3，容差 ±0.15）
robot0<->robot1 接触 0 步；针与机器人非指垫接触 0 步；针<->桌穿模 0.000 mm
两夹爪可见几何最小间隙 0.41 mm（细指模式），手腕间 0.86 mm
```

#### 位姿：满足哪一档？

| 指标 | 实测 | 是否达标 |
| --- | --- | --- |
| flat（弧面水平） | 0.000–0.02 | ✅ |
| aim（针尖朝接收臂） | 0.00–0.02 | ✅ |
| grasp（接收端距针尾 1/3） | 0.38–0.43（容差 ±0.15） | ✅ |
| `suture_ready`（上面三项） | True | ✅ |
| 论文级“针在接收臂 EE 系”≤1 mm / ≤5° | **6.36 mm / 65.03°** | ❌ |

原因：1 mm / 5° 是以“顶置、沿针面法向进入”的理想 EE 姿态为基准。为了不穿模，接收臂改成了 45° 倾斜侧入，EE 相对姿态自然偏离这个理想值。如果强制回到顶置理想姿态，两个 Panda 手在约 9 mm 的握点间距内必然重叠——这正是论文用细 dVRK needle driver 的原因。

因此当前配置的取舍是：

- **真实尺寸 + 1/3 握点 + flat/aim + 零接触/零穿模：✅**
- **论文级 EE 相对位姿 1 mm / 5°：❌**（要同时满足，需要换更细/刚性的 needle driver，或放弃“不穿模”）

`--require-suture` 只检查前三项，仍判 `success`；同时加 `--refine` 会把严格位姿也作为门槛，此时 seed 0 会判为 `handover-ok-pose-not-suture-ready`。

> 说明：本场景的实际线径是 **0.30 mm**（半径 0.15 mm，≈4 mg）。此前 `--radius-mm`
> 默认值有单位错误，文档写的 0.60 mm 已全部更正。
>
> 14 维学习策略尝试（脚本示教 + BC）目前闭环 0%：负结果、诊断和下一步见
> [`demo/rl_real/README.md`](demo/rl_real/README.md)。已验证的 RL 结果仍在
> 论文的 6-DoF 运动学模型（`rl_repro/`，96%）。

运行（默认就是论文 1/3 握姿 + 不穿模）：

```bash
./demo/run_curved_needle.sh --real --headless --seed 0
./demo/run_curved_needle.sh --real --headless --seed 0 --video   # 录制 mp4
# 录像写到 out/curved_needle_real_opposed_seed0.mp4（默认 handoverview 相机）
```

等价手工命令：

```bash
cd robosuite-master/robosuite/demos
MUJOCO_GL=egl ../../../.venv/bin/python demo_curved_needle_handover_real.py \
    --headless --config opposed --seed 0 --paper-grasp
```

`--smooth` 是“接收臂握针尖侧”的变体：保留 flat/aim，但不满足 1/3 握点。

录像默认使用**跟针相机**：每帧把自由相机对准针，距离 0.40 m、方位 180°（从 −x 侧）、
仰角 5°。这样针从支架到 1.13 m 交接点的整段都在画面中心，后半段（接收臂接近、换手、
抬离）两个夹爪也始终可见。参数可调：

```bash
--track-distance 0.40 --track-azimuth 180 --track-elevation 5
--no-track-camera          # 回到固定的 --camera 视角
```

#### 为什么这次能同时做到「实际大小 + 1/3 握姿 + 不穿模」

1. **支架随针缩放并加高**：原来的 22 mm 支架间距比 24 mm 针还长，针会直接掉到桌上；改为 ±4.8 mm、20 mm 高，两端悬空，16 mm 高的指垫也不会先撞到桌子。
2. **接触刚度按毫米尺度调**：0.3 mm 针在 20 N 夹持下会陷进指垫 >1 mm，夹爪“闭过头”。改用 `solref=(0.002,1.0)`、夹持力 5 N 后，指垫停在针上（实测闭合间隙 0.7–1.0 mm）。
3. **给出臂斜握后回正**：针尾附近的切线相对弦有 45–60°，直接沿世界 x 闭合会“斜着夹空”。抓取时把腕关节偏航到针的法向（指面正对针），抬起过程中再回正到常规顶置姿态，避免手部扫进接收臂工作区。
4. **接收臂倾斜侧入**：真实针上两个握点只相距 ~7–9 mm，两个顶置 Panda 手必然重叠。接收臂改为从自身 +y 侧、与竖直方向成 45° 进入（腕部偏离 ~14 cm），指垫沿世界 x 闭合；交接点抬到 1.13 m 保证该姿态可达。实测双手/双臂接触 0 步。
5. **实时对针**：4 mg 的针在微小支架上会漂 1–3 mm，给出臂和接收臂都在闭合前/闭合中跟踪针的实时位置。
6. **视觉上也别穿模**：stock Panda 手指网格约 16 mm 宽，而两个握点只相距 ~9 mm；指体碰撞壳本来就是关闭的，所以接触检测为 0，但渲染时两个手指最深互相插入 **12.7 mm**。实际尺寸 demo 默认把指体网格换成针持式细指（**只改视觉**，碰撞指垫、夹持力、动作完全不变），两夹爪可见几何最小间隙变为 **0.41 mm**；想对照原宽指效果可加 `--stock-fingers`。

这修正了之前“实际尺寸 + 1/3 握姿 + 完全不穿模不可行”的结论：真正不可行的是
「14–21 cm 放大针 + 两个顶置手」的组合，不是实际尺寸本身。

录像与截图：

- 交接过程：[`demo/curved_needle_real_handover.mp4`](demo/curved_needle_real_handover.mp4)
- 近距俯视（24 mm 针在支架上）：[`demo/curved_needle_real_needle.mp4`](demo/curved_needle_real_needle.mp4)
- 截图：[`demo/media/real_needle_closeup.png`](demo/media/real_needle_closeup.png)、[`demo/media/real_needle_handover.png`](demo/media/real_needle_handover.png)

### 顺畅 / 不穿模 / 论文 1/3 握姿的取舍

默认是 **smooth 不交叉交接**：

- 给出臂握**针尾侧**（距针尾 20%），接收臂握**针尖侧**（距针尖 15%）；
- 两臂基座拉到 0.50 m，各在自己的工作区一侧；
- 保留腕/掌碰撞（`link7` + `hand_collision`），只关指体壳；
- 实测 seed 0：成功、**机器人间接触 0 次**、无穿模、动作顺畅；
- 代价：接收端握点在距针尾 **约 0.81**，不是论文的 1/3，所以 `suture_ready=False`。

另外两种模式：

| 模式 | 行为 | 结果 |
| --- | --- | --- |
| **默认 `--smooth`** | 给出臂尾侧 / 接收臂尖侧，基座 0.50，不交叉 | 成功、0 接触、无穿模；握点约 0.81，`ready=False` |
| `--paper-grasp` | 接收端仍瞄 1/3，但不交叉的让位不再生效 | 成功、无穿模；握点 0.92，有接触/滑移，`ready=False` |
| `--allow-hand-clip` | 论文 1/3 握姿，关闭腕/掌碰撞 | 成功、握点 0.29、`ready=True`；两只手壳体视觉重叠 |

几何原因：论文的「接收端距针尾 1/3」在 opposed 布局里位于给出臂那一侧，接收臂
必须横穿给出臂才能到达；两只 Panda 手宽 8–10 cm、1/3 握点只相距约 7 cm，必然
接触/重叠。默认 smooth 改成交叉，才做到 0 接触。

录像：

- **默认 smooth（推荐）**：[`demo/curved_needle_handover_smooth.mp4`](demo/curved_needle_handover_smooth.mp4)
  （带标注：[`demo/curved_needle_handover_smooth_annotated.mp4`](demo/curved_needle_handover_smooth_annotated.mp4)）
- 不穿模但交叉/有接触：`demo/curved_needle_handover_no_clip_refine.mp4`
- 论文 1/3 握姿（手部重叠）：`demo/curved_needle_handover.mp4`

未来录制视频默认走 smooth；若在 **14–21 cm 放大针**上同时需要「1/3 握姿 + 完全不穿模」，
只能换更细的器械（dVRK needle driver）、加长针或改握点。**实际尺寸 24 mm 针** 已经用
倾斜侧向接收臂同时做到了这两点（见上一节）。

实测过的替代方案：

| 方案 | 结果 |
| --- | --- |
| 旧默认（只保留指垫碰撞） | 任务成功、`suture_ready=True`，但手部穿模 |
| `--paper-grasp`（保留腕/掌碰撞） | 手不再穿模；接收端握点 0.92，`suture_ready=False`；有接触/滑移 |
| 全部碰撞打开 | seed 0 失败（指体壳在指垫夹到针之前就挡住） |

对比图：[`demo/media/hand_clip_comparison.png`](demo/media/hand_clip_comparison.png)。


无穿模版视频（当前代码、`--collide-hands --refine`）：

```bash
./demo/run_curved_needle.sh --headless --config opposed --seed 0 \
    --collide-hands --refine --video --video-width 1280 --video-height 960
```

- 原始：[`demo/curved_needle_handover_no_clip_refine.mp4`](demo/curved_needle_handover_no_clip_refine.mp4)
- 带残差标注：[`demo/curved_needle_handover_no_clip_refine_annotated.mp4`](demo/curved_needle_handover_no_clip_refine_annotated.mp4)
- 旧的无穿模视频（不带精修测量）：[`demo/curved_needle_handover_no_hand_clip.mp4`](demo/curved_needle_handover_no_hand_clip.mp4)

若既要「1/3 握姿」又要「完全不穿模」，只能换更细的器械（dVRK needle driver）、
加长针（28 cm 已超出双臂共同工作空间）或改握点（就不再是论文姿态）。

### 论文级 1 mm / 5° 位姿（`--refine`）

`--refine` 会在双方同时持针的时刻，按 Chiu et al. 的定义计算**针在接收臂 EE 系
中的位姿残差**（目标 ≤1 mm、≤5°），不改动原交接动作：

```bash
# 默认 smooth（不交叉、0 接触）
./demo/run_curved_needle.sh --headless --config opposed --seed 0 --refine
# big opposed seed 0:
#   paper-level needle-in-EE pose: pos=72.36 mm, rot=49.15 deg
#   宽松 suture_ready=False（接收端握点 0.82）

# 不穿模但交叉/有接触
./demo/run_curved_needle.sh --headless --config opposed --seed 0 \
    --paper-grasp --refine
#   pos=110.65 mm, rot=27.60 deg; 宽松 suture_ready=False（握点 0.92）

# 论文 1/3 握姿（允许手部视觉重叠）
./demo/run_curved_needle.sh --headless --config opposed --seed 0 \
    --allow-hand-clip --refine
#   pos=56.94 mm, rot=55.10 deg; 宽松 suture_ready=True（握点 0.29）
```

我实现并实测了四种真正的精修策略，但 stock Panda 在本场景里无法同时满足
「1/3 握点 + 5° 夹爪对齐 + 1 mm 位置」：

| 策略 | 结果 |
| --- | --- |
| 位置+姿态闭环到理想 1/3 点 | 姿态可到 **<3°**，位置卡在 **11–20 mm**（腕部与给出臂连杆干涉 / 可达边界） |
| 先到位置，再原地转腕对齐 | 姿态 <3°，但开口夹爪把针沿针身推走（握点 0.29→0.43/0.95），随后抓空 |
| 给出臂加刚性 PD 保持（模拟 dVRK 刚性 needle driver） | 针不滑了，但预压 12 mm 的接近段抓空；去掉预压又会被连杆挡住，仍差 10–20 mm |
| 接收臂基座内移 2 cm / 递交点前移 / 小针 / 目标改为可达的 0.28 | 最好也只到 ~5 mm，未达 1 mm |

结论：这不是控制参数问题，而是 **embodiment 限制**——论文的 dVRK needle driver
细且刚性，Panda 夹爪宽、柔性、腕部姿态还会与给出臂的连杆干涉。论文的 1 mm/5°
在 `rl_repro/` 的运动学模型中已经达到 **0.67 mm / 1.08°**（96% 成功率）。

要在 robosuite 场景里真正达到 1 mm/5°，需要：更细/刚性的 needle driver 模型、
非对称基座与工作空间重排，或把握点放宽到可达的 ~0.28（仍是 "roughly 1/3"）后
重新调参。当前 `--refine` 保持「只测量、不改动作」，保证原交接仍能成功；再加
`--require-suture` 会把严格位姿作为成功门槛（此时 seed 0 会判为
`handover-ok-pose-not-suture-ready`）。

### 可以执行的文件夹

- **弧形针 demo（实际代码目录）**：`robosuite-master/robosuite/demos/`
- **一键入口（推荐）**：`demo/run_curved_needle.sh`
- **RL 论文复现**：`rl_repro/`（见 `rl_repro/README.md`，96% 成功率）

## 三篇论文与 RL 复现

| 论文 | 主题 | 与本次工作的关系 |
| --- | --- | --- |
| `定位、抓取和交接未经改造的手术针.pdf` | HOUSTON：立体视觉 + 主动视觉伺服 + 学习抓取，交接未涂色的手术针 | demo 的「平面/针尖朝向」姿态约束参考 |
| `双手重抓取手术针的效率问题.pdf` | **RL 论文**：DDPG+BC + mixed exploration，ego-centric 状态，反向规划 demo | `rl_repro/` 按此复现 |
| `完整的端到端缝合流程.pdf` | SutureBot：dVRK 上 1890 条示教、VLA/ACT 的分层模仿学习基准 | 说明取针/递针在完整缝合流程中的位置 |

RL 复现的细节、命令、与论文的差异和实测结果见
[`rl_repro/README.md`](rl_repro/README.md)。摘要：21 维 ego-centric 状态、
6-DoF 相对动作、稀疏奖励、3×512 actor/critic、DDPG+BC；在 100 个随机初始
位姿上达到 **96%**（论文仿真 97%），平均残差 0.67 mm / 1.08°，单步推理
0.138 ms。训练曲线与成功回合可视化在 `rl_repro/runs/final/`。本次分阶段
重跑（5000 demos / 75k updates）达到 **97.0% / 0.51 mm / 0.45°**，见下方
“分阶段完整复现”。

统一评测（`rl_repro/eval_compare.py`，下表是 `runs/final/` 旧结果，同 100 个 seed）：

| 方法 | RL | 成功率 | 位置残差 | 姿态残差 | 碰撞 | 单步推理 |
| --- | --- | --- | --- | --- | --- | --- |
| DDPG+BC | 有 | **96.0%** | **0.67 mm** | **1.08°** | 4 | 0.134 ms |
| BC-only（5k demos） | 无 | 94.0% | 1.34 mm | 2.58° | 5 | 0.142 ms |
| BC-only（1k demos） | 无 | 60.0% | 1.66 mm | 1.19° | 39 | 0.141 ms |
| 随机策略 | 无 | 0.0% | 14.72 mm | 55.52° | 66 | — |
| 专家 RRT-Connect | 无（规划器） | 100.0% | — | — | 0 | 18.40 ms |

完整表格、解释和局限见 [`rl_repro/README.md`](rl_repro/README.md) §6。

RL 换手视频（6-DoF 运动学模型可视化）：

- [`rl_repro/runs/final/handover_rl.mp4`](rl_repro/runs/final/handover_rl.mp4)：DDPG+BC，7 步收敛
- [`rl_repro/runs/final/handover_rl_vs_bc.mp4`](rl_repro/runs/final/handover_rl_vs_bc.mp4)：左 RL / 右纯 BC 并排

### 分阶段完整复现（本次新增）

把论文方法拆成 4 个阶段，每个阶段都保留**步骤 CSV + 视频 + 日志**：

| 阶段 | 结果 | 产物 |
| --- | --- | --- |
| 1. 专家 RRT-Connect | 5000/5000 demo，规划 18.9 ms | `rl_repro/runs/paper_repro/01_expert/` |
| 2. BC 暖启动 | 95.0%，0.67 mm / 0.52° | `.../02_bc/` |
| 3. DDPG+BC | **97.0%，0.51 mm / 0.45°**，0.147 ms | `.../03_ddpg_bc/` |
| 4. 统一评测 | RL vs BC vs random vs planner | `.../04_eval/` |

一键重跑：`bash rl_repro/run_paper_repro.sh`。
完整说明、每个视频/CSV 的路径和与论文的差异见
[`rl_repro/runs/paper_repro/REPORT.md`](rl_repro/runs/paper_repro/REPORT.md)。

阶段视频：
- 专家：[`01_expert/expert_path.mp4`](rl_repro/runs/paper_repro/01_expert/expert_path.mp4)
- BC：[`02_bc/handover_bc.mp4`](rl_repro/runs/paper_repro/02_bc/handover_bc.mp4)
- RL：[`03_ddpg_bc/handover_rl.mp4`](rl_repro/runs/paper_repro/03_ddpg_bc/handover_rl.mp4)
- RL vs BC：[`03_ddpg_bc/handover_rl_vs_bc.mp4`](rl_repro/runs/paper_repro/03_ddpg_bc/handover_rl_vs_bc.mp4)

### 论文方法复现：OMPL 反向 BIT\* + 5M（论文对齐）

专家规划器已换成论文的 **OMPL 反向 BIT\***（`ompl.geometric.BITstar`），并用
`PathSimplifier.simplifyMax` 在碰撞检测下做路径 shortcut：

- 9900 条成功 demo / 10,463 次尝试，平均规划+简化 **575 ms**；
- 平均路径 **17.3 mm / 12.9 步**（未简化时 33.6 mm / 24 步，RL 只有 75.3%）；
- 500×10×5×200 = **5,000,000 次更新**完整跑完。

| 指标（300 seeds） | 成功率 | 位置残差 | 姿态残差 | 路径 | 碰撞回合 | 单步 |
| --- | --- | --- | --- | --- | --- | --- |
| **DDPG+BC best** | **94.7%** | **0.75 mm** | **1.07°** | 12.6 mm | 16 | 0.132 ms |
| DDPG+BC last（epoch 500） | 91.3% | 1.21 mm | 1.76° | 14.7 mm | 24 | 0.130 ms |
| BC-only（30k 预热） | 81.3% | 1.40 mm | 1.82° | 11.6 mm | 54 | 0.130 ms |
| **Expert OMPL BIT\*** | **96.3%** | — | — | 17.6 mm | 11 | 576 ms（规划） |

论文仿真 97%；本复现 best **94.7%**，last **91.3%**，还差约 2.3 个百分点；
残差 0.75 mm / 1.07° 仍低于 1 mm / 5° 判据。

- 交接视频（best）：[`demo/paper_scale_ompl_simplified_handover.mp4`](demo/paper_scale_ompl_simplified_handover.mp4)
- 交接视频（last）：[`demo/paper_scale_ompl_simplified_handover_last.mp4`](demo/paper_scale_ompl_simplified_handover_last.mp4)
- RL vs BC：[`demo/paper_scale_ompl_simplified_handover_vs_bc.mp4`](demo/paper_scale_ompl_simplified_handover_vs_bc.mp4)
- 完整报告：[`rl_repro/runs/paper_scale_ompl_simplified/REPORT.md`](rl_repro/runs/paper_scale_ompl_simplified/REPORT.md)

**偏差说明**：论文精确损失系数（`q_coef=1.0`、无 BC 预热）在本实现里会发散/
学不动；最终用 BC 预热 30k + `bc_coef=0.05` + `q_coef=0.001` + `q_clip=1.0`。
把 BC 预热加到 100k 时 BC 反而降到 79.7%，所以采用 30k。之前的
RRT-Connect 专家替代版和 BIT\* 未简化版保留在下面作为对照。

### 对照：RRT-Connect 专家替代版（5M，99.3%）

**9900 条 demo、500×10×5×200 = 5,000,000 次更新完整跑完**，RTX 4090 +
CUDA graph（约 0.8 ms/update）。为抑制 DDPG 的 Q 过估计，加了 target Q
裁剪到 [-1, 1]（本 MDP 的回报本身就在此范围）。

| 指标（300 seeds） | best（epoch 20） | last（epoch 500） |
| --- | --- | --- |
| 成功率 | **99.3%** | 91.0% |
| 位置残差 | **0.42 mm** | 0.63 mm |
| 姿态残差 | **0.38°** | 0.56° |
| 碰撞回合 | 2 | 27 |
| 单步推理 | 0.139 ms | 0.133 ms |

论文仿真 97%；best 99.3%，残差低于 1 mm / 5° 判据。

- 交接视频（best）：[`demo/paper_scale_final_handover.mp4`](demo/paper_scale_final_handover.mp4)
- 交接视频（last epoch 500）：[`demo/paper_scale_final_handover_last.mp4`](demo/paper_scale_final_handover_last.mp4)
- RL vs BC：[`demo/paper_scale_final_handover_vs_bc.mp4`](demo/paper_scale_final_handover_vs_bc.mp4)
- 完整报告：[`rl_repro/runs/paper_scale_final/REPORT.md`](rl_repro/runs/paper_scale_final/REPORT.md)

**偏差说明**：论文精确损失系数（`q_coef=1.0`、无 BC 预热）在本实现里会发散/
学不动；最终用 BC 预热 + `bc_coef=0.05` + `q_coef=0.001` + `q_clip=1.0`。
之前不含 Q-clip 的发散记录保留在 `rl_repro/runs/paper_scale/`，作为对照。


### RL 轨迹 retarget 到 robosuite 双臂物理场景（方案 A）

`demo/rl_replay_two_arm.py` 把 6-DoF RL 策略的 8 步轨迹 retarget 到 robosuite 双臂场景：

- 给出臂抓取/提起/递交、接收臂粗接近：脚本；
- 接收臂最后 **8.34 mm / 1.67°** 的精细换手轨迹：来自 `rl_steps.csv` 的 RL 动作；
- 结果：`success=True`、reward 1.272；robot0↔robot1 **0 步**、针与机器人非指垫 **0 步**、针↔桌穿模 **0.000 mm**；
- 视频：`demo/rl_replay_two_arm.mp4`，关键帧：`demo/media/rl_replay_two_arm_sheet.png`。

当前 **OMPL 策略**的实际尺寸针物理 replay（推荐：固定步数播放 + 最终 settle）：
[`demo/curved_needle_ompl_handover_fast.mp4`](demo/curved_needle_ompl_handover_fast.mp4)

- 每个 RL 路点固定播放 **8 步**，最后精确 settle 到抓取目标；
- 总时长 **38.15 s**（原严格逐路点版 50.45 s）；
- 接收臂的 RL 段从 17.0 s 降到 **4.4 s**，最终 settle 0.25 s；
- `success=True`、reward 1.259；robot0↔robot1 **0 步**、针与机器人非指垫 **0 步**、
  针↔桌穿模 **0.000 mm**；可见几何最小间隙 **0.884 mm**。

```bash
cd /home/tiger/Documents/robosuite/out
MUJOCO_GL=egl ../.venv/bin/python ../demo/rl_replay_two_arm.py \
  --actions ../rl_repro/runs/paper_scale_ompl_simplified/rl_steps.csv \
  --grasp-offset-mm 1.5 --waypoint-fixed-steps 8 \
  --video --video-width 1280 --video-height 960
```

原严格逐路点版（每点 1.2 mm / 3° 收敛，50.45 s，间隙 0.989 mm）：
[`demo/curved_needle_ompl_handover.mp4`](demo/curved_needle_ompl_handover.mp4)

- 接收端握点沿针身向针尖方向偏 **1.5 mm**，给给出臂让位（仍在针上、位姿容差内）；
- `success=True`、reward 1.259；robot0↔robot1 **0 步**、针与机器人非指垫 **0 步**、
  针↔桌穿模 **0.000 mm**；可见几何最小间隙 **0.989 mm**；
- 11 步 RL 动作，总位移 8.59 mm / 1.55°；
- 预览：`demo/media/curved_needle_ompl_handover_sheet.png`、`.gif`。

```bash
cd /home/tiger/Documents/robosuite/out
MUJOCO_GL=egl ../.venv/bin/python ../demo/rl_replay_two_arm.py \
  --actions ../rl_repro/runs/paper_scale_ompl_simplified/rl_steps.csv \
  --grasp-offset-mm 1.5 --video --video-width 1280 --video-height 960
```

**说明**：这是 6-DoF 策略的 **retargeted replay**（粗接近脚本、精细段 RL），不是重新训练的
14 维策略；论文原始复现仍是 6-DoF 模型。

## 当前状态（重要）

| 项目 | 状态 |
| --- | --- |
| 拉取 robosuite master 源码 | ✅ 完成（GitHub 直连被网络阻断，改用 gh-proxy 镜像）|
| Python 环境 + MuJoCo + EGL 无头渲染 | ✅ 完成并验证 |
| Franka 双臂交接跑通 | ✅ `_check_success()=True`，reward=1.0，6/6 随机种子成功 |
| Dockerfile / docker-compose / entrypoint | ✅ 已写好，但**未在本机执行**（本机无 Docker） |
| ROS 2 Humble（rootless tarball） | ✅ 已安装；`ros2_ws` 构建成功；节点/服务调用验证（reward=1.000） |
| ROS 2 Humble 桥接节点 | ✅ 代码与包结构完成；本机 rootless 环境已跑通 |

**为什么 Docker 没有在本机实际运行**：本次任务的执行环境本身是一个受限容器
（`/proc/1/cgroup` 为 `0::/`、根文件系统 overlay、hostname 为哈希串），没有
`docker` 可执行文件、没有 `/var/run/docker.sock`、`sudo` 需要未知密码，且内核
禁用了用户命名空间、`/sys/fs/cgroup` 只读，因此无法在此沙盒内安装或启动 Docker。
作为替代，代码已经在本机 **原生环境** 中完整跑通并产出视频；ROS 2 Humble 已用
官方二进制 tarball 在本机 rootless 配置并验证（见 §3）。Docker 配置已就绪，但需
在有 Docker 的机器上执行。

## 目录结构

```
.
├── robosuite-master/            # 从 GitHub master 拉取的 robosuite 源码（v1.5.2）
├── demo/
│   ├── franka_handover.py       # 主程序：双臂交接脚本控制器
│   ├── franka_handover.mp4      # 已录制的成功演示
│   ├── media/                   # 关键帧截图
│   ├── calibrate_grasp.py       # 抓取高度标定（开发用）
│   ├── probe_env.py             # 环境/几何探针（开发用）
│   ├── probe_grasp.py           # 抓取几何探针（开发用）
│   ├── sweep_grasp.py           # 抓取参数扫描（开发用）
│   └── probe_handover.py        # 交接阶段诊断（开发用）
├── docker/
│   ├── Dockerfile               # ros:humble + MuJoCo 3.3.7 + robosuite + EGL
│   ├── docker-compose.yml       # GPU 直通、demo / ros2 两个服务
│   └── entrypoint.sh
├── ros2_humble/                 # 官方 ROS 2 Humble tarball + 本地 sysroot（rootless）
├── ros2_ws/                     # ROS 2 包 + env_ros2.sh/setup_ros2.sh/build_ros2.sh
├── ros2_ws/src/robosuite_handover/
│   ├── package.xml
│   ├── setup.py / setup.cfg
│   ├── launch/handover.launch.py
│   ├── robosuite_handover/handover_node.py   # ROS 2 桥接节点
│   └── test/test_demo_import.py
├── scripts/setup_native.sh      # 原生环境一键安装
└── .venv/                       # 本机已创建并验证的 Python 环境
```

## 1. 本机原生运行（已实际验证）

```bash
cd /home/tiger/Documents/robosuite
source .venv/bin/activate          # 已存在；重建可运行 scripts/setup_native.sh

# 无头运行，只打印阶段日志与最终判定
python demo/franka_handover.py

# 同时录制视频
python demo/franka_handover.py --video demo/franka_handover.mp4
```

预期输出末尾：

```
final: arm0_grasp_any=False arm1_grasp_handle=True hammer_height=0.3043
robosuite _check_success()=True reward=1.0000
RESULT: SUCCESS reward=1.000 frames=530
```

环境变量（脚本内已默认设置，可覆盖）：

```bash
export MUJOCO_GL=egl              # 无头 GPU 渲染；没有 EGL 时可试 osmesa
export MUJOCO_EGL_DEVICE_ID=0     # 指定使用哪块 GPU
```

一键重建原生环境：

```bash
./scripts/setup_native.sh
# 若 pypi.org 慢，可指定镜像：
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple ./scripts/setup_native.sh
```

## 2. Docker 运行（配置完成，需在 Docker 主机执行）

前置条件：NVIDIA 驱动 + `nvidia-container-toolkit`，且 Docker 支持 `--gpus`。

```bash
cd /home/tiger/Documents/robosuite

# 构建镜像（首次会下载 ROS 2 Humble 与 Python 依赖）
docker build -f docker/Dockerfile -t robosuite-franka-handover .

# 运行无头交接，视频写到 ./out/franka_handover.mp4
docker run --gpus all --rm \
  -v "$PWD/out:/workspace/out" \
  robosuite-franka-handover demo --video /workspace/out/franka_handover.mp4

# 或使用 compose（会同时挂载 demo 与 out）
mkdir -p out
docker compose -f docker/docker-compose.yml run --rm robosuite-handover
```

镜像内容：

- 基础镜像 `ros:humble`（Ubuntu 22.04 / Python 3.10 / ROS 2 Humble）
- MuJoCo **3.3.7**（robosuite `setup.py` 要求 `>=3.3,<3.10`；3.10 改了 `mj_fullM`，会
  破坏 `controllers/parts/controller.py`）
- EGL/GL 运行库（`libegl1`、`libgl1`、`libglvnd0` 等），默认 `MUJOCO_GL=egl`
- robosuite master 源码（`pip install --no-deps` 安装）
- `ros2_ws` 已用 `colcon build` 构建

> 注意：`quadprog` 在 Python 3.11 上无预编译 wheel 且源码编译失败；它只被
> `mink` 示例（GR1 全身 IK）使用，核心 `TwoArmHandover` 不需要，因此镜像与原生
> 环境均跳过 `mink/qpsolvers`。

## 3. ROS 2 接口

启动节点（Docker 内）：

```bash
docker compose -f docker/docker-compose.yml run --rm ros2
# 等价于容器内：source /opt/ros/humble/setup.bash
#               ros2 run robosuite_handover handover_node
```

或者交互式进入容器后手动调用：

```bash
ros2 run robosuite_handover handover_node &
ros2 service call /robosuite/run_handover std_srvs/srv/Trigger
# response:
#   success=True
#   message='handover success=True reward=1.000 frames=...'
```

节点接口：

| 类型 | 名称 | 说明 |
| --- | --- | --- |
| `std_srvs/Trigger` | `robosuite/run_handover` | 执行一次完整交接，返回是否成功 |
| `sensor_msgs/JointState` | `robosuite/joint_states` | 双臂 7 关节 + 2 夹爪的位置/速度，每仿真步发布 |
| `sensor_msgs/Image` (rgb8) | `robosuite/agentview/image` | `agentview` 相机画面 |
| `geometry_msgs/PoseStamped` | `robosuite/hammer_pose` | 锤子真值位姿（`world` 系）|

参数：`seed`（默认 7）、`video_path`（为空则不录像）、`verbose`。
launch：`ros2 launch robosuite_handover handover.launch.py`。

### 本机 rootless ROS 2 Humble（已配置并验证）

本机没有 sudo/Docker，因此 ROS 2 使用**官方 Humble 二进制 tarball**
（Ubuntu 22.04）解压到 `ros2_humble/ros2-linux`；缺失的 `libspdlog/libfmt/libtinyxml2`
放在本地 `sysroot`，`lark/colcon/netifaces/imageio` 用 `pip --user` 安装。

```bash
cd /home/tiger/Documents/robosuite
source ros2_ws/setup_ros2.sh
ros2 node list
ros2 run robosuite_handover handover_node --ros-args \
    -p seed:=7 -p video_path:=/tmp/ros2_handover.mp4
# 另一个终端
ros2 service call /robosuite/run_handover std_srvs/srv/Trigger
# response: success=True
# message='handover success=True reward=1.000 frames=530'
```

- 重新构建：`bash ros2_ws/build_ros2.sh`
- 详细说明/排错：`ros2_ws/README.md`
- 验证视频：`demo/ros2_handover.mp4`
- 注意：这个节点桥接的是**脚本版 Franka 锤子交接**，不是实际尺寸针/6-DoF RL；
  要跑那些需要扩展节点。使用干净的 shell（不要激活 conda），因为 tarball 的
  `rclpy` 是针对系统 Python 3.10 构建的。

## 4. 交接算法与场景说明

### 4.1 为什么改了场景布局

robosuite master 的 `TwoArmHandover` 默认把桌子中心放在 `y=-0.45`，而两台臂的基座
对称放在 `y=±0.81`，1 号臂到锤子的距离约 **1.26 m**，超过 Panda 约 0.855 m 的臂展，
物理上够不到。`demo/franka_handover.py` 里用子类 `CenteredHandover` 做了两处修正：

1. `table_offset = [0, 0, 0.8]`，桌子居中；
2. 两臂基座改为 `y=±0.5`，保持 `±90°` 对向。

这样两臂到桌面中心均约 0.5 m，交接空间充足。

### 4.2 控制器

- 每台臂用默认 `OSC_POSE`（6 维位姿增量 + 1 维夹爪），总 action 维度 14。
- 位置增量在机械臂 **基座坐标系** 下给出：脚本把世界系误差用 `R_base^T` 变换后再
  乘比例增益并裁剪到 `[-1, 1]`。
- 抓取点不是写死坐标，而是沿锤柄当前 3D 轴（`hammer_quat` 的局部 +z）按柄长比例
  取点，因此能适应锤子姿态倾斜；下降高度失败时会自动重试。
- 流程：0 号臂抓锤头一侧 → 提起 → 搬到两臂之间 → 1 号臂抓自由端 → 0 号臂松开并
  后退 → 1 号臂抬高保持 → 用 robosuite 官方 `_check_success()` 判定。

为消除 robosuite 每回合随机化锤柄长度/半径导致的接触差异（短柄粗柄时会滑到指节
碰撞体上、接触不到指垫），演示中把锤子固定为
`handle_length=0.21 m, handle_radius=0.017 m`，便于稳定复现。

## 5. 依赖版本（已验证组合）

| 包 | 版本 | 说明 |
| --- | --- | --- |
| Python | 3.11（原生）/ 3.10（Docker）| |
| numpy | 1.26.4 | 需 `<2` 以兼容 numba |
| mujoco | 3.3.7 | **必须 `<3.10`** |
| scipy | 1.13.1 | |
| numba / llvmlite | 0.60.0 / 0.43.0 | |
| opencv-python-headless | 4.10.0.84 | 无 GUI 依赖 |
| imageio / imageio-ffmpeg | 2.35.1 / 0.5.1 | 录像 |
| robosuite | 1.5.2（master）| `pip install --no-deps -e robosuite-master` |

## 6. 验证结果

原生环境、RTX 4090、无头 EGL 渲染：

```
seed 7  → SUCCESS reward=1.000
seed 3  → SUCCESS reward=1.000
seed 42 → SUCCESS reward=1.000
seed 1  → SUCCESS reward=1.000
seed 2  → SUCCESS reward=1.000
seed 11 → SUCCESS reward=1.000
```

关键帧见 `demo/media/`：
`centered_layout.png`（初始布局）、`handover_1_lift.png`（提起）、
`handover_2_both_grasp.png`（双方夹持）、`handover_3_release.png`（0 号臂松开）、
`handover_4_arm1_holds.png`（1 号臂独立持住）。

## 7. 常见问题

- **`Offscreen framebuffer is not complete`**：EGL 上下文创建失败。确认 GPU 可用，
  换一块 GPU（`MUJOCO_EGL_DEVICE_ID=1`），或降低 `camera_heights/widths`。
- **`No module named typing_extensions` / `glfw`**：MuJoCo 的 Python 依赖缺失，
  重新执行 `scripts/setup_native.sh`。
- **`mj_fullM` 相关报错**：MuJoCo 版本 ≥3.10，安装 `mujoco==3.3.7`。
- **`quadprog` 编译失败**：本任务不需要 `mink/qpsolvers`，按本 README 的安装方式
  跳过即可。
- **GitHub 无法直连**：源码已随仓库放在 `robosuite-master/`，无需再联网拉取；
  如需重新拉取可用 `https://gh-proxy.com/https://github.com/ARISE-Initiative/robosuite/archive/refs/heads/master.tar.gz`。
