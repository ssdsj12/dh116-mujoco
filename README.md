# DH116 双手柔性线缆抓取

用两只 DH116 灵巧手在 MuJoCo 中抓取、抬升并保持一根柔性线缆。Pinch、Tripod 和 Power 共用 Teacher 策略，按抓法分别采样和验收。默认联合训练使用 SuperMimic 风格的世界模型，另有 PPO 入口。视觉 Student 通过行为克隆（BC）和 DAgger 从 Teacher 学习。

![Power 初始姿态的同步双目图像，左目在左，右目在右](outputs/stereo-init1-640/power-stereo.png)

## 模型和验证进度

- 标称线缆长 1 m、半径 5 mm，在联合任务中分为 40 段。标称弯曲刚度 EI 为 0.009 N·m²，Pinch 的泛化用例可调整刚度、摩擦、半径和放置姿态。
- 固定双目沿用 init1 的光学标定。每眼原生 640×480，基线 80 mm，水平视场角 86°。训练、评估和实时 Student 都使用完整 RGB 图像。相机的位置由支架上的标称线缆中心换算。[相机标定](configs/cameras/student_stereo.json)
- 在种子 116 的脚本控制验证中，Power 离架连续保持约 5.01 秒，Pinch 和 Tripod 未通过该次验收。这是单种子结果。学习策略的成功率需独立评估。[三抓法实测记录](outputs/three-grasp-1m-ei-0p009)
- 全分辨率 Student 已完成小规模训练链路检查，BC 和 DAgger 各使用 24 对图像。该检查覆盖三种抓法；完整蒸馏和成功率验收仍待完成。[Student 验证记录](outputs/student-native-640-check/check.json)

## 环境安装

在 Linux 下使用 Python 3.10。服务器训练使用 NVIDIA GPU 和 EGL。请先安装与本机 CUDA 驱动匹配的 PyTorch。以下命令在仓库根目录执行。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD" MUJOCO_GL=egl
python scripts/verify_grasp_modes.py
```

运行环境可直接读取仓库中的 DH116 网格、MJCF 和 OakInk 抓姿先验。重新提取先验时另行准备 OakInk-Shape 数据集。

## 实时查看

```bash
python scripts/live_web_viewer.py
```

浏览器打开 `http://localhost:8765`。远程服务器可通过 SSH 转发 8765 端口。双目画面左右并排，查看器内可切换三种抓法及策略。内置查看器使用历史 20 维 PPO 和 Student 权重；联合任务训练的 Student 使用 24 维动作。

## 运行

```bash
python -m wire_pipeline.train_teacher --algorithm supermimic --grasp multi \
  --device cuda --n-envs 18 --updates 100 --windows 32 --output outputs/sm-run
```

每次更新收集连续的 MuJoCo 转移，拟合状态、奖励和终止预测，再通过四步预测更新策略。输出目录须为新目录。其中 `latest.pt` 包含策略、世界模型、优化器和回放数据，`evaluation.json` 保存独立初态上的整局指标。

```bash
python -m wire_pipeline.train_teacher --algorithm supermimic --grasp multi \
  --device cuda --n-envs 18 --windows 32 --updates 110 \
  --resume outputs/sm-run/latest.pt --output outputs/sm-continued

python -m wire_pipeline.distill_student --teacher outputs/sm-run/latest.pt \
  --bc-eps-per-mode 10 --dagger-rounds 2 --dagger-eps-per-mode 5
```

## 三种抓法联合训练

新建的 `--grasp multi` SuperMimic 训练默认使用 `--task-profile joint_retention`。18 个 MuJoCo 环境按 Pinch、Tripod、Power 各分配 6 个。每次更新按抓法均匀采样，三种抓法共用策略、世界模型、价值网络及一个检查点。环境总数可设为 3 的正整数倍。Pinch 环境按回合轮换六种训练线缆，Power 环境按包握几何独立锁定左右手。

策略观察包含抓法标记、各手有效指垫与掌面载荷和当前动作权限。Pinch 要求两指同高对握。Tripod 要求三指同时对向承载，夹稳后开始抬升。Power 要求先抓的手维持腕指目标，让另一只手探索。训练和验收均使用本地标定的抓姿。每回合最长 30 秒，物理检查频率为 480 Hz。

`training.jsonl` 记录每种抓法的实际采样配额。`evaluation_by_grasp.json` 汇总各自通过数和回合数。`evaluation.json` 给出每个回合的净抬升、合规抓型下的抬升、连续保持时间和成功标记。每个评估种子覆盖 Pinch 的标称场景和三个留出场景、Tripod 标称场景，以及 Power 的双手并行探索场景。Pinch 与 Tripod 要求完全离架、净升至少 30 mm、滑移不超过 0.5 mm 并连续保持 5 秒。Power 以双手包握线缆并连续离架保持 5 秒作为成功条件。

## 泛化 Pinch

单独指定 `--grasp pinch` 默认使用 `pinch_general`。泛化 Pinch 保留 24 维动作顺序。接近阶段使用拇指和食指的 6 个坐标、两只手的世界 XYZ 平移及各自的局部 X 俯仰，共 14 个坐标。夹稳后冻结腕部 XY 和俯仰，按共同的 Z 增量抬升。失载后恢复纠偏。

同一对预抓姿标定随线缆的粗定位旋转和平移，复位带位置和姿态误差。当前 Teacher 使用带误差的仿真粗定位初始化，策略读取 MuJoCo 观测。双目 Student 使用 24 维动作输出，BC 与 DAgger 在训练场景中采样，评估使用留出场景。视觉粗定位与部署须单独验证。

用实测有效指腹接触评估左右手各自的拇指和食指。两指需位于局部线缆相对侧面，同高误差最多 1.5 mm、沿轴向偏差最多 0.4 倍半径、横向离轴至少 0.7 倍半径。指腹法向需接近水平向内，且每指至少 90% 的目标指腹载荷符合几何条件。接触满足上述条件及载荷守卫的物理步才计入夹稳与保持。

默认 6 个环境覆盖训练中的线缆规格、位置、偏航、摩擦和刚度组合。世界模型接收每局固定的半径、摩擦与弯曲刚度参数。评估使用训练之外的 3 套组合和独立初态，记录单手水平对握、双手连续夹稳、合规离架抬升和最终成功。

```bash
python -m wire_pipeline.train_teacher --algorithm supermimic --grasp pinch \
  --task-profile pinch_general --n-envs 6 --updates 100 --windows 32 \
  --device cuda --eval-episodes 2 --output outputs/pinch-general-run
```

## init1 任务

可用 `--task-profile init1` 显式选择原有三抓法任务。参考 GitHub `init1` 提交 `bac787f34f9b1a25d094a89a825c7cfa5c45f6b5`。配置记录三抓法的来源 SHA、左右手近线腕姿、初始关节角和闭合目标。复位时先让 1.0 m 线缆在 MuJoCo 支架上稳定，再把左右手放到对应线缆站位的近线姿态。左手在 −Y，右手在 +Y。非参与指锁在各自参考初态。

Teacher 外部动作按 init1 的顺序输出 24 维，依次是双手 12 个主动指、两腕世界 XYZ 平移、两腕局部 XYZ 旋转。`init1` 锁定两腕 XY 和旋转，三抓法分别开放 8、10、14 个坐标，由现有 20 个 MuJoCo 执行器执行。物理 480 Hz，控制 60 Hz，每回合最多 600 窗。

使用实测 MuJoCo 指垫载荷、接触法线和支撑力。Pinch 计算拇指与食指均载，Tripod 计算拇、食、中指的 2:1:1 载荷分配，Power 检查五指和掌面接触的对向承载。奖励包含双手均载、接近、接触、支撑卸载、抬升和保持的进度。课程按双侧带载、稳定对向承载、离架 5 mm 和离架 15 mm 分级。连续对向承载 96 个物理步后，锁存指角并允许 ±0.04 rad 微调，两个手腕共享向上位移。失载后回到独立 Z 控制。

最终成功要求双侧夹稳、完全脱离桌面与支架、线缆中位高度和最低点均净升至少 30 mm、固定线缆站位的掌内滑移不超过 0.5 mm，连续保持 5 s。评估分别记录左右带载步数、连续夹稳物理步、净抬升和连续离架保持时间。MuJoCo 使用本地接触几何、离散线缆和观测；官方 Isaac Sim/DeformX 的 SDF、371 维观测和权重有独立的运行时合同。

旧 SuperMimic 运行可显式选择 `--task-profile grasp_lift`。从旧检查点恢复且省略该参数时，入口会沿用检查点的旧任务配置。

原有 PPO 和 Student 权重继续使用旧 MuJoCo 任务配置。原有 PPO 训练及 OakInk 重定向入口如下。

```bash
python -m wire_pipeline.train_teacher --algorithm ppo --n-envs 16 --total-steps 262144
python scripts/retarget_oakink_to_dh116.py --side left
```

## Power 单手保持与另一只手探索

单独训练 Power 默认使用 `power_retention`，联合训练使用 `joint_retention`。两只张开的手同时竖直下探，各自到掌后屈指。实际指节、指垫和掌内缘在每根手指的平面内围出一个区域。每个物理检查步都用线缆的实际中心线求交。拇指对掌并屈曲、四指屈曲，且线缆穿过至少两根不同手指围出的区域，才开始累计包握时间。连续 0.20 秒后固定这只手的伺服目标，另一只继续探索。脱出即解除该手的固定。双手包握后允许共同上提。线缆完全脱离支架和桌面并在两手内连续保持 5 秒即通过；净抬升单独记录。Power 策略观察、奖励、锁定和成功均使用几何信号。力数据仅用于物理模拟及日志诊断。

Power 场景的支架及起始线缆一起抬高 75 mm，使指尖具有桌面上方的卷曲空间。整根手指、掌面、支架和线缆参与碰撞，分开的手指之间以及远端指节与掌面也参与碰撞。关节连接处保留装配排除。Power 指关节伺服设有力矩上限。碰撞面使用 0.9 mm 的接触 margin，日志中的 `peak_penetration_mm` 是参与碰撞表面的最大负距离。单回合中出现超过 0.5 mm 的重叠即失去成功资格。

脚本默认双手同时探索。`--first-hand left` 和 `--first-hand right` 用于复现历史顺序及载荷基线。旧检查点使用它保存的任务版本。
```bash
python -m scripts.verify_carry --grasp power --seed 116
python -m wire_pipeline.train_teacher --algorithm supermimic --grasp power
```

## 目录

| 路径 | 内容 |
|---|---|
| `wire_pipeline/` | 场景、环境、Teacher 训练和 Student 蒸馏 |
| `configs/tasks/init1_reference.json` | 对齐用的抓取姿态和上游 SHA |
| `scripts/` | 环境验证、抓取测试、重定向与实时查看器 |
| `resources/manufacturer/` | 实际加载的左右 DH116 MJCF 和 STL |
| `scenes/`、`data/` | 双手场景、预检图和 OakInk 抓姿先验 |
| `checkpoints/`、`outputs/` | 已有权重、视频及各次训练和评估输出 |
| `OakInk/`、`third_party/` | 已安装的 OakInk 和 MANO 工具依赖 |

