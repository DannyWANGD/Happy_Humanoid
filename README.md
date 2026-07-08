# Happy Humanoid

面向 **Unitree G1 + Isaac Lab** 的交互式闭环智能体系统。

一句话：用户输入中文任务，系统生成技能计划，控制 Isaac 中的 G1 行走，并根据状态反馈完成评价、修正和日志回放。

## 答辩展示只需要跑什么

先进入项目根目录：

```bash
cd /home/ubt2204/Desktop/Happy_Humanoid
```

不要在 `~` 目录直接执行 `bash scripts/run_interactive.sh`，因为 `scripts/...` 是相对于当前目录的路径。

如果是为了完整汇报展示，**优先只跑这一个入口**：

```bash
bash scripts/run_interactive.sh --gui
```

如果想自动串联三项展示任务和一次日志回放，可以跑：

```bash
bash scripts/run_demo_suite.sh --gui
```

如果你当前不想先 `cd` 到项目目录，也可以用绝对路径启动：

```bash
bash /home/ubt2204/Desktop/Happy_Humanoid/scripts/run_interactive.sh --gui
```

启动后在控制台依次输入下面 3 类任务即可：

```text
向前走10步停下
先慢速向前走，如果速度超过1m/s就立即减速，然后停止
走到绿色标点，过程中注意避开红色的箱子
```

它们分别展示：

| 输入任务 | 展示重点 | 对应题目要求 |
|---|---|---|
| `向前走10步停下` | Isaac GUI 中 G1 真实行走，CLI 输出计划和指标 | 基础任务 |
| `先慢速向前走，如果速度超过1m/s就立即减速，然后停止` | Critic 检测超速，生成 repair plan | 进阶任务 |
| `走到绿色标点，过程中注意避开红色的箱子` | 生成绿色目标、红色障碍标记、waypoint 绕障 | 高级任务 |

展示过程中重点看两处：

- **Isaac GUI**：机器人是否真实走动、转向、靠近目标。
- **命令行输出**：`PLAN`、`AFFORDANCE`、`STATE`、`CRITIC`、`REPAIR`、`SUMMARY`。
  进阶任务中 `peak_speed` 表示曾经触发过的峰值速度，`final_speed` 表示修正后的最终速度。

如果只是想快速检查闭环逻辑，不打开 Isaac GUI，可以跑：

```bash
bash scripts/run_demo_suite.sh --backend fallback --no-gui
```

这条命令不展示真实机器人运动，但会完整展示计划、执行、超速修正、绕障评价和 replay。

提交或录屏前建议跑一次：

```bash
bash scripts/preflight_check.sh
```

它会检查单元测试、fallback 全流程演示，以及 checkpoint/logs/.vscode 大文件是否被 `.gitignore` 正确排除。

如果想同时看“按题目评分项是否就绪”和“真实 Isaac GUI 是否可录制”，运行：

```bash
bash scripts/score_audit.sh
```

已验证过的短 GUI smoke 命令如下。它会打开 Isaac Sim GUI，加载 G1 policy，行走 60 step 后自动退出：

```bash
bash scripts/run_isaac_smoke.sh --gui \
  --task Isaac-Velocity-Flat-G1-v0 \
  --checkpoint .pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt \
  --policy-format rsl-rl \
  --vx 0.3 \
  --steps 60
```

生成提交用源码包：

```bash
bash scripts/package_submission.sh
```

## Isaac GUI 启动前检查

真实 Isaac G1 模式需要 `env_isaaclab` 能看到 CUDA。你的普通终端里 `nvidia-smi` 如果已经正常显示 GPU，就不要先动驱动或执行 sudo 修复脚本，直接在项目目录启动 GUI 演示即可：

```bash
cd /home/ubt2204/Desktop/Happy_Humanoid
bash scripts/run_interactive.sh --gui
```

如果 GUI 启动失败，或者脚本提示当前 Python 环境看不到 CUDA，再运行下面的诊断命令：

```bash
bash scripts/check_isaac_env.sh --strict-cuda
```

其中 `torch.cuda.is_available()` 应该是 `True`。如果启动时看到：

```text
[ERROR] env 'env_isaaclab' cannot see a usable CUDA device.
```

说明当前 `env_isaaclab` 这个 Python 环境不能跑真实 Isaac GUI。此时先不要急着改系统驱动，可以先确认你是不是在项目目录、是否通过项目脚本启动、是否使用了正确的 conda 环境。需要临时演示闭环逻辑时，可以切到 fallback：

```bash
bash scripts/run_interactive.sh --backend fallback --no-gui
```

只有当普通终端的 `nvidia-smi` 也失败，或者诊断里明确显示 `/dev/nvidiactl`、`/dev/nvidia0` 缺失时，才考虑执行下面这个兜底脚本：

```bash
bash scripts/fix_nvidia_devices.sh
```

该脚本会请求 sudo 密码，执行 `nvidia-modprobe` 并自动复查。正常情况下不需要运行它；需要手动复查时再运行：

```bash
bash scripts/check_isaac_env.sh --strict-cuda
```

## 当前能实现的效果

项目目前能完成三层能力：

1. **基础动作执行**
   - 站立/保持稳定
   - 向前行走并停止
   - 左转并停止
   - 以上三类基础任务已在真实 Isaac headless 流程中验证通过

2. **闭环智能体**
   - 中文任务解析为 JSON skill plan
   - 执行前做安全和可行性评分
   - 执行后读取位置、姿态、速度、碰撞等状态
   - Critic 判断成功/失败
   - 失败时自动生成修正计划

3. **目标与障碍任务**
   - 在 Isaac 中生成绿色目标点和红色障碍标记
   - 根据目标/障碍位置生成 waypoint
   - 控制 G1 朝目标行走，并输出目标距离、路径长度、碰撞情况等指标
   - 当前红箱用于可视化与几何安全距离约束，不作为 PhysX 刚体碰撞箱参与接触求解

## 最推荐的演示流程

### 1. 启动交互系统

```bash
bash scripts/run_interactive.sh --gui
```

默认配置：

- 后端：`isaac`
- 环境：`flat`
- GUI：开启
- 底层策略：Isaac Lab G1 + RSL-RL checkpoint

### 2. 展示基础任务

输入：

```text
向前走10步停下
```

应看到：

- GUI 中 G1 向前行走并停止。
- CLI 输出 `walk_steps -> stop`。
- 最终输出距离、步数、速度、碰撞次数等指标。

### 3. 展示进阶闭环修正

输入：

```text
先慢速向前走，如果速度超过1m/s就立即减速，然后停止
```

应看到：

- 系统先生成初始计划。
- Critic 检测速度约束。
- 如果超限，输出 `REPAIR`。
- 系统重新执行更安全的计划。

### 4. 展示高级绕障任务

输入：

```text
走到绿色标点，过程中注意避开红色的箱子
```

应看到：

- Isaac 中出现绿色目标和红色障碍。
- CLI 输出目标、障碍和 waypoint 信息。
- G1 朝绿色目标行走。
- 最终输出 `target_distance`、`collision`、`path_length`、`min_obstacle_distance`、`peak_speed` 等指标。

### 5. 回放最近一次日志

输入：

```text
:replay latest
```

用于展示智能体的完整闭环过程：

```text
用户输入 -> 计划 -> 可行性评分 -> 执行状态 -> Critic 判断 -> 修正 -> 最终结果
```

## 常用控制台命令

```text
:backend isaac       切换到真实 Isaac 后端
:backend fallback    切换到轻量 fallback 后端
:env flat            使用平地 G1 环境
:env rough           使用崎岖地形 G1 环境
:gui on              打开 Isaac GUI
:gui off             关闭 Isaac GUI
:examples            查看示例任务
:replay latest       回放最近一次日志
:quit                退出
```

## 不一定要在答辩现场跑的命令

这些命令用于检查环境或单独调试，**不是完整展示必须执行的步骤**。

运行测试：

```bash
python -m pytest tests/
```

列出 Isaac Lab 中的 G1 任务：

```bash
bash scripts/isaac_list_g1_envs.sh
```

Isaac smoke test：

```bash
bash scripts/run_isaac_smoke.sh --task Isaac-Velocity-Flat-G1-v0
```

单任务 Isaac GUI 演示：

```bash
bash scripts/run_isaac_closed_loop.sh --gui --hold-open --goal "向前走10步停下"
```

无 Isaac 的稳定兜底演示：

```bash
bash scripts/run_basic.sh
bash scripts/run_advanced.sh
bash scripts/run_obstacle.sh
```

## LLM / Codex 是否必须启用

**不是必须。**

默认情况下系统使用规则式 fallback planner，保证答辩现场稳定。

如果想调用本机配置好的 Codex / OpenAI-compatible 模型，可以加：

```bash
bash scripts/run_interactive.sh --gui --use-llm
```

模型调用失败时会自动回退到 fallback planner，不会影响演示。

## 功能实现方式

整体链路如下：

```text
中文自然语言任务
  -> Planner 生成 JSON 技能计划
  -> Safety / Affordance 判断动作是否安全可行
  -> Skill 调用 Isaac G1 后端
  -> RSL-RL policy 输出关节动作
  -> Isaac Sim 执行物理仿真
  -> StateObserver 读取机器人状态
  -> Critic 判断是否完成任务
  -> 失败时生成 repair plan
  -> JSONL 日志保存并支持 replay
```

关键设计：

- LLM/Planner 只负责高层技能计划，不直接控制电机。
- G1 真实行走由 Isaac Lab velocity 环境和 RSL-RL checkpoint 完成。
- Safety/Critic 负责把任务要求转成可检查指标。
- fallback 后端保证没有 Isaac 或现场不稳定时仍能展示闭环逻辑。

## 代码结构

```text
src/happy_humanoid/
  agent/        Planner、LLM client、Critic、计划 schema
  control/      技能封装、安全守卫、可行性评分
  isaac/        Isaac Lab G1 后端、policy、状态提取
  interactive/  交互式控制台
  tasks/        任务运行器、评价器、任务库
  utils/        日志、指标、回放工具

scripts/        常用运行脚本
configs/        机器人、任务、安全阈值配置
docs/           项目完整实现说明
tests/          单元测试
```

## 交付文档

```text
docs/Happy_Humanoid_完整说明.md
```

这份文档已经合并了原来的交付路线、设计报告、实验结果、评分自查、答辩思路和下一步计划。后续只维护这一份，避免多个文档之间互相重复或状态不一致。

## 项目亮点

- 不是固定动作播放器，而是 `计划 -> 执行 -> 观察 -> 评价 -> 修正` 的闭环系统。
- 支持现场中文交互输入。
- Isaac GUI 中可以看到 G1 真实运动。
- 进阶任务能展示失败检测和自动修正。
- 高级任务能展示目标点、障碍物和 waypoint 绕障。
- 每次运行保存日志，方便答辩时回放智能体决策过程。
