# Happy Humanoid

基于 Isaac Lab / Isaac Sim 思路的人形机器人闭环智能体控制课程项目。

项目目标是让代码智能体根据自然语言任务生成结构化计划，调用 Unitree G1
技能库执行动作，并从仿真状态中自动诊断、修正和重规划。

## 当前能力

- Isaac 系列项目结构和配置文件。
- 可运行的 fallback 数字孪生后端，用于在未安装 Isaac Lab 时验证闭环逻辑。
- 真实 Isaac Lab G1 后端接口：通过 `isaaclab.sh -p` 创建 G1 velocity 环境、写入速度命令、执行 step、提取统一 `RobotState`。
- 自然语言任务到 JSON plan 的 fallback planner。
- 状态观察、任务评估、安全守卫、SayCan 风格可行性评分。
- 基础、进阶、障碍物任务脚本。
- 用于报告和答辩的文档模板。

## 快速运行

```bash
python -m pytest tests/
bash scripts/run_basic.sh
bash scripts/run_advanced.sh
bash scripts/run_obstacle.sh
```

交互式闭环控制台：

```bash
bash scripts/run_interactive.sh
```

启动后可直接输入自然语言任务，例如：

```text
向前走10步停下
先慢速向前走，如果速度超过1m/s就立即减速，然后停止
走到绿色标点，过程中注意避开红色的箱子
```

其中“走到绿色标点，过程中注意避开红色的箱子”在 Isaac 后端会生成绿色目标球和红色箱子，
并让 G1 按 waypoint 真实行走；fallback 后端仍可作为稳定兜底。

控制台支持：

```text
:backend isaac
:backend fallback
:env flat
:env rough
:gui on
:gui off
:examples
:replay latest
:quit
```

如果没有安装为包，请使用：

```bash
PYTHONPATH=src python -m happy_humanoid.main --scenario basic --backend fallback
```

## Isaac Lab 接入点

当前 `src/happy_humanoid/isaac/g1_env.py` 提供 `G1IsaacEnv` 接口。默认
`backend=fallback` 可离线运行；`backend=isaac` 会委托到
`src/happy_humanoid/isaac/isaac_lab_backend.py`。

推荐优先验证官方 G1 环境：

- `Isaac-Velocity-Flat-G1-v0`
- `Isaac-Velocity-Rough-G1-v0`
- `Isaac-PickPlace-G1-InspireFTP-Abs-v0`

环境检查：

```bash
bash scripts/check_isaac_env.sh
```

列出 G1 任务：

```bash
bash scripts/isaac_list_g1_envs.sh
```

真实 Isaac Lab smoke test：

```bash
bash scripts/run_isaac_smoke.sh --task Isaac-Velocity-Flat-G1-v0
bash scripts/run_isaac_smoke.sh --task Isaac-Velocity-Rough-G1-v0
```

真实 Isaac 闭环单任务演示：

```bash
bash scripts/run_isaac_closed_loop.sh --goal "向前走10步停下"
bash scripts/run_isaac_closed_loop.sh --gui --hold-open --goal "向前走10步停下"
```

这条链路会执行：自然语言任务 -> JSON plan -> skill -> Isaac velocity command
-> RSL-RL policy joint action -> Isaac RobotState -> Critic 评价 -> JSONL 日志。
默认 checkpoint 为：
`.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt`。

注意：G1 velocity 环境的 `env.step(action)` 需要 joint action，`walk_velocity`
只写 Isaac Lab 的 `base_velocity` command。没有 checkpoint 时只用于 reset/step/state
smoke test，不冒充稳定行走。

## 交付材料

- `docs/交付路线.md`：完整技术路线。
- `docs/相关工作.md`：论文和项目对标。
- `docs/答辩讲稿.md`：15 分钟答辩结构。
- `docs/实验记录模板.md`：实验记录和视频素材清单。
