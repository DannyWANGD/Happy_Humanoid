# Happy Humanoid 完整实现说明

## 1. 项目定位

Happy Humanoid 是一个面向 Unitree G1 和 Isaac Lab 的交互式闭环智能体系统。它的目标不是播放一段固定动作，也不是只写几个仿真脚本，而是让用户能够在终端现场输入中文任务，系统自动生成技能计划，驱动 Isaac 中的人形机器人执行动作，并根据状态反馈判断任务是否完成、是否危险、是否需要修正。

整个项目的主线可以概括为“自然语言任务到机器人闭环执行”。用户输入任务后，Planner 会把自然语言解析为结构化 JSON skill plan，Safety 和 Affordance 模块会在执行前判断动作是否安全可行，Skill 层再把高层动作映射到 Isaac Lab G1 后端。机器人执行后，StateObserver 会读取位置、姿态、速度、碰撞、目标和障碍物等状态，Critic 根据任务条件判断成功或失败，必要时生成 repair plan 并重新执行。

## 2. 题目要求与当前完成度

题目要求的核心是实现一个可以交互的智能体到运动动作执行闭环，并覆盖基础任务、进阶任务、高级任务和报告材料。当前项目已经完成了主要闭环：fallback 后端可以稳定演示完整流程，真实 Isaac 后端已经接入官方 G1 velocity 环境和 RSL-RL checkpoint，并且已经通过真实 Isaac headless、交互式 no-GUI、Isaac GUI smoke 三类验证。GUI smoke 日志中可以看到 `isaaclab.python.kit`、`Creating window for environment`、G1 policy 执行 60 steps、`collision=false`，说明窗口模式并不是停留在空启动。

按评分项拆开看，当前状态更清楚。基础任务“平稳起立、左转 90 度并停下、向前走 10 步停下”已经在真实 Isaac 中验证，日志包含关节状态、位置姿态、速度、碰撞和角度误差。进阶任务“复合指令、状态监控、失败修正、二次部署”已经实现，超速任务会触发 Critic 失败并自动生成减速修正计划。高级任务“绿色目标、红色障碍、未知/变化环境、避障到达”已经能在 Isaac 场景中生成绿色目标和红色障碍标记，读取目标/障碍状态，生成 waypoint 绕障路径，并输出目标距离、路径长度、最小障碍距离和碰撞指标。

因此，对“题目要求能完全实现么”的回答是：从代码功能和真实仿真验证看，基础、进阶、高级三类要求已经能够跑通；从正式交付材料看，还建议补一段完整录屏，把 Isaac GUI 中 G1 运动和终端中的 `PLAN / STATE / CRITIC / REPAIR / SUMMARY` 同时录下来。高级任务中的红色箱子当前采用 GUI 可见障碍物加几何安全距离约束，而不是直接接入 GPU 刚体碰撞；实测把红箱作为刚体碰撞体插入当前 G1 velocity 环境会触发 Isaac PhysX CUDA contact tensor 不稳定，因此正式演示以稳定的可视化障碍和安全距离绕障为主。

## 3. 系统总体架构

系统采用分层架构，避免让大模型直接输出关节角或电机控制信号。高层智能体只负责生成任务级技能，例如 `walk_steps`、`walk_velocity`、`turn_yaw`、`stop`、`navigate_to_marker`；低层运动控制交给 Isaac Lab 官方 G1 velocity 环境和 RSL-RL policy 完成。这样既符合人形机器人控制的工程常识，也能避免大模型直接控制电机带来的不稳定和危险。

完整数据流如下：

```text
中文自然语言任务
  -> Planner 生成 JSON 技能计划
  -> Safety / Affordance 判断动作是否安全可行
  -> Skill 调用 Isaac 或 fallback 后端
  -> Isaac Lab 写入 base velocity command
  -> RSL-RL policy 输出 G1 关节 action
  -> Isaac Sim 执行物理仿真 step
  -> StateObserver 读取 RobotState
  -> Critic 检查任务成功条件
  -> 失败时生成 repair plan
  -> JSONL 日志保存并支持 replay
```

这个架构最重要的优点是清晰和可解释。答辩时可以直接展示每一步发生了什么：Planner 为什么这样拆解任务，Affordance 为什么允许或拒绝动作，Isaac 返回了什么状态，Critic 为什么认为失败，repair plan 又为什么能够修正。它不是一个黑盒机器人控制器，而是一个能被观察、能被调试、能被复盘的闭环系统。

## 4. 关键模块说明

`src/happy_humanoid/agent/` 负责智能体规划与评价，其中 `planner.py` 是任务规划入口，`llm_client.py` 支持调用本地 Codex / OpenAI-compatible 配置，`fallback_planner.py` 提供稳定的规则规划兜底，`critic.py` 负责把执行结果与成功条件进行对照。这样的组合保证了系统既可以展示 LLM-agent 思想，也不会因为 API 不稳定而影响现场答辩。

`src/happy_humanoid/control/` 负责技能、安全和可行性评分。技能库把抽象动作封装成稳定接口，例如站立、停止、转向、速度行走、步数行走、绕障导航等；`safety_guard.py` 会检查速度、姿态、碰撞等安全条件；`affordance.py` 会给技能执行可行性打分，形成类似 SayCan 的“想做且能做”的决策门控。

`src/happy_humanoid/isaac/` 是真实 Isaac Lab 接入层。这里负责启动 Isaac App、创建 `Isaac-Velocity-Flat-G1-v0` 或 `Isaac-Velocity-Rough-G1-v0` 环境、加载 RSL-RL checkpoint、写入 velocity command、执行 `env.step(action)`、从机器人数据中提取统一 `RobotState`。这一层是项目从“逻辑模拟”走向“真实物理仿真”的关键。

`src/happy_humanoid/interactive/` 提供命令行交互控制台。用户不需要记很多脚本参数，只需要启动 `bash scripts/run_interactive.sh --gui`，然后直接输入中文任务。控制台会实时打印 `PLAN`、`AFFORDANCE`、`EXEC`、`STATE`、`CRITIC`、`REPAIR` 和 `SUMMARY`，这也是现场汇报最适合展示的主界面。

`src/happy_humanoid/tasks/` 和 `src/happy_humanoid/utils/` 负责任务运行、评价、日志与指标汇总。每次运行都会保存 JSONL replay 日志，后续可以用 `:replay latest` 回放最近一次智能体执行过程，也可以用 `scripts/summarize_replays.py` 汇总实验指标。这个设计让报告中的结果不是手写描述，而是可以从运行日志自动追溯。

## 5. Isaac Lab 后端实现方式

真实 Isaac 后端通过本地 Isaac Lab 启动入口运行，标准入口是 `/home/ubt2204/IsaacLab/isaaclab.sh -p`。项目脚本已经封装了必要环境变量，避免 base conda 的旧动态库污染 Isaac 环境，并默认使用 `env_isaaclab` 这个 conda 环境。真实 G1 任务优先使用官方注册环境 `Isaac-Velocity-Flat-G1-v0` 和 `Isaac-Velocity-Rough-G1-v0`。

需要特别注意，Isaac Lab 的 G1 velocity 环境并不是直接接收 `[vx, vy, yaw_rate]` 作为 `env.step()` 的 action。这个环境的 action 是关节层控制量，真正稳定行走需要 RSL-RL locomotion policy 根据 observation 生成关节 action。因此，本项目里的 `walk_velocity` 并不是把速度数组直接塞给 `env.step()`，而是把目标速度写入 command manager 的 `base_velocity` command，再由预训练 policy 控制机器人迈步。

当前使用的默认 checkpoint 路径为：

```text
.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt
```

如果演示崎岖地形，可以切换到 Rough 任务对应 checkpoint。项目中的 policy 加载逻辑会识别 RSL-RL 格式，并在真实后端执行时根据当前 observation 输出低层 action。没有 checkpoint 时，系统只应该做 reset、step、状态提取等 smoke test，不应该假装能稳定行走。

## 6. 交互式系统如何使用

现场汇报建议只使用一个主入口，先进入项目根目录，再启动交互控制台。不要在 `~` 目录直接运行相对路径脚本，因为 `scripts/...` 是相对于项目根目录的路径。推荐命令如下：

```bash
cd /home/ubt2204/Desktop/Happy_Humanoid
bash scripts/run_interactive.sh --gui
```

如果当前不方便切换目录，也可以使用绝对路径启动。这样可以避免之前遇到的 `bash: scripts/run_interactive.sh: No such file or directory` 问题，因为那个错误本质上不是脚本不存在，而是当时终端位于 home 目录，找不到项目内的相对路径。

```bash
bash /home/ubt2204/Desktop/Happy_Humanoid/scripts/run_interactive.sh --gui
```

启动后建议依次输入三类任务。第一类是基础行走任务，例如“向前走10步停下”，用于展示 Isaac GUI 中 G1 的真实行走和停止能力。第二类是进阶闭环任务，例如“先慢速向前走，如果速度超过1m/s就立即减速，然后停止”，用于展示 Critic 检测失败和 repair plan 自动修正。第三类是高级空间任务，例如“走到绿色标点，过程中注意避开红色的箱子”，用于展示目标、障碍、waypoint 和最终指标。

交互控制台支持以下常用命令：

```text
:backend isaac       切换到真实 Isaac 后端
:backend fallback    切换到轻量 fallback 后端
:env flat            使用平地 G1 环境
:env rough           使用崎岖地形 G1 环境
:gui on              开启 Isaac GUI
:gui off             使用 headless 模式
:examples            显示示例任务
:replay latest       回放最近一次日志
:quit                退出控制台
```

如果只是想快速检查闭环逻辑，不打开 Isaac GUI，可以运行 fallback 演示套件。fallback 不代表最终目标，而是用于保证答辩现场即使 GPU 或 Isaac GUI 出问题，也能展示完整的规划、执行、评价、修正、日志回放链路。

```bash
bash scripts/run_demo_suite.sh --backend fallback --no-gui
```

## 7. CUDA 与 Isaac GUI 检查流程

真实 Isaac GUI 运行前需要确认 `env_isaaclab` 能看到 CUDA，但不要把这个步骤理解成“先修系统”。如果普通终端里 `nvidia-smi` 已经正常显示 GPU，优先直接进入项目目录并启动交互式 GUI 演示即可：

```bash
cd /home/ubt2204/Desktop/Happy_Humanoid
bash scripts/run_interactive.sh --gui
```

如果 GUI 启动失败，或者脚本提示 Python 环境看不到 CUDA，再运行下面的诊断命令：

```bash
bash scripts/check_isaac_env.sh --strict-cuda
```

理想结果是 `torch.cuda.is_available()` 为 `True`，并且 `nvidia-smi` 在该环境中也能正常返回。如果这里失败，先排查是否在项目目录、是否通过项目脚本启动、是否使用了正确的 conda 环境；只有普通终端的 `nvidia-smi` 也失败，或者诊断明确显示设备节点缺失时，才需要考虑系统层修复。

项目中保留了一个兜底脚本，用于设备节点确实缺失时快速恢复。它会调用 `sudo nvidia-modprobe -u -c=0`，因此正常情况下不要主动运行；只有诊断明确指向 `/dev/nvidiactl` 或 `/dev/nvidia0` 缺失时再使用。

```bash
bash scripts/fix_nvidia_devices.sh
```

如果 `check_isaac_env.sh --strict-cuda` 仍然失败，但普通终端 `nvidia-smi` 正常，那么优先怀疑是 conda 环境、`LD_LIBRARY_PATH` 或 Isaac 启动方式的问题，而不是直接动系统驱动。正式演示前只需要确认项目脚本能启动 Isaac GUI，并且 G1 能在窗口中真实执行任务。

## 8. 基础任务实现细节

基础任务包括“平稳起立”“左转 90 度并停下”“向前走 10 步停下”。在系统中，这些任务不会直接被翻译成关节控制序列，而是被拆解成技能，例如 `stand_up`、`turn_yaw`、`walk_steps` 和 `stop`。每个技能都会返回统一的 `SkillResult`，里面包含状态、原因、指标和下一步动作建议。

“平稳起立”在真实 Isaac velocity 后端中更准确地定义为稳定站立或保持平衡。系统会关注机器人高度、姿态、速度和碰撞状态，而不是要求从完全摔倒状态执行复杂起身动作，因为官方 velocity policy 主要面向站立行走控制。这样的定义更符合当前低层策略能力，也能稳定满足基础任务中的平稳站立要求。

“左转 90 度并停下”会被映射为 `turn_yaw`，内部根据目标角度、yaw rate 和 duration 生成控制过程，最后执行 `stop`。评价时会检查最终 yaw error、final speed 和 collision。已有真实 Isaac headless 日志显示左转任务角度误差约 `0.866` 度，最终速度约 `0.052m/s`，碰撞次数为 0。

“向前走 10 步停下”会被映射为 `walk_steps -> stop`。系统根据步长估计目标距离，再通过 velocity command 驱动 G1 前进，最后停止并输出距离、速度、碰撞等指标。已有真实 Isaac headless 日志显示前进任务峰值速度约 `0.411m/s`，最终速度约 `0.072m/s`，碰撞次数为 0。

## 9. 进阶任务实现细节

进阶任务的核心不是多走几步，而是展示“失败诊断和自动修正”。典型输入是“先慢速向前走，如果速度超过1m/s就立即减速，然后停止”，Planner 会先生成一个包含速度约束的计划，Critic 会把自然语言里的“超过 1m/s”落成 `max_speed <= 1.0` 这样的可检查条件。

为了展示闭环修正，系统可以先执行一个较激进的 `walk_velocity(vx=1.2)`，让 Critic 检测到最大速度超过阈值。失败发生后，TaskRunner 不会直接结束，而是调用 repair 逻辑生成更安全的计划，例如 `stop -> walk_velocity(vx=0.55, duration=3.0) -> stop`。第二次执行成功后，日志中会记录原始失败原因、修正计划和最终指标。

已有真实 Isaac headless 日志中，进阶超速任务的 `peak_speed` 为 `1.380m/s`，触发了 1 次 repair，修正后 `final_speed` 为 `0.023m/s`，碰撞次数为 0。这个任务是答辩中最能体现智能体闭环能力的一项，因为它展示了系统不是只执行命令，而是会根据状态反馈主动改变策略。

## 10. 高级任务实现细节

高级任务对应题目中的“在仿真环境中随机放置障碍物或设定未知地形，输入目标指令，例如走到绿色标点，过程中注意避开红色的箱子”。项目中的实现思路是把绿色目标点和红色障碍物写入 `RobotState.objects`，再由 `navigate_to_marker` 根据目标和障碍位置生成 waypoint 路径。执行时，waypoint 会被转换成 `turn_yaw`、`walk_velocity` 和 `stop` 这样的底层技能序列。

当前版本已经能输出目标距离、路径长度、是否绕行、最小障碍距离、峰值速度和是否碰撞等指标。最新真实 Isaac 日志中，高级任务最终 `target_distance=0.292`，小于 0.5m 的成功阈值，`rerouted=True`，`min_obstacle_distance=0.224`，`peak_speed=0.368m/s`，`collision=False`。这说明系统已经具备“读目标和障碍状态、生成绕障路径、到达目标并评价结果”的核心链路。

高级任务需要诚实表述它的物理边界：绿色目标和红色箱子会在 Isaac GUI 中生成并参与高层导航规划，但红箱当前不作为 PhysX 刚体碰撞体参与 G1 接触求解。这个选择是为了保证官方 locomotion policy 和 GPU tensor 后端稳定运行；直接把红箱改成刚体碰撞障碍在当前环境中会触发 CUDA contact 报错。后续如果继续深化，可以单独构建包含障碍碰撞体的自定义 locomotion 场景，或改用更适合障碍导航训练的 RL 环境，让物理碰撞、路径规划和策略鲁棒性一起闭环。

## 11. 复现论文思想与项目亮点

本项目不是机械复现单篇论文，而是把多篇具身智能和 LLM-agent 工作的关键思想工程化到同一个课程系统里。Code as Policies 的作用是把自然语言任务转成可执行策略或技能计划，项目中的 JSON skill plan 就承担了这个角色。SayCan 的作用是把语言目标和技能可行性结合起来，项目中的 Affordance 和 Safety Gate 会在执行前判断动作是否适合当前状态。

Inner Monologue 和 ReAct 的思想体现在“状态反馈进入下一轮决策”。系统会把执行状态、失败原因、Critic 判断和 repair 记录写入日志，并在下一步动作中使用这些信息。Eureka 的思想体现在任务到指标的转换，自然语言中的角度、速度、目标距离和碰撞约束会落成可检查的成功条件。VoxPoser 的思想则体现在空间约束，高级任务中的绿色目标和红色障碍会被转换成 waypoint 与避障条件。

项目最终可以包装成 **IsaacTwin Console: Interactive Closed-Loop Agent for Unitree G1**。它的亮点不在于训练出一个全新的底层步态，而在于把官方 G1 locomotion policy、Isaac Lab 真实仿真、自然语言规划、安全可行性评分、自动修正和 replay 日志组织成一个可交互系统。对课程项目来说，这比单纯展示一个固定脚本更有解释力，也更容易在答辩中讲清楚“智能体”到底智能在哪里。

## 12. 当前实验结果证据

当前可用于报告和答辩的真实 Isaac 证据如下。表格中的日志均来自 `logs/` 目录，可通过 replay 或指标汇总脚本继续追溯；GUI smoke 已经验证窗口模式能启动并执行 G1 policy。正式答辩仍建议录制完整 GUI 视频，因为视频比日志更直观，但这些日志已经能说明真实后端并非空壳。

| 任务 | 自然语言输入 | 技能计划 | 峰值速度 | 最终速度 | 修正次数 | 碰撞 | 角度误差 | 目标距离 | 绕障 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 基础-前进10步 | 向前走10步停下 | walk_steps -> stop | 0.411 | 0.072 | 0 | 0 | - | - | - |
| 基础-平稳起立 | 平稳起立 | stand_up | 0.095 | 0.095 | 0 | 0 | - | - | - |
| 基础-左转停止 | 让机器人向左转90度并停下 | turn_yaw -> stop | 0.052 | 0.052 | 0 | 0 | 0.866 | - | - |
| 进阶-超速修正 | 先慢速向前走，如果速度超过1m/s就立即减速，然后停止 | walk_velocity -> stop | 1.380 | 0.023 | 1 | 0 | - | - | - |
| 高级-目标绕障 | 走到绿色标点，过程中注意避开红色的箱子 | navigate_to_marker | 0.368 | 0.027 | 0 | 0 | - | 0.292 | true |

这些结果说明基础任务、进阶闭环和高级绕障都已经有可量化指标。答辩时不建议只口头说“机器人完成了任务”，而应展示控制台输出、replay 日志和关键指标。这样老师能清楚看到系统如何从自然语言变成计划，又如何根据状态反馈评价执行效果。

## 13. 推荐验收与录屏流程

正式录屏或答辩前，建议先做轻量检查，而不是先动系统配置。第一步进入项目目录，第二步运行评分自查，第三步直接启动 GUI 演示；如果 GUI 报错，再运行 CUDA 诊断。这样既能避免现场才发现问题，也不会因为过度修复破坏原本正常的驱动环境。

```bash
cd /home/ubt2204/Desktop/Happy_Humanoid
bash scripts/score_audit.sh
bash scripts/run_interactive.sh --gui
```

启动交互式 GUI 演示后，建议先跑基础任务，确认 G1 在 GUI 中能真实行走，再跑进阶修正任务，最后跑绿色目标和红色障碍任务。录屏时不要只录 Isaac GUI，也要保留终端输出，因为终端中的 plan、critic、repair 和 metrics 才是智能体闭环的核心证据。

如果 GUI 报错，或者脚本明确提示当前 Python 环境看不到 CUDA，再运行诊断命令：

```bash
bash scripts/check_isaac_env.sh --strict-cuda
```

如果 GUI 环境临时不稳定，可以切换 fallback 演示完整闭环。fallback 不应该被包装成真实物理仿真，但它可以作为答辩兜底，证明系统的 Agent 调度、Critic、修正和日志回放都能稳定运行。对应命令如下：

```bash
bash scripts/run_demo_suite.sh --backend fallback --no-gui
```

## 14. 提交材料建议

最终提交建议包含源码、简明 README、这一份完整说明文档、运行日志摘要和演示视频。源码中应保留 `src/`、`scripts/`、`configs/`、`tests/` 和 `docs/Happy_Humanoid_完整说明.md`，但不要提交 `.pretrained_checkpoints/`、`logs/`、`artifacts/`、`.vscode/` 或 Isaac 缓存目录。项目已经配置 `.gitignore`，并提供 `scripts/package_submission.sh` 用于生成提交源码包。

报告写作可以围绕四个问题展开。第一，系统为什么不是固定动作播放器，而是闭环智能体；第二，Isaac Lab 和 RSL-RL policy 在低层运动控制中承担什么角色；第三，Planner、Affordance、Critic、Repair 如何共同完成任务级智能调度；第四，基础、进阶、高级任务分别用哪些指标证明成功。这样的报告结构比堆脚本截图更清楚，也更符合题目强调的“智能体到运动动作执行”。

## 15. 后续优化方向

最优先的下一步是完成正式答辩录屏。当前代码、日志和 GUI smoke 已经说明后端接入不是空的，但最终验收最有说服力的证据仍然是 Isaac GUI 中 G1 真实行走、转向、靠近目标，并且终端同步显示状态反馈和修正过程。完成这一步后，项目的基础和进阶得分会更稳，高级任务也会更容易被认可。

第二个优化方向是增强高级任务的物理真实性。可以把红色障碍物升级为专门环境中的稳定碰撞体，加入随机目标点、随机箱子位置和简单地形扰动，并让 Critic 不只看目标距离，还看最小障碍距离、接触力峰值和路径效率。这个方向不要直接在当前官方 velocity env 里硬塞刚体障碍，而应作为自定义 Isaac 场景或重新训练策略的一部分来做，这样高级任务会从“能够绕障”提升为“能够在变化环境中安全导航”。

第三个优化方向是把 replay 做成更强的答辩证据。当前系统已经有 JSONL 日志和 `:replay latest`，后续可以生成一页自动报告，把用户输入、计划、状态曲线、失败原因、repair plan 和最终指标排成表格。这样项目会更像一个完整系统，而不是只在命令行里显示一些零散输出。

第四个优化方向是继续引入 RL 和具身智能思想。可以考虑用 curriculum 或 domain randomization 训练更鲁棒的 G1 低层策略，也可以把高层导航做成层级 RL，把 LLM 只作为任务解释器而不是每一步决策器。这样既能保持当前系统的可解释性，又能在算法深度上进一步拉开和普通课程项目的差距。
