# 导航与抓取侧接口说明

版本：v1.0  
日期：2026-10-27  
代码基线：`483a37d` (`bin-final-approach-v1`)  
适用：Task B，B2+Z1，18 个物体；导航到点，抓取侧完成抓取和投放。

本文是导航侧给抓取/机械臂侧的对接契约。它说明导航什么时候请求抓取、会给出什么数据、抓取侧要回什么标志，以及哪些数据导航不提供也不读取。

## 0. 一句话契约

导航只在两个状态请求外部动作：

- `READY_FOR_GRASP`：已到物体停靠点，请抓取当前目标；
- `READY_FOR_PLACE`：已到投放桶停靠点，请完成投放。

抓取侧每次动作完成后，只回一个布尔结果：

```python
solution.set_grasp_result(True)   # 本次抓取/投放成功
solution.set_grasp_result(False)  # 本次抓取/投放失败
```

物体的成功抓取次数只由这个结果累加；投放结果只决定是否 `DONE`。导航不读取夹爪、机械臂关节、分数或物体真值，也不需要用这些数据来决定下一个目标。

交接标志总表：

| 标志/字段 | 方向 | 类型 | 用途 |
|---|---|---|---|
| `mission.state == "READY_FOR_GRASP"` | 导航 → 抓取 | 状态字符串 | 物体已到点，请求抓取 |
| `mission.state == "READY_FOR_PLACE"` | 导航 → 抓取 | 状态字符串 | 桶已到点，请求投放 |
| `mission.target` | 导航 → 抓取 | `BaseTarget` | 当前目标快照（位置/ID/置信度等） |
| `success` | 抓取 → 导航 | `bool` | 本次抓取/投放结果 |
| `TASKB_AUTO_GRASP` | 启动配置 | 环境变量 | 真实对接必须为 `0` |

---

## 1. 真值边界复核

### 1.1 导航决策路径

导航包 `demo/navigation` 的输入只有：

- `obs["proprio"]`：机器人本体观测；
- `obs["lidar"]`：原始雷达；
- 感知 payload 转换出的 `TargetObservation`；
- 可选的 `ObstaclePoint`；
- 仿真时间 `sim_time` 和控制周期 `dt`。

没有 `env`、`scene`、物体 prim、物体根位姿、评分器或奖励的入口。

| 数据 | 实际来源 | 导航用途 | 结论 |
|---|---|---|---|
| 目标 `xy` / `z` / `class` / `confidence` / `is_bin` | `PerceptionAdapter` → `TargetObservation` | 地图记忆、目标选择、接近 | 传感器估计 |
| 障碍点 | `obs["lidar"]` 或可选 `ObstaclePoint` | DWA 避障 | 传感器数据 |
| 机器人 heading | `obs["proprio"]["base_quat"]` | `MapFrame` 航向 | 策略允许的本体观测 |
| 机器人平移速度 | `obs["proprio"]["base_lin_vel"]` | `MapFrame` 死推平移 | 策略允许的本体观测 |
| 当前分数 | `predicts(obs, current_score)` 的参数 | 只在 `demo/solution.py` 的 debug 行打印；`select_arm_target` 不使用 | 不参与导航决策 |
| 物体根位姿 / 物体尺寸 / 抓取位姿 | 无 | 无 | **没有读取** |
| `scene["object_i"]` / `root_pos_w` / `root_quat_w` | 无 | 无 | **没有读取** |

导航使用 `base_quat` 作为航向，使用 `base_lin_vel` 积分平移。它们是赛题提供给策略的本体观测，不是从仿真场景读取的物体真值。如果你们的“真值”定义连机器人本体 pose 也算，需要单独说明；当前导航不是纯视觉里程计设计。

### 1.2 唯一需要说明的公开任务常量

`demo/navigation/task_spec.py` 从 `taskb_student.constants` 读取：

```python
SPAWN_POSITION = (-10.0, -10.0, 0.6)
TARGET_CENTER = (-3.0, -10.0)
TASK_BIN_CENTER_MAP = (7.0, 0.0)
```

`TARGET_CENTER` 是赛题公开的投放桶中心/评分区中心，不是运行时从物体或场景读取的真值；`SPAWN_POSITION` 用于把公开桶心换算到本地地图。导航用它们：

- 把桶固定成一个目标，避免桶壁检测把桶心拉走；
- 计算桶在本地地图中的位置。

这是导航与评测公开常量之间的耦合点，不是运行时物体真值。它们不用于物体定位，也不用于机器人位姿修正。若你们要求连公开评测常量也不能用，可把 `MissionController(bin_center=...)` 设为 `None`，让桶完全依赖 `is_bin` 检测；代价是桶心只能由检测点估计，投放停靠点会变差。当前生产配置使用固定桶心。

### 1.3 只在验证/诊断中出现的真值

| 位置 | 真值用途 | 是否进入策略 |
|---|---|---|
| `scripts/play_taskb.py --navtest` | 用 `scene["object_i"].data.root_pos_w` 找物体；用机器人 `root_pos_w/root_quat_w` 估算目标世界位置；用 `write_root_state_to_sim` 把物体移走；0.5 m 内才算“抓取成功” | **否，测试专用** |
| `scripts/play_taskb.py --diagnostics` | 写 `root_position`、`xy_drift`、`arm_error`、`tilt_deg`、`map_pose` 等 JSONL | 否，只写日志 |
| `scripts/play_taskb.py` 的常规打印 | 每步读机器人 root 位置算 `drift`，用于调试输出 | 否，只打印 |
| `--sensor-output` | 保存第一帧传感器快照 | 否，只保存 |
| `--perception-log` | 写感知/航迹诊断 | 否，只写日志 |
| `docs/navtest.md` | 说明 truth despawn 测试 | 否 |

`--navtest` 会强制 `TASKB_AUTO_GRASP=0`，并在 `READY_FOR_GRASP` 用真值决定 `set_grasp_result(True/False)`。它只用于验证导航闭环，**不能用于提交或真实抓取对接**。

静态复核命令：

```bash
cd TaskB

# 导航包中不应出现 scene / 物体根位姿 / 评分符号
grep -RInE "scene|root_pos_w|root_quat_w|write_root_state|current_score|reward" \
  demo/navigation

# 预期无输出

# solution 中也不应出现物体根位姿/场景读取
grep -nE "scene|root_pos_w|root_quat_w|write_root_state|object_[0-9]+" \
  demo/solution.py

# 预期无输出
```

当前代码的静态检查和人工阅读结果一致：导航决策路径没有物体/场景/评分真值；真值只在 `scripts/play_taskb.py` 的测试与诊断路径中出现。

---

## 2. 导航的交接状态

抓取侧只需要识别下面三个状态：

| `mission.state` | 含义 | 导航的底盘输出 | 抓取侧动作 |
|---|---|---|---|
| `READY_FOR_GRASP` | 到达当前物体停靠点，`target.is_bin == False` | `(vx, yaw) = (0, 0)` | 抓取当前 `mission.target`，完成后回报结果 |
| `READY_FOR_PLACE` | 到达投放桶停靠点，`target.is_bin == True` | `(vx, yaw) = (0, 0)` | 完成投放，完成后回报结果 |
| `DONE` | 18 次成功抓取 + 桶投放成功 | `(0, 0)` | 结束，不再动作 |

其余状态 `INITIAL_ROTATE`、`ACQUIRE`、`SCAN`、`SEARCH`、`APPROACH`、`SETTLE` 都是导航内部过程，抓取侧不要在这些状态回报结果。

实现上没有名为 `"GO_BIN"` 的状态字符串。18 次成功后，导航内部会把下一个 `APPROACH` 的目标换成桶，即 `state == "APPROACH"` 且 `mission.target.is_bin == True`；随后进入 `SETTLE` 和 `READY_FOR_PLACE`。抓取侧不要等待 `state == "GO_BIN"`。

物体停靠点默认是目标中心前 `object_standoff = 0.47 m`；桶停靠点默认是桶心前 `bin_standoff = 1.60 m`（生产配置）。这些是底盘停靠距离，不是机械臂可达性保证，投放/抓取侧需要按自己的臂展确认。

到达 `READY_FOR_*` 前，任务状态机已经经过 `SETTLE`：要求至少 `0.5 s` 且底盘速度不超过 `0.06 m/s`。但这是导航的停稳判据，不是抓取侧的安全联锁；机械臂动作前仍应由抓取侧确认底盘/机械臂状态。

---

## 3. 导航 → 抓取：请求和目标快照

### 3.1 触发方式

导航不发送单独的网络消息或 ROS 服务；抓取侧在主循环里读取状态：

```python
state = solution.mission.state
target = solution.mission.target

if state in ("READY_FOR_GRASP", "READY_FOR_PLACE"):
    # target 是当前交接目标快照
    ...
```

`target` 是 `demo.navigation.BaseTarget`，不是仿真物体句柄。

### 3.2 `BaseTarget` 字段

| 字段 | 类型 | 单位/范围 | 含义 | 抓取侧注意事项 |
|---|---|---|---|---|
| `obj_id` | `int` | — | 导航内部航迹 ID，从 0 递增；每局 `reset()` 后重新开始 | **不是**物体出生编号，不能拿来索引 `object_i`，也不能当评分对象 ID；不要跨 episode 复用 |
| `xy_base` | `tuple[float, float]` | m | 当前机体系水平位置，`+x` 向前，`+y` 向左 | 感知点云中心，不是物体 root，也不是抓取点；到点后通常在前方约 0.5 m |
| `z` | `float` | m | 感知给出的高度/点云中心 | 不是可靠的 root 或 top 高度，**不要直接当抓取高度** |
| `cls` | `str` | — | 当前感知类别 | 当前物体通常是 `"unknown"`，桶是 `"bin"`；不要依赖它做抓取策略 |
| `conf` | `float` | `[0, 1]` | 位置置信度，随 age 线性衰减 | 到点时可能已经很低，不能当安全保证 |
| `is_bin` | `bool` | — | 是否投放桶 | `READY_FOR_GRASP` 必须为 `False`；`READY_FOR_PLACE` 为 `True` |
| `age` | `float` | s | 最后一次观测到现在的时长 | 到点时可能是数秒甚至十几秒，因为近距离允许盲走 |
| `status` | `str` | — | `pending` / `active` / `visited` / `failed` | 交接时应为 `"active"` |
| `coarse` | `bool` | — | 位置置信度低于阈值，只剩地图记忆 | 可能为 `True`；此时 `xy_base` 是旧记忆点，不适合精确抓取 |
| `source_id` | `int` 或 `None` | — | 感知跟踪 ID | 可能为空，且可能因感知分裂而变化；只用于诊断 |
| `first_seen` | `float` | s | 导航首次看到该航迹的仿真时间 | 导航公平性使用，抓取侧不需要 |

### 3.3 数据样例

```python
state = "READY_FOR_GRASP"
target = BaseTarget(
    obj_id=17,
    xy_base=(0.50, -0.05),   # m, 机体系；+x 前，+y 左
    z=-0.54,                 # m, 感知点云中心；不是抓取高度
    cls="unknown",
    conf=0.42,
    is_bin=False,
    age=2.8,                 # s
    status="active",
    coarse=False,
    source_id=11,
    first_seen=41.2,
)
```

这是导航目标的**快照**，不是实时刷新的对象。导航在 `READY_FOR_*` 期间不再更新 `mission.target`；如果机械臂动作时间较长，应该以腕部相机/抓取侧自己的视觉伺服为准。需要重新投影时，可以用目标地图按 `obj_id` 查询：

```python
latest = solution.mission.targets.get_target(
    solution.mission.frame,
    sim_time,
    target.obj_id,
    allow_coarse=True,
)
```

但这仍然只是导航地图中的感知估计，不会变成物体真值。

### 3.4 导航不提供给抓取侧的数据

导航不提供，也不应该被要求提供：

- 物体世界坐标/根位姿/朝向/尺寸；
- 抓取位姿、抓取高度、夹爪开合；
- 物体类别置信度以外的语义；
- 物体质量、摩擦、评分状态；
- 桶内物体状态或分数；
- 任何 `scene` / `object_i` 句柄。

物体的最终抓取位姿必须由抓取侧用自己的腕部相机、视觉伺服或标定得到。导航的 `xy_base` 只用于把底盘带到目标附近。

`mission.pose` 是本地航迹推算地图中的 `(x, y, yaw)`，不是全局定位；只建议用于日志/诊断，不要拿它做机械臂运动学基准。

---

## 4. 抓取 → 导航：结果标志

### 4.1 最小数据格式

当前实现只接受一个 Python `bool`：

```python
solution.set_grasp_result(True)   # 成功
solution.set_grasp_result(False)  # 失败
```

- 每次 `READY_FOR_GRASP` / `READY_FOR_PLACE` 只能回报一次；
- 必须在当前交接目标仍是 `mission.target` 时回报；
- 不要每个控制步重复回报；
- 不要在 `APPROACH`、`SETTLE`、`SCAN` 等非交接状态提前回报；
- `AlgSolution` 没有线程锁，结果应在主控制线程设置；如果抓取侧是独立线程，请先把结果放进队列，由主循环取出后再调用。

如果抓取侧使用 JSON/ROS 传输，建议在抓取侧内部保留关联字段，再由适配层转换成 bool：

```json
{
  "target_id": 17,
  "is_bin": false,
  "success": true,
  "sim_time": 123.40
}
```

当前导航**不直接解析这个 dict**；适配层应先校验 `target_id == mission.target.obj_id`，再调用 `set_grasp_result(success)`。`target_id` 不由导航回传，只用于抓取侧自检和日志；不匹配时不要回报结果。`sim_time` 也只用于抓取侧日志。

### 4.2 接口函数

#### `AlgSolution.set_grasp_result(success: bool = True) -> None`

`demo/solution.py` 的推荐入口。它只把结果暂存到 `_grasp_result`，下一次 `predicts()` 在交接状态消费：

```python
def set_grasp_result(self, success: bool = True) -> None:
    self._grasp_result = bool(success)
```

注意：

- 它不会立即改变 `mission.state`；
- 结果在下一个 `predicts()` 才生效；
- 只保留一个 pending 结果，后一次调用会覆盖前一次；
- 在非交接状态调用会留下过期结果，可能在之后某个 `READY` 被错误消费。只能在 `READY_FOR_GRASP` / `READY_FOR_PLACE` 调用。

#### `AlgSolution.set_grasp_done(done: bool = True) -> None`

向后兼容包装：

```python
def set_grasp_done(self, done: bool = True) -> None:
    if done:
        self.set_grasp_result(True)
    else:
        self._grasp_result = None
```

**重要：`set_grasp_done(False)` 不是“抓取失败”**，它只是清空 pending 结果。失败必须用：

```python
solution.set_grasp_result(False)
```

#### `MissionController.notify_task_done(success: bool = True) -> None`

底层任务完成入口，`AlgSolution` 在消费结果时调用它。抓取侧通常不需要直接调用；如果替换了 `AlgSolution` 的调度逻辑，可以直接调用，但必须满足：

- `mission.state` 是 `READY_FOR_GRASP` 或 `READY_FOR_PLACE`；
- `mission.target` 是当前交接目标；
- 机器人已经停稳。

它不校验状态；在错误状态调用会把当前目标误标为完成。优先使用 `set_grasp_result`。

### 4.3 成功/失败语义

| 当前目标 | `success` | 导航行为 |
|---|---|---|
| 物体 | `True` | `visited_count += 1`；`grasp_success_count += 1`；目标标记 visited；地图平移重定基；进入 `SCAN`，继续下一个目标 |
| 物体 | `False` | 不增加任何计数；目标标记 attempted；加入抓取冷却；等该目标再次被感知到后允许重试；达到 `max_attempts` 后标记 failed |
| 桶 | `True` | 桶保持 pending；重定基；如果 `grasp_success_count >= 18` → `DONE`，否则回 `SCAN` |
| 桶 | `False` | 不增加计数；桶 attempted；如果已经 18 次成功抓取，会再次前往桶重试；不会 `DONE` |

在自动任务流程中，达到 18 次成功抓取（代码判断 `grasp_success_count >= 18`）是唯一触发去桶的条件。`visited_count` 只是导航航迹计数，可能因为感知 ID 分裂而大于真实物体数；不要用它判断任务完成。`MissionController.go_to_bin()` 也能手动发起去桶，但抓取侧不应调用它来绕过 18 次成功判定。

### 4.4 时序

```text
tick N     predicts() -> READY_FOR_GRASP，底盘输出 (0, 0)
           抓取侧读取 mission.target，执行抓取/投放
           抓取侧调用 set_grasp_result(True/False)
tick N+1   predicts() -> 消费结果 -> notify_task_done()
           state 变为 SCAN（普通物体）/ APPROACH 去桶（第 18 次）/ DONE（桶且已 18 次）
tick N+2   继续下一个目标
```

在 `tick N+1` 消费结果之前，导航会先执行一次 `mission.update()`；因为状态还是 `READY_FOR_*`，底盘仍输出 0。消费后状态才切换。

---

## 5. 机械臂动作与 `AlgSolution` 的衔接

导航只产生底盘 `(vx, yaw)`；19 维动作中的机械臂/夹爪部分由抓取侧提供。当前 `demo/solution.py` 的 `select_arm_target()` 返回 `ARM_Q0`，只是占位：

```python
def select_arm_target(self, obs, current_score):
    """Return 6 Z1 joint angles + 1 gripper angle, all in radians."""
    return ARM_Q0
```

如果抓取侧继续使用 `AlgSolution`，可以在每个控制步重写这个 hook，根据当前状态返回 7 个关节目标：

```python
from demo.solution import AlgSolution
from taskb_student.constants import ARM_Q0


class IntegratedSolution(AlgSolution):
    def select_arm_target(self, obs, current_score):
        if self.mission.state == "READY_FOR_GRASP":
            return self.arm.grasp_target(obs, self.mission.target)
        if self.mission.state == "READY_FOR_PLACE":
            return self.arm.place_target(obs, self.mission.target)
        return ARM_Q0
```

`self.arm` 是抓取侧自己的机械臂控制器；上面的方法只展示状态分发。动作顺序是 12 个腿部关节 + 6 个 Z1 臂关节 + 1 个夹爪，单位弧度；`LowLevelController` 会做限幅/斜率限制。导航不检查这些关节，也不检查夹爪是否闭合。

如果抓取侧不使用 `AlgSolution`，直接持有 `MissionController` 时，仍然建议只在 `READY_FOR_*` 调用 `notify_task_done(success=...)`，并自行保证底盘停止。

在当前集成方式下，抓取动作必须在主循环中继续推进 `env.step()`，不要在 `READY_FOR_*` 里阻塞等待整条机械臂轨迹；`READY_FOR_*` 期间导航的底盘命令已经是 0，抓取侧可以在同一控制循环里给机械臂目标。

---

## 6. 环境标志

| 标志 | 默认 | 作用 | 真实抓取对接时 |
|---|---:|---|---|
| `TASKB_AUTO_GRASP` | `1` | 到点自动把抓取/投放标记成功，用于纯导航测试 | **必须设为 `0`**，否则外部看不到 `READY_FOR_*` 的停留，结果会被自动消费 |
| `TASKB_SINGLE_OBJECT` | `0` | 第一个 `READY_FOR_GRASP` 后停住，不继续 | 仅单目标测试 |
| `TASKB_DEBUG` | `0` | 打印导航状态/目标/计数 | 可按需开启 |
| `--navtest` | 关 | 用真值 despawn 决定成功/失败 | **禁止用于提交/真实抓取** |
| `--diagnostics` | 关 | 写真值/状态 JSONL | 只用于验证 |

`TASKB_AUTO_GRASP` 在模块导入时读取，必须在启动进程前设置，不能在 import 之后修改。使用脚本时：

```bash
bash scripts/run_gui_test.sh --no-auto-grasp --seconds 600 --fast --debug
```

或：

```bash
export TASKB_AUTO_GRASP=0
python scripts/play_taskb.py ...
```

`--navtest` 也会强制关闭自动抓取，但它同时会启用真值 despawn；它只验证导航，不是抓取接口。

---

## 7. 对接验收清单

- [ ] 启动前 `TASKB_AUTO_GRASP=0`；外部能观察到 `READY_FOR_GRASP`，而不是被自动跳过。
- [ ] 到点时 `mission.target is not None` 且 `target.is_bin is False`；读取并校验 `target.obj_id`。
- [ ] 成功抓取后 `set_grasp_result(True)`；`visited_count` 和 `grasp_success_count` 各加 1。
- [ ] 故意失败一次：`grasp_success_count` 不增加，目标在重新观测后可重试。
- [ ] 第 18 次成功抓取后，导航自动前往桶；不要等待 `GO_BIN` 状态字符串。
- [ ] `READY_FOR_PLACE` 时 `target.is_bin is True`；投放成功后才 `DONE`。
- [ ] 抓取侧没有把物体 root/world pose、分数、夹爪状态传给导航；导航也没有读取 `scene`。
- [ ] 真实运行没有启用 `--navtest`；`--diagnostics` 只写日志，不作为策略输入。

---

## 8. 相关文件

- `demo/solution.py`：`AlgSolution`、`set_grasp_result`、`set_grasp_done`、`select_arm_target`。
- `demo/navigation/mission.py`：`MissionController`、`READY_FOR_*`、`notify_task_done`。
- `demo/navigation/target_map.py`：`BaseTarget` / `TargetObservation` / `TargetMap`。
- `demo/navigation/README.md`：导航内部设计与参数。
- `docs/navtest.md`：truth despawn 测试说明（仅测试）。
