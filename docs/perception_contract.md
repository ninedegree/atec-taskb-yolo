# Task B 感知接口契约

版本：v0.4  
适用范围：Task B 导航层 `demo/navigation`  
目标：感知只负责“检测 + 可选 ID”，导航层负责 map 记忆、关联、coast、任务状态和重置。

---

## 1. 坐标约定

- 坐标系：`base`，右手机体坐标系。
- `x`：机器人正前方，单位米。
- `y`：机器人左侧，单位米。
- `z`：机器人上方，单位米。
- 角度：弧度，逆时针为正，`bearing` 从 `+x` 转向 `+y`。
- 时间：秒，使用仿真时间或统一的系统时间。
- 所有数组长度固定，禁止 `NaN` / `Inf`。

推荐直接给 `base` 系。  
如果只能给 `world` 系，必须在消息里声明 `frame_id="world"`，并尽量附带 `pose_used`。

---

## 2. 消息外层格式

```json
{
  "stamp": 12.34,
  "frame_id": "base",
  "source": "camera_lidar",
  "detections": [
    {
      "track_id": 7,
      "class": "sugar_box",
      "xy_base": [1.24, -0.31],
      "z_base": 0.12,
      "z_semantics": "root",
      "confidence": 0.82,
      "is_bin": false,
      "covariance": [0.0025, 0.0, 0.0, 0.0025],
      "range": 1.28,
      "bearing": -0.245,
      "visible": true,
      "latency": 0.04
    }
  ]
}
```

### 外层字段

| 字段 | 类型 | 必填 | 备注 |
|---|---|---:|---|
| `stamp` | float64 | 是 | 检测时刻，不是消息到达时刻 |
| `frame_id` | string | 是 | `"base"` 或 `"world"` |
| `source` | string | 否 | `camera` / `lidar` / `camera_lidar` |
| `detections` | array | 是 | 一帧内的检测列表；没有目标时给空数组 |
| `obstacles` | array | 否 | 可选的、已清洗/融合的障碍物样本；见第 3.1 节 |

---

## 3. 单条检测字段

| 字段 | 类型 | 必填 | 单位/范围 | 备注 |
|---|---|---:|---|---|
| `track_id` | int64 / null | 建议 | 非负整数 | 稳定跟踪 ID；不能复用到不同物体 |
| `class` | string | 建议 | 枚举 | `sugar_box` / `mustard` / `banana` / `bin` / `unknown` |
| `xy_base` | float64[2] | base 时必填 | 米 | 当前机体系 `[x, y]` |
| `xy_world` | float64[2] | world 时必填 | 米 | 世界/地图系 `[x, y]` |
| `z_base` | float64 | 否 | 米 | 物体高度；默认 0.0 |
| `z_semantics` | string | 建议 | `root` / `top` | 明确高度是物体根部还是顶部 |
| `confidence` | float32 | 是 | `[0, 1]` | 0 表示不可信，1 表示高可信 |
| `is_bin` | bool | 是 | — | 桶/评分区目标为 `true`；普通物体为 `false` |
| `covariance` | float64[4] | 否 | 米² | `[xx, xy, yx, yy]`，对称矩阵 |
| `range` | float64 | 否 | 米 | 目标到机体的水平距离；无 `xy` 时可用来换算 |
| `bearing` | float64 | 否 | rad | 从 `+x` 逆时针；无 `xy` 时可用来换算 |
| `visible` | bool | 否 | — | 当前是否直接可见；被遮挡时可为 `false` |
| `latency` | float64 | 否 | 秒 | 感知处理延迟；用于诊断和时间同步 |
| `pose_used` | float64[3] | world 时建议 | `[x, y, yaw]` | 生成世界坐标时使用的机器人位姿 |
| `bbox` | float64[4] | 否 | 像素 | `[x1, y1, x2, y2]`，仅用于诊断/关联 |
| `source` | string | 否 | — | 单条检测的来源，优先级高于外层 |

### 坐标二选一

- `frame_id="base"`：必须提供 `xy_base`。
- `frame_id="world"`：必须提供 `xy_world`；导航用当前 map 位姿转到 base。
- 如果只有 `range` + `bearing`：
  ```text
  x = range * cos(bearing)
  y = range * sin(bearing)
  ```
  适配器会自动换算，但仍建议直接给 `xy_base`。

---

## 3.1 可选障碍物字段

`obstacles` 是为后续局部规划器预留的**可选**字段。  
原始 `obs["lidar"]` 仍然可以由导航层直接提取障碍点；感知侧不需要为了避障而立即实现这一项。

```json
{
  "stamp": 12.34,
  "frame_id": "base",
  "obstacles": [
    {
      "xy_base": [1.2, 0.4],
      "radius": 0.05,
      "height": 0.25,
      "confidence": 0.8,
      "source": "lidar"
    },
    [1.8, -0.3, 0.2]
  ]
}
```

支持两种写法：

1. **对象形式**：`xy_base` 或 `xy_world`，可带 `radius`、`height`、`confidence`、`source`；
2. **点形式**：`[x, y]` 或 `[x, y, z]`，按外层 `frame_id` 解释。

字段说明：

| 字段 | 类型 | 必填 | 备注 |
|---|---|---:|---|
| `xy_base` / `xy_world` | float64[2] | 二选一 | 当前机体系或世界/地图系 |
| `radius` | float64 | 否 | 障碍膨胀半径，默认 0.0 |
| `height` | float64 | 否 | 障碍高度，默认不提供 |
| `confidence` | float64 | 否 | `[0, 1]`，默认 1.0 |
| `source` | string | 否 | 默认 `perception` |
| `stamp` | float64 | 否 | 单条障碍时间；默认用外层 `stamp` |

约定：

- 障碍点应是**清洗后的外部障碍**，不要包含机器人自身、地面和目标物体本身；
- 导航会做最终过滤/膨胀；感知不需要替导航决定 DWA 参数；
- 该字段不替代 `detections`，目标仍走 `detections`；
- `DwaController` 直接消费该字段；如果字段为空，会从原始 `obs["lidar"]` 提取障碍点。`GotoController` 只保存接口，不避障。

---

## 4. 强制规则

1. **一个物体一条检测**  
   相机和 LiDAR 融合后去重，不要同一物体发两条。

2. **不要发 coast 后的轨迹**  
   感知只发当前检测。map 记忆、coast、置信度衰减由导航 `TargetMap` 负责。  
   否则会出现双层跟踪。

3. **时间戳是检测时刻**  
   相机 10 Hz、控制 50 Hz，不能拿“消息到达时刻”的位姿转换旧检测。

4. **不要发真值**  
   不允许读取仿真器物体真实位姿、评价器状态或直接修改物体状态。

5. **`track_id` 不能复用到不同物体**  
   如果 ID 不稳定，宁可不给，让导航用位置门限关联。  
   同一物体被拆成两个 ID 时，导航用 `duplicate_gate`（默认 0.25 m）做重复合并；感知侧不需要为了合并而放宽检测门限。

6. **`is_bin` 必须准确**  
   桶心是公开任务常量 `TARGET_CENTER = (-3.0, -10.0)`，判分半径 1.0 m。  
   感知检测到物体后，只要其水平位置离该圆心不超过 **1.5 m**，就标记 `is_bin=true`；检测点可以是桶壁，不需要回到桶心。  
   导航会把所有 `is_bin` 观测吸附到固定桶心，桶心不会因检测点变化而移动，也不参与位姿修正。  
   桶作为普通目标参与导航，不作为位姿锚点。

7. **置信度要尽量校准**  
   单帧 LiDAR 只有 2 个点时置信度应低；连续多帧命中再提高。

8. **禁止 NaN / Inf**  
   无效检测直接不发，不要用 `NaN` 填充。

9. **坐标系不能混**  
   `xy_base` 和 `xy_world` 只能按 `frame_id` 使用其中一个。

10. **桶也不要发成普通物体**  
    桶单独 `is_bin=true`，不要同时以 `sugar_box` 之类再发一遍。  
    桶壁检测的 `xy_base` 可以是桶壁位置，导航不会拿它当桶心。

---

## 5. 频率与延迟建议

| 项目 | 建议 |
|---|---|
| 物体检测 | ≥ 10 Hz |
| 桶检测 | ≥ 5～10 Hz |
| 最大可接受延迟 | < 100 ms |
| 消息过期 | 超过 0.3～0.5 s 不再使用 |
| 单帧检测数 | 18 个物体以内，正常不超过几十条 |

导航控制周期是 50 Hz，但感知不需要 50 Hz；`TargetMap` 会缓存最近结果。

---

## 6. 适配器行为

`PerceptionAdapter` 是**无状态转换层**：

```text
感知 payload
  → 校验外层
  → 校验 frame_id / stamp / 数值
  → base/world/polar 转成 xy_base
  → clamp confidence
  → 按 track_id 去重
  → 丢弃过期消息
  → list[TargetObservation]
```

障碍物由独立方法转换：

```text
payload["obstacles"]
  → convert_obstacles(payload, now)
  → 校验坐标 / radius / confidence
  → base/world 转成 xy_base
  → list[ObstaclePoint]
```

它**不负责**：

- 跟踪；
- coast；
- 置信度衰减；
- pending/active/visited；
- rebase；
- 位姿修正；
- 障碍物检测、地面过滤、自身过滤或 DWA 参数选择。

这些都在 `TargetMap` / `MissionController` 里。

---

## 7. 示例

### base 系

```json
{
  "stamp": 3.20,
  "frame_id": "base",
  "detections": [
    {"track_id": 1, "class": "sugar_box", "xy_base": [1.4, 0.2], "z_base": 0.12, "confidence": 0.8, "is_bin": false}
  ]
}
```

### world 系

```json
{
  "stamp": 4.10,
  "frame_id": "world",
  "detections": [
    {"track_id": 2, "class": "mustard", "xy_world": [-7.1, -9.2], "z_base": 0.15, "confidence": 0.7, "is_bin": false, "pose_used": [-10.0, -10.0, 0.0]}
  ]
}
```

### 只有 range/bearing

```json
{
  "stamp": 5.00,
  "frame_id": "base",
  "detections": [
    {"track_id": 3, "class": "banana", "range": 1.8, "bearing": -0.3, "confidence": 0.65, "is_bin": false}
  ]
}
```

### 桶

```json
{
  "stamp": 6.00,
  "frame_id": "base",
  "detections": [
    {"track_id": 100, "class": "bin", "xy_base": [2.1, 0.0], "z_base": 0.3, "confidence": 0.9, "is_bin": true}
  ]
}
```

### 可选障碍物

```json
{
  "stamp": 7.00,
  "frame_id": "base",
  "detections": [],
  "obstacles": [
    {"xy_base": [1.6, 0.4], "radius": 0.05, "confidence": 0.8},
    [2.0, -0.6, 0.2]
  ]
}
```

---

## 8. 对接时需要感知同学确认

1. 最终输出是 `base` 还是 `world`？
2. 是否有稳定 `track_id`？
3. 时间戳是否为检测时刻？
4. `z` 是 root 还是 top？
5. 桶是否单独 `is_bin`？
6. 相机和 LiDAR 是否已经去重？
7. 是否输出协方差？
8. 单帧最大检测数、检测范围、典型漏检率？
9. 是否输出 coast 后的轨迹？（应避免）
10. 能否提供一段固定场景的 payload 样本用于离线回放？

---

## 9. 版本变更

| 版本 | 日期 | 变更 |
|---|---|---|
| v0.1 | 2026-10-25 | 初版：base/world/polar、ID、置信度、桶标记、时序和去重规则 |
| v0.2 | 2026-10-25 | 明确公开桶心 `(-3,-10)` 与 1.5 m 判定半径；桶壁检测由导航吸附到固定桶心；ID 分裂由导航 `duplicate_gate` 合并 |
| v0.3 | 2026-10-25 | 预留可选 `obstacles` 字段：清洗后的 base/world 障碍点或障碍圆；`PerceptionAdapter.convert_obstacles` 转换 |
| v0.4 | 2026-10-25 | 接入 `DwaController`：消费 obstacles 或 raw lidar；`GotoController` 仅作无避障回退 |
