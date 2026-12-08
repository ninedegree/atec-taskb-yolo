# TaskB 兼容性补丁说明（2026-10-21）

本文件记录对教师原始包的必要兼容性修改，**重新解压 TaskB_students_20261021.tar.gz 后需按本节重新应用**。

## 已打补丁：`taskb_student/lidar.py` 的 `spawn_lidar`

**现象**（Isaac Lab >= 2.3，如 Isaac Sim 5.1 + Lab 2.3.2）：

```
[transforms.py] ERROR: Xform operation order for prim at path
'/World/envs/env_0/Robot/base/lidar' is not the canonical form.
Received order: ['xformOp:translate', 'xformOp:orient']
Expected order: ['xformOp:translate', 'xformOp:orient', 'xformOp:scale']
...
ValueError: Prim at path '.../Robot/base/lidar' is not a xformable prim
with standard transform operations [translate, orient, scale].
```

**原因**：Lab 2.3 起 `XformPrimView` 会校验所有 prim 的变换操作必须是规范顺序
`[translate, orient, scale]`；教师包按 Lab v2.2.1 验证，`spawn_lidar` 只加了
translate + orient，没有 scale。在 2.2.1 上无校验所以能跑。

**修改**（函数末尾，共 4 行）：保证三个操作都存在且顺序规范，scale 取单位值，
对雷达行为无任何影响；在 Lab 2.2.x 上同样无害：

```python
    quat = Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0))
    if orientation is not None:
        quat = Gf.Quatf(float(orientation[0]), Gf.Vec3f(*orientation[1:]))
    xform.AddOrientOp().Set(quat)
    xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
    return prim
```

**注意**：本修改只涉及传感器挂载的 USD 变换操作，不触碰计分器、终止条件、
物体状态或任何规则，属于环境兼容性修复。

## 环境版本对照

| | 教师要求（README） | 本机现用 |
|---|---|---|
| Isaac Sim | 5.0 | 5.1.0.0 |
| Isaac Lab | v2.2.1 | 2.3.2.post1 |
| Python | 3.11 | 3.11.16（conda `atec_task_e`） |

现用环境比要求版本更新。除上述雷达校验外，若后续遇到其他 2.2→2.3 行为差异，
优先在此文件登记补丁；差异过大时再按 README 搭建 Isaac Sim 5.0 + Lab v2.2.1 专 env。
