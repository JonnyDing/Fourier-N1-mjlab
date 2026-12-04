# Fourier-N1-mjlab

Fourier N1 人形机器人的 mjlab 工程分支：同步上游 [mujocolab/mjlab](https://github.com/mujocolab/mjlab) **v1.6.1**（2026-11-15，最新正式版），并在其上叠加 N1 的资产、任务与数据工具。

- 上游基线：`v1.6.1`（本仓库合并了上游 388 个提交，跨越 v1.1.0 → v1.6.1）
- 上游 `main` 比 v1.6.1 多 86 个未发布提交，本项目锁定正式版，不跟未发布代码
- N1 任务：`Mjlab-Velocity-Flat-Fourier-N1`、`Mjlab-Velocity-Rough-Fourier-N1`、`Mjlab-Tracking-Flat-Fourier-N1`、`Mjlab-Tracking-Flat-Fourier-N1-No-State-Estimation`
- 仓库：`JonnyDing/Fourier-N1-mjlab`（原 `JonnyDing/mjlab`，已改名；Python 包名仍为 `mjlab`，导入路径不变）

## 环境（已验证跑通）

| 组件 | 版本 |
|---|---|
| Python | 3.13.12（uv 管理） |
| mjlab | 1.6.1 |
| MuJoCo / MuJoCo Warp | 3.11.0 / 3.11.0 |
| warp-lang | 1.14.0 |
| torch | 2.9.0+cu128 |
| rsl-rl-lib | 5.4.2 |
| GPU | RTX 4090 24 GB，驱动 580.178.04 |

```bash
uv sync                                  # 装依赖并建 .venv
uv run list-envs                         # 确认 Fourier-N1 任务已注册
uv run train Mjlab-Velocity-Rough-Fourier-N1 --env.scene.num-envs 4096
uv run train Mjlab-Tracking-Flat-Fourier-N1 --env.commands.motion.motion-file /path/motion.npz
uv run play  Mjlab-Velocity-Rough-Fourier-N1 --checkpoint-file logs/rsl_rl/n1_velocity/<run>/model_XXXX.pt
```

验证结果：`uv run list-envs` 正常列出上述 4 个 N1 任务；`Mjlab-Velocity-Rough-Fourier-N1`（128 envs）与 `Mjlab-Tracking-Flat-Fourier-N1`（64 envs + 占位 mocap）均可训练并完成迭代；`uv run pytest -m "not slow"` 1071 项全部通过。

## 上游版本更新汇总（本仓库跟进的内容）

### v1.6.1 · 2026-11-15
- 锁 `mjviser<0.0.17`：1.6.0 之后新装环境会同时装 `mujoco-core` 与 `mujoco` 并写进同一目录，导致 MuJoCo 损坏（#1366）。

### v1.6.0 · 2026-08-09（MuJoCo 3.11）
- **破坏性**：`CollisionCfg` 的 `contype/conaffinity/condim/priority` 不再隐含默认值，必须显式给出；dict 形式必须加 `".*"` 兜底项。
- **破坏性**：自定义 `CommandTerm._update_command` 新增 `env_ids` 参数（普通步为 `None`，`reset()` 内传被重置 id）。
- **破坏性**：`ViewerConfig` 改为仅关键字构造。
- 视觉域随机化扩展：`dr.light_diffuse/specular/ambient/attenuation/cutoff/exponent`、`dr.mat_texid`，`TextureCfg` 支持图片纹理，新增按名匹配 patch geom 的 `GeomCfg`。
- 修复 partial reset 的状态泄漏：命令多走一步、观测重复一帧、interval 事件计时器串场；`auto_reset` 与显式 `reset()` 现在结果一致。
- 离屏渲染改用模型副本，渲染参数不再污染仿真模型；`MetricsTermCfg` 支持 `reduce="sum"`。

### v1.5.3 · 2026-07-22
- `mujoco-warp` 升到 3.10.0.3，修复部分 GPU 上质量随机化触发的 CUDA 700 崩溃。

### v1.5.2 · 2026-07-17
- 修复多环境 `actuator_acc0` 域随机化崩溃、`MaterialCfg.reflectance` 被忽略。

### v1.5.1 · 2026-07-15
- 要求 `mujoco-warp>=3.10.0.2`：修复 `qfrc_constraint` 在向量化环境下写错的问题（#1086）。

### v1.5.0 · 2026-06-28（MuJoCo 3.10）
- 依赖全部来自 PyPI，取消 nightly 索引与 git pin；`SimulationCfg.ls_parallel` 废弃并忽略。
- 新增 `BuiltinDcMotorActuator`（封装原生 `<dcmotor>`，支持电压/位置/速度输入、反电动势、热模型、LuGre、齿槽、电感）。
- 地形生成确定性与视觉一致性修复：课程难度可按行复现并精确到达端点，高度场按绝对高度着色，`HfRandomUniformTerrainCfg` 噪声可随难度缩放。
- 材质随机化新增 `dr.mat_emission/specular/shininess/texrepeat`；作用到同一模型字段的按轴随机化事件改为叠加而非互相覆盖。
- 动作跟踪修复：`MotionCommand` 先刷新仿真状态再算相对体位姿，中途重采样不再使用过期的机器人姿态。
- `MetricsTermCfg` 支持 `reduce="max"`；无头 Linux 下 `train --video`、`play` 不再因 `MUJOCO_GL` 未设置而崩溃。

### v1.4.0 · 2026-05-26（MuJoCo 3.8）
- **破坏性**：从 `MujocoCfg.enableflags` 移除 `multiccd`（上游已默认开启）。
- **破坏性**：`CameraSensorData.segmentation` 形状由 `[B,H,W]` 改为 `[B,H,W,2]` 的 `(object_id, object_type)`。
- 新增 per-world mesh variants（`VariantEntityCfg`），同一逻辑实体在不同 world 用不同网格/材质。
- 新增 `BuiltinPdActuator`：成对 `<position>/<velocity>` 原生 PD，支持非零速度目标且按 `jnt_actfrcrange` 限力。
- `mdp.projected_gravity_from_sensor` 从 IMU site 的 `framezaxis` 传感器取值，随 `dr.site_quat` 联动。
- `RewardManager/TerminationManager/MetricsManager` 在计算时校验输出形状必须为 `(num_envs,)`。
- 修复：执行器延迟现在同时作用于位置/速度/力矩目标；多机训练用全局 `RANK` 播种；`ContactSensor(global_frame=True)` 接触坐标系列序修正；`apply_body_impulse` 不再在首步和每次 reset 后触发。
- `rsl-rl-lib` 5.0.1 → 5.2.0（PPO/Distillation 支持 `torch.compile`）。

### v1.3.0 · 2026-04-14（MuJoCo 3.7）
- **破坏性**：`DelayedActuator`/`DelayedActuatorCfg`/`DelayedBuiltinActuatorGroup` 删除，延迟改为在各 `ActuatorCfg` 上写 `delay_min_lag/delay_max_lag`，`delay_target` 取消；四个 `Xml*ActuatorCfg` 合并为自动识别类型的 `XmlActuatorCfg`；`TerrainImporter(Cfg)` 别名删除（用 `TerrainEntity(Cfg)`）；`EntityData.generalized_force` 删除（用 `qfrc_actuator`/`qfrc_external`）；`Entity.clear_state()` 弃用；`out_of_terrain_bounds` 改为 `terrain_edge_reached`；`ActuatorCfg.armature/frictionloss` 默认由 `0.0` 改为 `None`（保留 XML 值）。
- Viser 查看器重建到 `mjviser`：奖励条形面板、W&B run 页、play 时热切 checkpoint、跟踪任务的参考动作进度条。
- 地形改为 preset 体系（`@terrain_preset`），课程每类地形占一列，`proportion` 只控制出生分布；新增 `STAIRS_TERRAINS_CFG`。
- 新增 `TerrainHeightSensor`，`feet_clearance`/`feet_swing_height`/`foot_height` 用它替代错误的世界 Z 代理；`RayCastSensor` 支持多 frame 与 `RingPatternCfg`。
- 新增 `RecorderManager`、`termination_curriculum`、`MetricsTermCfg.reduce="last"`、`RelativeJointPositionAction`、`dr.pair_friction`、`ActionTermCfg.clip`。
- `dr.pseudo_inertia` 不再加载 cuSOLVER，省下约 4 GB 常驻显存。

### v1.2.0 · 2026-03-06
- **破坏性**：`randomize_field` 删除，改用 `mjlab.envs.mdp.dr` 下的按字段类型函数；`EventTermCfg` 不再接受 `domain_randomization`；`RslRlModelCfg` 用 `distribution_cfg` 取代 `stochastic/init_noise_std/noise_std_type`（旧 checkpoint 自动迁移）；`Scene.to_zip()` 弃用，改 `Scene.write(path, zip=True)`。
- 域随机化重构：改质量自动重算惯性，改 geom size 自动重算碰撞边界；新增相机/灯光/材质类随机化（`dr.cam_fovy/cam_pos/light_dir/mat_rgba` 等）与 `dr.pseudo_inertia`；支持自定义 Operation/Distribution。
- 查看器时间模型重写（单预算累加器 + 墙钟截止），1/32x–8x 倍速下渲染不再被物理挤占；新增单步、异常恢复、力箭头、实时率显示；Viser 增加速度摇杆与按项过滤的曲线面板。
- 新增 `"step"` 事件模式与 `apply_body_impulse`；`export-scene` CLI；SkyPilot 云训练与 W&B sweep 脚本；Docker 镜像随 main 发布。
- 接触传感器支持跨 decimation 子步历史（`history_length`），自碰撞/非法接触判定改用 `force_history` + `force_threshold`。

### v1.1.1 · 2026-02-15
- 新增微分 IK 动作空间；原生查看器支持 reward 曲线；视频录制由 `moviepy` 换成 `mediapy`；从域随机化中移除不安全的 body 字段。

### v1.1.0 · 2026-02-12
- **破坏性**：`rsl-rl-lib` 升到 4.0.0，`RslRlPpoActorCriticCfg` 取消，改为 `actor/critic` 两个 `RslRlModelCfg`；观测组 `policy` 改名 `actor`；`list_envs` 命令改名 `list-envs`。
- 全流程依赖发布到 PyPI，安装变为 `pip install mjlab` / `uvx --from mjlab demo`。
- 新增 RGB 与深度相机传感器（BVH 加速光线求交）、`MetricsManager`、地形色可视化与多种新地形、原生 ONNX 导出。

## 本仓库相对上游的改动

- 资产：`asset_zoo/robots/fourier_n1`（N1 21 驱动关节 MJCF + STL + 8029E/6043E/4530E 电机参数）、`asset_zoo/robots/heima`。
- 任务：`tasks/velocity/config/n1`、`tasks/tracking/config/n1`（N1 观测/奖励/std 定制，速度任务默认关闭基座线速度观测）。
- 脚本：`csv_to_npz_n1.py`（采集 CSV → 动作 npz，含 W&B artifact 上传）、`demo_n1.py`、`upload_npz.py`。
- 数据/部署：`sim2sim/Fourier_mini`（N1 sim2sim 与部署脚本）、`src/convetor_data`（pkl/csv/npz 转换）、`log_data`。
- 本地微调：G1 脚掌摩擦 `0.6 → 0.8`（`g1_constants` 三处 CollisionCfg，相应断言在 `tests/test_g1_constants.py` 改为读取配置值）；跟踪任务 anchor 位置奖励项加了 `0.02` 偏置（`tasks/tracking/mdp/rewards.py`）。

## 升级同步方式

```bash
git remote add upstream https://github.com/mujocolab/mjlab.git
git fetch --tags upstream
git merge v1.6.1            # 冲突集中在 N1 定制文件
```
详细流程见 [FORK_SYNC_GUIDE.md](FORK_SYNC_GUIDE.md)。

## 引用

mjlab 论文与引用格式见上游 [README](https://github.com/mujocolab/mjlab) 与 [arXiv:2601.22074](https://arxiv.org/abs/2601.22074)。本项目遵循上游 Apache-2.0 许可，`src/mjlab/utils/lab_api/` 源自 NVIDIA Isaac Lab（BSD-3-Clause）。
