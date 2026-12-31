# LIBERO 连续规划对照实验

基线为 RLinf/RPent 的 3239ba75a68f227d844f1bc436bdad07cf005c4a（#551）。本目录将 continuous-rpent-v3-20261223 分支的 3c91e00 与后续 V6 精简版、P0、P1 仿真改动固化为独立客户端。默认 RPent CLI 不变。只覆盖 LIBERO，未迁移 Franka 真机控制。

## 运行方式

使用与 P1 相同的 Linux 环境。客户端需要 Python 3.12、P1 的 RPent 与 RUAInfer 客户端依赖、可导入的 RUAInfer 和 standard、可用的 nono 沙箱与原 Python worker 所需库。仿真进程使用单独的 LIBERO、RLinf、MuJoCo、OSMesa 环境和标准 LIBERO 资产。请在普通非 root 用户下运行。权重、令牌、第三方仓库、运行日志和环境本身不包含在分支中。

```bash
# 在仓库根目录，先激活原 P1 客户端 venv 并配置其依赖路径
bash experiments/lento/test.sh

# 确认 19158 空闲、两个推理服务就绪，LIBERO_CONFIG_PATH 已指向有效配置
export SIM_PYTHON=/path/to/sim-venv/bin/python
export SIM_DEPS=/path/to/directory-containing-RLinf-and-LIBERO
bash experiments/lento/benchmark/run.sh /path/to/run/fusion_main551
```

测试脚本在私有临时目录装配客户端并运行队列、制动、速度衔接及离线环境测试。benchmark/run.sh 为独立复现入口。H100 对照使用已有服务队列和 CPU 环境服务启动器，调用同一 build.py 和 trace_lib.py，沿用 P1 原有的进程隔离、模型启动、超时及异常重试配置。单局输出目录沿用 V4 名称以兼容原统计器。

## 接入边界

- build.py 从当前 checkout 复制 rpent、robots、components 到新目录。modules 提供隔离的 Lento Planner、Python 执行、旧会话协议、连续控制和 XR3 环境接口，保留 P1 提示词与反馈格式。组装后逐文件校验 rpent/tools 未发生变化，不依赖 V3 仓库和历次补丁脚本。
- 新版 Toolkit、ToolScheduler、ToolSpec 直接来自当前 main。LentoLiberoToolkit 通过 provider 注册 8 个工具，保留逐步观测钩子、Molmo3 定位、动作预算和停止确认。未将 Lento 动作替换成通用 MetaWorld 技能，也未把连续规划改写成上游默认 stateless planner。
- client/v6.py 管理 KEEP、默认动作代码和 INTERRUPT。P0 只在同一 motion_id 停稳并且 TCP 平移偏差不超过 5 mm 时复用制动期方案。client/p1.py 对可解析、夹爪一致、方向兼容的动作进行有界平移前馈，不改定位点。动作分别计费并返回回执。
- client/multivision.py 和 anchor.py 维护空表动态注册、后台轮询和目标更新。client/trace_lib.py 串起观测、控制和日志，isolation.py 为每局单独隔离前缀缓存。

## 对照协议

| 项目 | 配置 |
|---|---|
| 仿真 | CPU OSMesa，LIBERO standard libero_10，XR3 reset，单环境串行 |
| 样本 | 任务 0、1、2、3、5 各 seed 0、1，顺序见 benchmark/plan.txt |
| Planner | Lento-1.0，Qwen3.8-27B step3230 合并权重，TP4，GPU 4–7，DFlash2 K=7，端口 26863 |
| 感知 | Molmo3-8B，GPU 2，vLLM-Omni，内部 28433，适配器 28434 |
| 预算 | 输出 384 token，关闭 thinking 与独立 Observer，80 个实际动作，KEEP 不计费 |

将 P1 原始结果置于输出目录同级的 fusion_v6p1 下。在该父目录运行 benchmark/summary.py 和 benchmark/continuity.py。两组只取共同完成且初始图像哈希相同的局。host_error 必须保留在异常目录并重新测试，不能记为成功。

成功率使用环境原生回执。动作重叠率统计实际执行动作所属轮的 Planner 请求时间中与控制步重叠的比例，规划重叠率覆盖全部有效 Planner 请求，按局平均。跨轮间隔取不同 turn 相邻控制步之间的墙钟空隙，动作间隔取不同动作的控制步间隙。制动步属于执行，另报中断请求到下一动作的时间。轨迹连续性按连续成功移动交界前后的末端位移向量差统计，单位 mm/仿真步，不能直接当作真机速度。10 局只能做小样本对照。
