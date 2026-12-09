# Pendulum Reliability Lab：反例驱动的鲁棒控制与失效诊断

这个项目适合展示给**机器人软件、控制算法、机器人仿真开发**岗位。技术载体是单摆，主问题是：离线设计的控制策略遇到真实参数偏差和执行延迟时，怎样发现失效、区分原因，并验证改进？

[在线交互展示](https://sherrywang2017.github.io/pendulum-reliability-lab/) · [English README](README.md) · [完整实测报告](docs/evidence/RESULTS.zh-CN.md) · [方法与公式](docs/METHODS.md) · [求职讲解材料](docs/PORTFOLIO.zh-CN.md)

## 核心工作

1. 在独立的 48 个模型场景上寻找标称策略的失败案例，按稳定失败、末秒角度 RMS 和累计代价排序，再按参数距离选择 3 个有差异的模型。
2. 将这 3 个模型与标称模型组成有限模型集合，训练 min-max 价值迭代策略；与能量控制、标称 VI、预设模型集合、近似最短时间 VI 比较。
3. 在提前生成、未参与模型选择的 80 个参数与初态场景上统一评估，公开逐场景数据、置信区间、失败地图和去除局部 LQR 的消融。
4. 针对实测发现的执行延迟问题，用测量状态、待执行指令队列和标称模型预测指令到达时的状态，单独比较补偿效果。

这里的贡献是可检查的工程方案和证据链。能量成型、LQR、min-max Bellman 更新和延迟状态预测都有已有方法基础，不宣称原创控制理论。采样到的“反例”是仿真失败场景，没有形式化反例或全域验证含义。

## 已运行的结果

| 控制器 | 留出场景成功数 | 平均二次代价，含失败 | 平均控制能耗指标 ∫u²dt |
| --- | ---: | ---: | ---: |
| 能量成型＋LQR | 63/80 | 163.53 | 12.85 |
| 标称模型 VI＋LQR | 76/80 | 95.87 | 11.83 |
| 预设四模型 min-max VI＋LQR | 71/80 | 101.29 | 18.30 |
| 反例选择四模型 min-max VI＋LQR | 80/80 | 64.36 | 8.63 |
| 近似最短时间 VI＋LQR | 63/80 | 214.92 | 22.28 |

成功要求在 10 s 仿真的最后至少 1 s，持续满足 |角度误差| < 0.15 rad、|角速度| < 0.3 rad/s。所有混合控制器使用相同的标称局部 LQR、切换阈值和 ±3 N·m 输入上限。

反例驱动策略在本次留出样本上挽救了标称策略的 4 个失败，没有退步场景；但精确配对检验 p = 0.125，不能声称成功率提升已达到常用显著性标准。80/80 只描述这次实验，不代表任意参数和真实设备都能成功。

![留出集比较](docs/evidence/figures/holdout.png)

更值得解释的两个发现：预设极端模型集合在这里反而降低成功率，说明“扩大不确定集合”有保守性代价；参数鲁棒性不能自动解决时延。针对后者的 14 个诊断场景，已知固定延迟预测将通过数从 8 提高到 12，仍有 2 个失败。这部分是发现问题后设计的诊断，不能当作第二个独立留出实验。

![参数失效地图](docs/evidence/figures/failure_atlas.png)

## 运行和查看

Windows 下在项目目录执行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run.ps1 -Quick
powershell -ExecutionPolicy Bypass -File scripts/run.ps1
```

首次需要从标准 Python 包源安装依赖。完整运行结束后，直接用浏览器打开 `results/full/index.html`。回放数据嵌入 HTML，本地打开即可查看。无需安装即可访问[在线展示页](https://sherrywang2017.github.io/pendulum-reliability-lab/)；离线版本在 `docs/evidence/index.html`。

GitHub Pages 自动发布 `main` 分支中已提交的 `docs/evidence` 目录。在线展示保留完整实验结果，不会用 CI 的 quick 冒烟实验覆盖。

跨平台命令、单场景重放、数值积分检查和 CI 定义见 [英文 README](README.md)。主程序只依赖 NumPy 和 Matplotlib，不需要安装 Drake；另附可选的 Drake 动力学对照测试，本机尚未运行该对照。

## 展示顺序

先讲失效问题，再展示一组“标称失败、反例驱动策略成功”的轨迹，随后给出完整留出集和失败地图，最后解释为什么还需要延迟预测。不要只播放一个成功动画，也不要把所有模型都说成经过实物验证。

适用范围、公式、实验条件和真实局限见 [方法文档](docs/METHODS.md)；可直接准备面试的讲法见 [职业展示材料](docs/PORTFOLIO.zh-CN.md)。
