"""Standard scientific plots and a self-contained, offline experiment viewer."""
import csv
import html
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"pendulum-reliability-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .model import wrap
from .value_iteration import ValuePolicy


COLORS = {"energy_lqr": "#b7b4aa", "nominal_vi": "#4999dc", "fixed_robust_vi": "#e9ae51",
          "mined_robust_vi": "#4fc9a7", "min_time_vi": "#b092e8"}


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def render_report(out, summary, traces):
    out = Path(out); figures = out/"figures"; figures.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "#101b29", "axes.facecolor": "#101b29", "text.color": "#dce6f0",
                         "axes.labelcolor": "#dce6f0", "xtick.color": "#a5b3c4", "ytick.color": "#a5b3c4",
                         "axes.edgecolor": "#4c5e72", "grid.color": "#334457", "font.size": 10,
                         "savefig.facecolor": "#101b29", "svg.fonttype": "none"})
    def save(fig, name):
        fig.savefig(figures/f"{name}.svg", bbox_inches="tight", metadata={"Creator": None})
        fig.savefig(figures/f"{name}.png", dpi=150, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)
    groups = summary["holdout"]
    names = list(groups)
    rates = np.array([groups[n]["success_rate"] for n in names])
    ci = np.array([groups[n]["wilson_95"] for n in names]).T
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].barh(names, rates*100, color=[COLORS[n] for n in names])
    axes[0].errorbar(rates*100, np.arange(len(names)), xerr=np.array([rates-ci[0], ci[1]-rates])*100, fmt="none", ecolor="#e5edf6", capsize=3)
    axes[0].set(xlim=(0, 105), xlabel="Success rate (%) / Wilson 95% interval", title=f"Untouched holdout: {groups[names[0]]['n']} paired cases")
    axes[0].grid(axis="x", alpha=0.4)
    for name in names:
        g = groups[name]
        axes[1].scatter(g["mean_effort_all"], g["mean_terminal_rms_all"], s=100, color=COLORS[name], label=name)
    axes[1].set(xlabel="Mean control effort (N²m²s); all cases", ylabel="Mean final-second angle RMS (rad)", title="Reliability / actuator cost trade-off")
    axes[1].legend(fontsize=8, facecolor="#101b29", labelcolor="#dce6f0"); axes[1].grid(alpha=.4)
    fig.tight_layout(); save(fig, "holdout")
    atlas = read_csv(out/"atlas.csv")
    masses = sorted({float(r["mass_kg"]) for r in atlas}); lengths = sorted({float(r["length_m"]) for r in atlas})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, name in zip(axes, ("energy_lqr", "nominal_vi", "mined_robust_vi")):
        matrix = np.zeros((len(masses), len(lengths)))
        for row in atlas:
            if row["controller"] == name:
                matrix[masses.index(float(row["mass_kg"])), lengths.index(float(row["length_m"]))] = row["success"] == "True"
        im = ax.imshow(matrix, origin="lower", vmin=0, vmax=1, cmap=matplotlib.colors.ListedColormap(["#d66565", "#4fc9a7"]),
                       extent=(lengths[0], lengths[-1], masses[0], masses[-1]), aspect="auto", interpolation="nearest")
        ax.set(xlabel="Length (m)", ylabel="Mass (kg)", title=name)
        ax.scatter([.5], [1.], marker="x", color="#102030", s=70)
    fig.suptitle("Failure atlas: down/rest, damping=0.1; green=success, red=failure; ×=nominal")
    fig.tight_layout(); save(fig, "failure_atlas")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for name in names:
        tr = traces[f"{name}__selected_holdout"]
        x = np.array(tr["x"]); t = np.array(tr["t"])
        axes[0].plot(t, wrap(x[:, 0]-np.pi), color=COLORS[name], label=name)
        axes[1].plot(t, x[:, 1], color=COLORS[name])
        raw = read_csv(out/"traces"/f"{name}__selected_holdout.csv")
        axes[2].plot([float(r["time_s"]) for r in raw[:-1]], [float(r["applied_nm"]) for r in raw[:-1]], color=COLORS[name])
    axes[0].legend(fontsize=8, ncol=2, facecolor="#101b29", labelcolor="#dce6f0")
    for ax, label in zip(axes, ("Angle error (rad)", "Speed (rad/s)", "Applied torque (Nm)")):
        ax.set_ylabel(label); ax.grid(alpha=.4)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Selected holdout example (post-hoc illustration; use full holdout for claims)")
    fig.tight_layout(); save(fig, "counterexample")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    nominal = ValuePolicy.load(out/"policies/nominal.npz")
    robust = ValuePolicy.load(out/"policies/mined_robust.npz")
    for policy, name in ((nominal, "nominal"), (robust, "mined robust")):
        axes[0].semilogy(policy.statistics["residual_history"], label=name)
    axes[0].set(xlabel="Iteration", ylabel="Bellman update ∞ norm", title="Numerical convergence")
    axes[0].legend(facecolor="#101b29", labelcolor="#dce6f0"); axes[0].grid(alpha=.4)
    a, v = nominal.grid.axes
    for ax, policy, title in zip(axes[1:], (nominal, robust), ("Nominal value", "Mined min-max value")):
        img = ax.pcolormesh(a, v, policy.values.T, shading="auto", cmap="magma")
        ax.set(xlabel="Angle (rad)", ylabel="Speed (rad/s)", title=title)
        fig.colorbar(img, ax=ax, shrink=.8)
    fig.tight_layout(); save(fig, "value_functions")
    operations = read_csv(out/"operational.csv")
    scenarios = list(dict.fromkeys(r["scenario"] for r in operations))
    fig, ax = plt.subplots(figsize=(12, 4))
    data = [[float(next(r["terminal_rms_rad"] for r in operations if r["controller"] == n and r["scenario"] == s)) for s in scenarios] for n in names]
    image = ax.imshow(data, cmap="magma", aspect="auto", vmin=0, vmax=np.pi)
    ax.set_yticks(range(len(names)), names); ax.set_xticks(range(len(scenarios)), scenarios, rotation=25, ha="right")
    ax.set_title("Operational stress: final-second angle RMS; delay/noise not included in robust training")
    fig.colorbar(image, ax=ax, label="RMS (rad)")
    fig.tight_layout(); save(fig, "operational")
    comparison_rows = []
    for name, g in groups.items():
        comparison_rows.append(f"| {name} | {g['successes']}/{g['n']} | {100*g['success_rate']:.1f}% | {100*g['wilson_95'][0]:.1f}–{100*g['wilson_95'][1]:.1f}% | {g['mean_cost_all']:.2f} | {g['mean_effort_all']:.2f} |")
    paired = summary["paired"]
    md = f"""# 实测结果：反例驱动的单摆鲁棒控制

本文件由实验脚本生成；数据源为同目录 CSV/JSON。运行模式：{'quick（冒烟运行）' if summary['quick'] else 'full'}，随机种子 {summary['seed']}。

## 独立留出场景

每个场景固定一组真实模型参数和初态；所有控制器接受相同场景。成功指最后至少 1 s 始终满足 |角度误差| < 0.15 rad 且 |角速度| < 0.3 rad/s。仅经过最高点不算成功。

| 控制器 | 成功/总数 | 成功率 | Wilson 95% 区间 | 平均二次代价（全部场景） | 平均 ∫u²dt |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(comparison_rows)}

反例驱动鲁棒策略相对标称 VI 的成功率变化为 {100*paired['delta_success_rate']:+.1f} 个百分点；按场景配对 bootstrap 95% 区间为 [{100*paired['paired_bootstrap_95'][0]:+.1f}, {100*paired['paired_bootstrap_95'][1]:+.1f}] 个百分点。挽救 {paired['rescued']} 个，退步 {paired['regressed']} 个。区间包含 0 时，不能据此声称成功率有稳定提升。该区间只描述本次场景分布与抽样，不覆盖真实硬件分布偏差。

精确双侧 McNemar 检验 p = {paired['mcnemar_exact_two_sided_p']:.4f}。差异场景较少时，bootstrap 区间可能显得乐观，应同时查看精确配对检验；p ≥ 0.05 时，不应声称成功率差异已达到常用的 5% 显著性标准。

![留出集结果](figures/holdout.png)

## 失效地图与案例

地图固定下垂静止初态、阻尼 0.1 N·m·s/rad；质量和长度按网格变化。地图用于诊断，不参与训练或模型选择。

![失效地图](figures/failure_atlas.png)

以下案例按“优先挽救失败，再看末秒 RMS 改善”从评估结果中事后挑选，是解释性展示，不能代替完整统计。案例：{summary['selected_demo']['scenario']['name']}。精确参数见 summary.json。

![案例轨迹](figures/counterexample.png)

## 算法收敛与运行干扰

![价值函数与残差](figures/value_functions.png)

![延迟噪声等压力测试](figures/operational.png)

延迟、噪声、推力及执行器衰减未被纳入 min-max 训练，因此这里检验泛化与剩余风险，不宣称保证。各单项结果见 operational.csv；去除局部 LQR 的消融见 local_stabilizer_ablation.csv。

## 已知延迟的预测补偿

在发现固定执行延迟会破坏稳定后，单独加入指令队列状态预测：使用当前测量状态、已发出的待执行指令和标称模型，预测新指令到达执行器时的状态。没有读取真实模型参数或未来状态。

![延迟补偿](figures/delay_compensation.png)

这是观察失效后设计的针对性诊断，不是新增独立留出集。覆盖 0、20、40、80、120、160、200 ms，每个延迟分别测试标称模型及带噪声的偏差模型。逐项结果见 delay_compensation.csv，总结见 delay_summary.json。假设延迟已知且固定，不支持据此宣称未知时延或抖动已解决。

## 复现与边界

- 10 s 仿真，20 ms 采样保持控制；每控制周期 4 个 RK4 子步。规划步长 60 ms，规划与评估不用同一个离散步长。
- 所有 VI 混合控制器共享同一个标称 LQR 与切换阈值；局部控制贡献不能计为鲁棒 VI 的单独功劳。
- min-max 每一步可以选择不同模型；评估场景中真实模型保持固定。因此这是保守近似，不是对连续参数区间的鲁棒稳定性证明。
- 仅为二维力矩受限点质量单摆软件仿真。没有硬件、实时调度、复杂机器人或安全认证证据。
- 训练耗时和推理分位数见 summary.json，受硬件、Python、轨迹及局部 LQR 占比影响。
"""
    (out/"RESULTS.zh-CN.md").write_text(md, encoding="utf-8-sig")
    table = "".join(f"<tr><td>{html.escape(n)}</td><td>{g['successes']} / {g['n']}</td><td>{100*g['success_rate']:.1f}%</td><td>{g['mean_cost_all']:.1f}</td></tr>" for n, g in groups.items())
    payload = json.dumps(traces, allow_nan=False).replace("<", "\\u003c")
    page = PAGE.replace("__TABLE__", table).replace("__DATA__", payload).replace("__N__", str(groups[names[0]]["n"]))
    page = page.replace("__DELTA__", f"{100*paired['delta_success_rate']:+.1f}")
    (out/"index.html").write_text(page, encoding="utf-8")


PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pendulum Reliability Lab — Experiment Report</title>
<meta name="description" content="Failure-guided robust pendulum control: compare five controllers, explore failure atlases, and replay measured trajectories.">
<style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#09121e;color:#e3ecf7}*{box-sizing:border-box}body{margin:0}main{max-width:1200px;margin:auto;padding:44px 28px}header{border-bottom:1px solid #304053;padding-bottom:30px}.eyebrow{color:#4fc9a7;letter-spacing:.18em;font:12px monospace}h1{font-size:clamp(32px,6vw,62px);letter-spacing:-.045em;max-width:900px;line-height:1.02;margin:18px 0}p{line-height:1.7;color:#aabbd0;max-width:800px}.tag{font:12px monospace;color:#e9ae51}.stats{display:flex;gap:16px;margin:28px 0}.stat{flex:1;padding:20px;background:#101b29;border:1px solid #293b50}.number{font-size:32px;color:#4fc9a7}.label{font-size:12px;color:#aabbd0}section{margin-top:44px}h2{font-size:23px;letter-spacing:-.02em}img{display:block;width:100%;border:1px solid #293b50;background:#101b29}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:13px;border-bottom:1px solid #293b50}th{color:#aabbd0;font-weight:400}.viewer{display:grid;grid-template-columns:1fr 1fr;gap:24px;background:#101b29;padding:24px;border:1px solid #293b50}canvas{width:100%;height:auto;border:1px solid #293b50}select,button,input{font:inherit;padding:8px;background:#192b40;color:#e3ecf7;border:1px solid #486078;margin-bottom:12px}input{width:100%}.details{white-space:pre-wrap;font:13px/1.7 monospace;color:#aabbd0}a{color:#4fc9a7}.note{border-left:3px solid #e9ae51;padding-left:18px}footer{margin-top:44px;padding-top:20px;border-top:1px solid #293b50;color:#aabbd0;font-size:12px}@media(max-width:700px){.viewer{grid-template-columns:1fr}.stats{flex-direction:column}main{padding:24px 16px}td,th{padding:8px;font-size:12px}}
</style><main><header><div class="eyebrow">CONTROL ENGINEERING / REPRODUCIBLE EVIDENCE</div><p><a href="https://github.com/sherrywang2017/pendulum-reliability-lab">Source code and reproduction instructions</a></p><h1>When does an optimal policy stop being reliable?</h1><p>A torque-limited pendulum as a controlled test bed for model mismatch. Mine failures, build a finite-model min-max policy, and evaluate it on untouched parameter and initial-state draws.</p><div class="tag">OFFLINE REPORT · NO SERVER · SIMULATION ONLY</div></header>
<div class="stats"><div class="stat"><div class="number">__N__</div><div class="label">Paired holdout cases per controller</div></div><div class="stat"><div class="number">__DELTA__ pp</div><div class="label">Mined robust − nominal success rate</div></div><div class="stat"><div class="number">±3 Nm</div><div class="label">Shared control torque limit</div></div></div>
<section><h2>01 / Held-out evidence</h2><p>Success requires remaining within 0.15 rad and 0.3 rad/s for the final second. Intervals and paired comparisons are in <a href="summary.json">summary.json</a>. All-case costs include failures.</p><table><thead><tr><th>Controller</th><th>Successes</th><th>Success rate</th><th>Mean quadratic cost</th></tr></thead><tbody>__TABLE__</tbody></table><img src="figures/holdout.svg" alt="Held-out success intervals and control effort"></section>
<section><h2>02 / Where the policies fail</h2><p>Same down/rest start, varying true mass and length. This diagnostic atlas does not participate in training or model selection.</p><img src="figures/failure_atlas.svg" alt="Failure atlas across physical parameters"></section>
<section><h2>03 / Replay a trajectory</h2><p>The selected holdout is a post-hoc illustration. Use the complete table above to assess performance.</p><div class="viewer"><div><label>Controller <select id="controller"></select></label><br><label>Case <select id="case"><option value="nominal">Nominal down/rest</option><option value="selected_holdout">Selected holdout</option></select></label><canvas id="scene" width="600" height="420" aria-label="Pendulum trajectory animation"></canvas><input id="scrub" aria-label="Playback time" type="range" min="0" max="250" value="0"><button id="play">Play / pause</button><span id="time"></span></div><div><h3 id="state">State</h3><div class="details" id="details"></div><p>θ = 0 is down; θ = π is up. The replay uses recorded states and does not rerun the controller.</p></div></div><img src="figures/counterexample.svg" alt="Selected holdout states and applied torque"></section>
<section><h2>04 / Convergence and operational stress</h2><img src="figures/value_functions.svg" alt="Bellman residuals and value functions"><img src="figures/operational.svg" alt="Delay noise and disturbance tests"><p class="note">A finite-model min-max objective is conservative, and it does not guarantee robustness over the full continuous parameter range. Delay and sensor noise were not included in the training model.</p></section>
<section><h2>05 / Compensating known execution delay</h2><p>A targeted follow-up after observing delay failures. Predict the state at command arrival using the measured state, pending commands, nominal dynamics, and known fixed delay. This is a diagnostic, not another untouched holdout.</p><img src="figures/delay_compensation.svg" alt="Known-delay state prediction comparison"><p><a href="delay_compensation.csv">All delay results</a> · <a href="delay_design.json">Assumptions and exact cases</a> · <a href="delay_summary.json">Diagnostic summary</a></p></section>
<section><h2>06 / Inspect and reproduce</h2><p><a href="RESULTS.zh-CN.md">Chinese experiment report</a> · <a href="experiment_design.json">Exact scenarios</a> · <a href="holdout.csv">All holdout results</a> · <a href="mining.csv">Mining results</a> · <a href="selected_counterexamples.json">Selected training models</a> · <a href="operational.csv">Operational stress</a> · <a href="local_stabilizer_ablation.csv">Local LQR ablation</a></p><p>python -m pendulum_lab.cli run --out results/full</p></section><footer>Pendulum Reliability Lab · A software control experiment. No hardware validation or novel-theory claim. Classical methods and limitations are documented in the repository.</footer></main>
<script>
'use strict';const data=__DATA__;const names=[...new Set(Object.keys(data).map(k=>k.split('__')[0]))];const sel=document.querySelector('#controller'),cs=document.querySelector('#case'),slider=document.querySelector('#scrub');for(const name of names){const o=document.createElement('option');o.value=name;o.textContent=name;sel.append(o)}let frame=0,playing=false,last=0;const canvas=document.querySelector('#scene'),ctx=canvas.getContext('2d');
function draw(){const tr=data[sel.value+'__'+cs.value];frame=Math.min(frame,tr.t.length-1);slider.max=tr.t.length-1;slider.value=frame;const x=tr.x[frame],theta=x[0],omega=x[1];ctx.fillStyle='#101b29';ctx.fillRect(0,0,600,420);ctx.strokeStyle='#293b50';ctx.lineWidth=1;for(let i=0;i<600;i+=40){ctx.beginPath();ctx.moveTo(i,0);ctx.lineTo(i,420);ctx.stroke()}for(let j=0;j<420;j+=40){ctx.beginPath();ctx.moveTo(0,j);ctx.lineTo(600,j);ctx.stroke()}const px=300+155*Math.sin(theta),py=210+155*Math.cos(theta);ctx.strokeStyle='#4fc9a7';ctx.lineWidth=9;ctx.beginPath();ctx.moveTo(300,210);ctx.lineTo(px,py);ctx.stroke();ctx.fillStyle='#e9ae51';ctx.beginPath();ctx.arc(px,py,18,0,2*Math.PI);ctx.fill();ctx.fillStyle='#dce6f0';ctx.beginPath();ctx.arc(300,210,7,0,2*Math.PI);ctx.fill();document.querySelector('#time').textContent=' '+tr.t[frame].toFixed(2)+' s';document.querySelector('#state').textContent='θ '+theta.toFixed(3)+' rad / ω '+omega.toFixed(3)+' rad/s';const m=tr.metrics;document.querySelector('#details').textContent='Success: '+m.success+'\nSettling time: '+(m.settling_time_s===null?'failed':m.settling_time_s.toFixed(2)+' s')+'\nFinal-second angle RMS: '+m.terminal_rms_rad.toFixed(4)+' rad\nControl effort: '+m.effort_nm2_s.toFixed(2)+' N²m²s\nTorque variation: '+m.torque_variation_nm.toFixed(2)+' Nm\nSaturation: '+(100*m.saturation_fraction).toFixed(1)+'%\nOut-of-grid fallback: '+(100*m.ood_fraction).toFixed(1)+'%'}
sel.onchange=cs.onchange=()=>{frame=0;draw()};slider.oninput=()=>{frame=Number(slider.value);draw()};document.querySelector('#play').onclick=()=>{playing=!playing};function tick(now){if(playing&&now-last>=40){frame=(frame+1)%data[sel.value+'__'+cs.value].t.length;draw();last=now}requestAnimationFrame(tick)}draw();requestAnimationFrame(tick);
</script></html>'''
