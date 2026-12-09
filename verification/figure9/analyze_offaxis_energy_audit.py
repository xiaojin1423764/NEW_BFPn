"""Summarize fixed-angle path identity and independent energy-kernel checks."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_offaxis_energy_audit import OUT
from run_low_energy_stopping_audit import write


def load_case(energy,node,kind,suffix=''):
    folder=OUT/f'water{energy}_node{node}_{kind}{suffix}'
    status=json.loads((folder/'status.json').read_text());assert status['complete']
    manifest=json.loads((folder/'run_manifest.json').read_text())
    state=np.fromfile(folder/'primary_moments.bin').reshape(manifest['steps'],500,10)
    return state,manifest


def main():
    rows=[];curves=[]
    for energy,node in [(230,63),(230,97),(100,63),(100,97)]:
        off,mo=load_case(energy,node,'offaxis')
        axial,ma=load_case(energy,node,'axial_path')
        assert mo['steps']==ma['steps']==2000
        assert abs(ma['length_cm']/mo['length_cm']-mo['sqrtq'])<1e-12
        for k in range(2):
            err=float(np.linalg.norm(off[:,:,k]-axial[:,:,k])/np.linalg.norm(axial[:,:,k]))
            mx=float(abs(off[:,:,k]-axial[:,:,k]).max())
            rows.append(dict(energy_MeV=energy,node=node,u=mo['u'],v=mo['v'],sqrtq=mo['sqrtq'],
                component=f'psi{k+1}',relative_L2=err,max_abs=mx))
            assert err<1e-11
        for depth in [2,6,20,30]:
            if depth>mo['length_cm']:continue
            step=round(depth/.02)-1
            curves.append((energy,node,depth,off[step,:,:2],axial[step,:,:2]))

    with (OUT/'same_step_path_identity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    checks=json.loads((OUT/'operator_validation/validation.json').read_text());assert checks['complete']
    center,cm=load_case(230,60,'offaxis','_dx002')
    axial,am=load_case(230,60,'axial_path','_dx002')
    center_err=float(np.linalg.norm(center[:,:,:2]-axial[:,:,:2])/np.linalg.norm(axial[:,:,:2]))
    assert center_err<1e-14
    a=np.fromfile(OUT/'water230_node97_offaxis_dx002/primary_moments.bin').reshape(2000,500,10)
    b=np.fromfile(OUT/'water230_node97_offaxis_dx002_uncached/primary_moments.bin').reshape(2000,500,10)
    np.testing.assert_array_equal(a,b)
    cache=dict(max_abs=0.,relative_L2=0.)
    write(OUT/'analysis.json',dict(complete=True,same_step_path_identity=rows,
        center_fixed_step_relative_L2=center_err,cache_vs_uncached=cache,
        production_operator_validation=checks,
        scope='Fixed single angular node; angle/transverse diffusion off; 0.02 cm off-axis step; axial step sqrt(q)*0.02 cm; original T.',
        meaning='Exact discrete characteristic/path-length identity; not a validation of angular diffusion or FLUKA.'))

    E=1+(np.arange(500)+.5)*259/500
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for col,(energy,node) in enumerate([(230,63),(230,97)]):
        for j,depth in enumerate([6,20,30]):
            found=[x for x in curves if x[0]==energy and x[1]==node and x[2]==depth]
            if not found:continue
            _,_,_,off,ref=found[0]
            axes[0,col].plot(E,off[:,0],label=f'{depth:g} cm')
            axes[0,col].plot(E,ref[:,0],ls=':')
            axes[1,col].plot(E,off[:,1],label=f'{depth:g} cm')
            axes[1,col].plot(E,ref[:,1],ls=':')
        u=(node%11-5)/6;v=(node//11-5)/6
        axes[0,col].set_title(f'Water{energy}, (u,v)=({u:.3f},{v:.3f})')
        axes[0,col].set_ylabel('Physical-current ψ₁')
        axes[1,col].set_ylabel('Physical-current ψ₂')
        for r in range(2):
            axes[r,col].set(xlabel='Energy (MeV)',xlim=(0,260));axes[r,col].grid(alpha=.2)
        axes[0,col].legend(fontsize=7)
    fig.suptitle('Same step: off-axis depth x versus axial path s=√q x (solid versus dotted)')
    fig.savefig(OUT/'same_step_path_identity.png',dpi=160);plt.close(fig)

    lines=['# 独立 √q 离轴能量推进验证','',
      '**固定方向下，当前 CUDA 能量推进满足精确路径长度等价：离轴推进一步 Δx，与轴向推进一步 √q·Δx 后，ψ₁、ψ₂ 全能谱逐点相同至浮点误差。** 该结果只验证能量推进的路径缩放，不验证角扩散解或其相对 FLUKA 的物理准确度。','',
      '## 生产算子逐项核查','',
      '从 production CUDA 原样提取能量算子、S/T/灾变移除因子构造、coalesced 求解和 streaming 求解。在77个矩形角节点（du≠dv）、两个空间面、ρ=1.757下分别测试 S-only、T-only、loss-only、三项共同开启，并覆盖 T 加权/不加权 penalty 与两种边界闭合。逐项比较 L(√q) 与 √q·L(1)。','',
      '| 检查 | 最大误差 |','|---|---:|',
      f"| 算子齐次缩放 `L(√q)=√q L(1)` | {checks['max_operator_homogeneity_scaled_error']:.3e} |",
      f"| GPU 两种存储路径 vs CPU 稀疏直接解 | {max(r['relative_L2'] for r in checks['rows']):.3e} |",
      f"| 常数灾变率 vs 精确 CN 公式 | {max(r.get('exact_loss_CN_relative_L2',0) for r in checks['rows']):.3e} |",
      '| 缓存 vs 不缓存的完整 ψ 历史 | 逐位相同 |','',
      '## 逐步路径长度对照','',
      '将同一入口能谱放在选定离轴角节点，并按 q⁻³ᐟ² ψ 保持相同物理电流。关闭角扩散和横向输运后，方向保持不变。离轴运行每步 Δx=0.02 cm；轴向参考使用相同能量网格、相同步数，每步长度取 Δs=√q·0.02 cm。这样两边每一步的 CN 能量矩阵相同，可检验 S、T、loss、能量边界及缓存整体行为。全部使用原 T。','',
      '| 能量 MeV | (u,v) | √q | ψ₁ 相对 L2 | ψ₂ 相对 L2 | 最大绝对差 |','|---:|---|---:|---:|---:|---:|']
    grouped={}
    for r in rows:grouped.setdefault((r['energy_MeV'],r['node']),[]).append(r)
    for (energy,node),rr in grouped.items():
        z=rr[0]
        lines.append(f"| {energy} | ({z['u']:.4f}, {z['v']:.4f}) | {z['sqrtq']:.9f} | {rr[0]['relative_L2']:.3e} | {rr[1]['relative_L2']:.3e} | {max(x['max_abs'] for x in rr):.3e} |")
    lines += ['',f'中心方向固定步长对照 relative L2={center_err:.3e}。缓存/非缓存能量因子生成与推进得到完全相同的 ψ。', '',
      '## 解释','',
      '生产算子在原有生成元内对 S、T 和灾变移除各乘一次 √q。CN 左、右两端都含同一个生成元，是时间离散，不会在同一步重复施加 √q。它的特征线含义是：沿深度 x，粒子按实际路径 s=√q x 经历能损、涨落和灾变移除。固定方向全能谱与 CPU 直接矩阵对照均通过。','',
      '因此此前两个项目开启角扩散后出现 ψ 差异，并非已发现 √q 在当前能量求解中漏乘、重乘或缓存错用。差异是角扩散建立离轴角分布后，经原方程路径长度作用到能谱。下一步应检查实际角扩散解是否正确给出离轴分布及路径高阶矩。本实验不能替代该检查。','',
      '## 文件','',
      '- `same_step_path_identity.png`：各深度 ψ₁、ψ₂ 叠图，实线为离轴、虚线为对应轴向路径。',
      '- `same_step_path_identity.csv`、`analysis.json`：全历程误差与摘要。',
      '- `operator_validation/validation.json`：CPU 直接解、项级缩放与缓存布局证据。',
      '- `run_offaxis_energy_audit.py`、`verify_offaxis_energy_operator.py`、`analyze_offaxis_energy_audit.py`：复现脚本。','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps({'same_step':rows,'operator_max_homogeneity':checks['max_operator_homogeneity_scaled_error'],
        'gpu_reference_max':max(r['relative_L2'] for r in checks['rows']),'center':center_err},indent=2))


if __name__=='__main__':main()
