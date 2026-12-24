#!/usr/bin/env python3
"""Compare finished material runs with independently scored FLUKA references."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_sigma101_material_cases import CASES, DENSITY, REFERENCE, WORK, digest, material, readcsv, write

X = (np.arange(2000)+.5)*.02
SCORES = ('matched_protons','primary','secondary')
COLORS = {'FLUKA':'#232323','11x11':'#2570a9','21x21':'#d04e27'}


def ready(p):
    return p.is_file() and json.loads(p.read_text())['complete']


def normalize(y):
    assert np.isfinite(y).all() and np.max(y)>0
    return np.maximum(y,0)/np.max(y)


def plateau(f):
    idx=np.where(f[:f.argmax()+1]>=.5*f.max())[0][0]
    proximal=float(np.interp(.5*f.max(), f[idx-1:idx+1], X[idx-1:idx+1])) if idx else 0.
    if proximal == 0.:  # Entrances already above half maximum do not have a proximal crossing.
        proximal=40.
    end=min(6.,proximal)
    return (X<end)&(f>.1*f.max()),end


def stats(y,target,mask):
    a=(y-target)[mask]
    b=(100*(normalize(y)-normalize(target)))[mask]
    return dict(bins=int(mask.sum()),mae_MeV_per_cm=float(np.abs(a).mean()),rmse_MeV_per_cm=float(np.sqrt(np.mean(a*a))),
        mae_pp=float(np.abs(b).mean()),rmse_pp=float(np.sqrt(np.mean(b*b))))


def gather(case):
    paths=[WORK/'fluka/reference'/case/str(seed) for seed in REFERENCE[case]]
    if not all(ready(p/'status.json') for p in paths):
        return None
    weight=[json.loads((p/'status.json').read_text())['histories'] for p in paths]
    fs=[readcsv(p/'dose.csv') for p in paths]
    for f in fs:
        np.testing.assert_allclose(f['depth_cm'].reshape(-1,2).mean(1),X,atol=1e-12,rtol=0)
    def ref(key):
        return np.average([f[key].reshape(-1,2).mean(1) for f in fs],axis=0,weights=weight)
    ref_full=ref('total')
    prim,sec=ref('beam_primary'),ref('chart')
    curves={'FLUKA':dict(zip(SCORES,(prim+sec,prim,sec)))}
    density=DENSITY[material(case)]
    for n in (11,21):
        out=WORK/case/f'angle{n}/full'
        status=out/'status.json'
        if not ready(status):
            continue
        manifest=json.loads(status.read_text())
        for f,h in manifest['output_sha256'].items():
            assert digest(out/f)==h
        pp=readcsv(out/'dose_components_audit.csv')
        ss=readcsv(out/'secondary_score_partition.csv')
        for a in (pp,ss):
            np.testing.assert_allclose(a['depth_cm']-.01,X,atol=2e-11,rtol=0)
        run_manifest=json.loads((out/'run_manifest.json').read_text())
        assert run_manifest['density_g_per_cm3']==density
        # strictEnergyDepositionLaneKernel divides the moment by material density.
        # Convert this transverse integral of dose per mass back to MeV/cm.
        p,s=density*pp['primary_continuous'],density*ss['secondary_continuous']
        curves[f'{n}x{n}']=dict(zip(SCORES,(p+s,p,s)))
    return ref_full,curves,dict(seeds=list(REFERENCE[case]),histories=sum(weight),
        gpu_score_to_MeV_per_cm=density,dose_sha256={str(p):digest(p/'dose.csv') for p in paths})


def draw(case, curves, *, subtitle='Primary-101 removal + screened direct secondary proton births'):
    """Plot only Primary and matched Total against their own FLUKA references."""
    fig,axes=plt.subplots(2,2,figsize=(11.69,8.27),sharex=True,layout='constrained')
    fig.suptitle(f'{case} | 40 cm, 2000 depth steps, 500 energy groups\n'
                 +subtitle)
    for row,(score,title,fluka_label) in zip(axes,(
            ('primary','Primary','FLUKA BEAMPART'),
            ('matched_protons','Total (primary + matched secondary)','FLUKA Primary + matched 101 secondary'))):
        for j,ax in enumerate(row):
            for name,components in curves.items():
                y=components[score]
                ax.plot(X,100*normalize(y) if j else y,color=COLORS[name],
                        ls={'FLUKA':'--','11x11':'-','21x21':'-.'}[name],lw=1.5,
                        label=fluka_label if name=='FLUKA' else f'GPU {name.replace("x"," × ")}')
            ax.set(title=f'{title} | {"Own peak normalized" if j else "Absolute"}',xlim=(0,40),
                   ylabel='Percent of own peak' if j else 'MeV/cm per incident proton')
            if j:
                ax.set_ylim(-2,106)
            ax.grid(alpha=.24)
        row[0].legend(loc='upper right',fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel('Depth (cm)')
    return fig


def report():
    out=WORK/'analysis'; out.mkdir(parents=True,exist_ok=True)
    rows=[]; provenance={}; completed=0
    tmp=out/'idd_comparison.tmp.pdf'
    with PdfPages(tmp) as pdf:
        for case in CASES:
            found=gather(case)
            if found is None:
                continue
            ft,c,provenance[case]=found
            mask,stop=plateau(c['FLUKA'][SCORES[0]])
            assert mask.any()
            fig=draw(case,c)
            pdf.savefig(fig)
            fig.savefig(out/f'{case}_idd.pdf')
            plt.close(fig)
            pairs=[(n,'FLUKA') for n in ('11x11','21x21') if n in c]
            completed+=len(pairs)
            if all(n in c for n in ('11x11','21x21')):
                pairs.append(('21x21','11x11'))
            for a,b in pairs:
                for k in SCORES:
                    for scope,sel in [('global',np.ones(len(X),dtype=bool)),('entrance_plateau',mask)]:
                        y,target=c[a][k],c[b][k]
                        rows.append(dict(case=case,score=k,angle=a,reference=b,scope=scope,
                            plateau_end_cm=stop,**stats(y,target,sel),peak_MeV_per_cm=float(y.max()),
                            ref_peak_MeV_per_cm=float(target.max()),peak_depth_cm=float(X[y.argmax()]),ref_peak_depth_cm=float(X[target.argmax()])))
            cols={'depth_cm':X,'FLUKA_all_particle_dose_context':ft}
            for name,curves in c.items():
                for k,y in curves.items():
                    cols[f'{name}_{k}_MeV_per_cm']=y
                    cols[f'{name}_{k}_own_peak_pct']=100*normalize(y)
            np.savetxt(out/f'{case}_idd.csv',np.column_stack(list(cols.values())),delimiter=',',comments='',header=','.join(cols))
    if provenance:
        tmp.replace(out/'idd_comparison.pdf')
    if rows:
        with (out/'mae_rmse.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(out/'metrics.json',dict(gpu_runs_complete=completed,gpu_runs_requested=6,reference=provenance,metrics=rows,
        absolute_GPU_units='continuous GPU raw score times material density, yielding MeV/cm/incident'))
    lines=['# 40 cm 均匀介质：FLUKA σ101 与匹配次级质子源','',
      f'GPU 完整计算：{completed}/6。最新进行状态见 `../queue_status.json`。','',
      'GPU 计分为初级连续剂量 + 匹配次级连续剂量。FLUKA 对照采用 BEAMPART + 初级非弹性 101 直接产生的、出生动能 ≥1 MeV、朝前且在 ±1 投影角域内的质子剂量。GPU 连续项不把 σ101 的移除能量视作局部沉积。图只画初级和初级＋匹配次级两项，各与同口径的 FLUKA 对照。','',
      '水、骨分别使用两组独立 FLUKA 校准种子；230/100 MeV 的骨共用骨材料表。校准入射能量分别为 110、240 MeV，以覆盖生产入射能量的高能侧。σ101 取加权事件数除以能箱内累计加权真实路程（cm⁻¹），只在可靠箱中心之间插值。材料密度不再乘进 σ101。源项用同一批事件和路径形成能角联合表，各角网格独立投影。','',
      '绝对剂量单位核对：GPU 的严格剂量核先除以密度，汇报 MeV/cm/入射质子时，对 GPU 的初、次级连续计分乘回该材料密度（水 1，骨 1.757 g/cm³）。这是单位换算，不是经验倍率；峰归一结果不变，FLUKA 参考已按此单位存储。','',
      '固定使用各材料的 FLUKA 停止本领；水使用已归档的零路径截距 T，骨使用原方程 T。不用经验倍率，不启用 Water230 专用的核弹性跳跃表。','',
      '全域为 0–40 cm 的 2000 个中心。入口平台取深度 <6 cm、在参考的前沿半高点之前且参考匹配剂量 >其峰值 10% 的箱；若入口已高于半峰则只用 6 cm 与 10% 限制。绝对量单位 MeV/cm/入射质子；归一化为各曲线除各自峰值后的百分点。FLUKA 0.01 cm 原生分箱相邻两箱取均值；GPU 以 0.02 cm 箱中心对齐，不平移峰值。','',
      '|算例|网格|比较对象|区间|绝对 MAE / RMSE|峰归一化 MAE / RMSE (pp)|','|:--|:--|:--|:--|--:|--:|']
    for r in rows:
        if r['score']=='matched_protons':
            lines.append(f"|{r['case']}|{r['angle']}|{r['reference']}|{r['scope']}|{r['mae_MeV_per_cm']:.6f} / {r['rmse_MeV_per_cm']:.6f}|{r['mae_pp']:.6f} / {r['rmse_pp']:.6f}|")
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(f'Report refreshed: FLUKA {len(provenance)}/3, GPU {completed}/6',flush=True)


if __name__=='__main__':
    report()
