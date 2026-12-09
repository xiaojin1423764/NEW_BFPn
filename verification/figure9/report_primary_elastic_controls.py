"""Report empirical energy-only elastic control without IDD fitting."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_primary_elastic_controls import OUT,BASE,EVENT
from run_low_energy_stopping_audit import ROOT,write,digest
from analyze_water_dst import normalized

def savecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    names=['original_sigma_jump64','event_sigma_jump64','event_sigma_jump32','event_sigma_jump128','event_sigma_jump64_dt_half','event_sigma_jump64_dt_quarter']
    folders={'baseline':BASE,'event_sigma_only':EVENT,**{n:OUT/n for n in names}}
    refpath=ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt'
    ref=np.loadtxt(refpath);fx=ref[:,0];fy=normalized(ref[:,1]);rawref=1000*ref[:,1]
    fluka=json.loads((ROOT/'consistent_source_primary_audit/primary_crossing_summary.json').read_text())['rows']
    metrics=[];survival=[];curves={};spectra={};h=259/500;energies=1+(np.arange(500)+.5)*h
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    maincases=['baseline','event_sigma_only','original_sigma_jump64','event_sigma_jump64']
    for label,folder in folders.items():
        assert json.loads((folder/'status.json').read_text())['complete']
        d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        x=d['depth_cm'];raw=d['primary_continuous'];n=len(x);dt=40/n
        y=normalized(raw);err=100*(y-np.interp(x,fx,fy));plateau=(x>0)&(x<6)
        rawerr=raw-np.interp(x,fx,rawref)
        m=np.memmap(folder/'primary_moments.bin',dtype='float64',mode='r',shape=(n,500,8))
        metrics.append({'case':label,'peak_MeV_cm':float(raw.max()),'peak_depth_cm':float(x[raw.argmax()]),
          'full_mae_pp':float(abs(err).mean()),'full_rmse_pp':float(np.sqrt(np.mean(err**2))),
          'plateau_mae_pp':float(abs(err[plateau]).mean()),'plateau_rmse_pp':float(np.sqrt(np.mean(err[plateau]**2))),
          'raw_mae_MeV_cm':float(abs(rawerr).mean()),'raw_rmse_MeV_cm':float(np.sqrt(np.mean(rawerr**2))),
          'raw_dose_min':float(raw.min()),'most_negative_group_J_mass':float(np.minimum(m[:,:,0],0).sum(axis=1).min()*h)})
        curves[label]=(x,raw,y,err)
        for r in fluka:
            dep=r['depth_cm'];i=round(dep/dt)-1;F=m[i,:,0];f=m[i,:,1];mass=h*F.sum()
            mean=np.sum(energies*h*F+h*h/6*f)/mass if abs(mass)>1e-20 else np.nan
            second=np.sum((energies**2*h+h**3/12)*F+energies*h*h/3*f)/mass if abs(mass)>1e-20 else np.nan
            survival.append({'case':label,'depth_cm':dep,'FLUKA_survival':r['fluka_survival_Ege1'],
              'FLUKA_survival_se':r['fluka_survival_se'],'solver_J_mass':float(mass),
              'relative_count_error_percent':float(100*(mass/r['fluka_survival_Ege1']-1)) if r['fluka_survival_Ege1'] else None,
              'FLUKA_mean_MeV':r['fluka_mean'],'solver_signed_mean_MeV':float(mean),
              'FLUKA_variance':r['fluka_variance'],'solver_signed_variance':float(second-mean**2),
              'negative_group_mass':float(h*np.minimum(F,0).sum())})
            if dep in (6.,20.,32.56):spectra[(label,dep)]=F.copy()
        if label in maincases:
            ax[0,0].plot(x,raw,label=label);ax[0,1].plot(x,y,label=label)
            ax[1,0].plot(x,err,label=label)
            rows=[r for r in survival if r['case']==label]
            ax[1,1].plot([r['depth_cm'] for r in rows],[r['solver_J_mass'] for r in rows],'.-',label=label)
    ax[0,0].plot(fx,rawref,'k--',label='FLUKA primary');ax[0,0].set(xlim=(28,34),title='Raw primary continuous score',ylabel='MeV/cm')
    ax[0,1].plot(fx,fy,'k--',label='FLUKA primary');ax[0,1].set(xlim=(0,35),title='Own-peak normalized IDD')
    ax[1,0].set(xlim=(0,35),title='Normalized residual',ylabel='Percentage points')
    ax[1,1].errorbar([r['depth_cm'] for r in fluka],[r['fluka_survival_Ege1'] for r in fluka],yerr=[r['fluka_survival_se'] for r in fluka],fmt='k.',label='FLUKA first crossing')
    ax[1,1].set(title='Primary current / first-passage survival',ylabel='Per incident')
    for a in ax.flat:a.grid(alpha=.25);a.legend(fontsize=7);a.set_xlabel('Depth (cm)')
    fig.savefig(OUT/'primary_elastic_comparison.pdf');plt.close(fig)
    savecsv(OUT/'metrics.csv',metrics);savecsv(OUT/'survival_spectra.csv',survival)
    # Compare resolution on identical depth samples; half-step uses every second row.
    comparisons=[];b=curves['event_sigma_jump64']
    for name in ['event_sigma_jump32','event_sigma_jump128','event_sigma_jump64_dt_half','event_sigma_jump64_dt_quarter']:
        c=curves[name];raw=np.interp(b[0],c[0],c[1]);norm=np.interp(b[0],c[0],c[2])
        comparisons.append({'case':name,'vs':'event_sigma_jump64','max_raw_difference_MeV_cm':float(abs(raw-b[1]).max()),'max_normalized_difference_pp':float(100*abs(norm-b[2]).max()),'peak_change_percent':float(100*(c[1].max()/b[1].max()-1))})
    savecsv(OUT/'resolution_comparison.csv',comparisons)
    summary={'complete':True,'metrics':metrics,'survival':survival,'resolution':comparisons,'reference_sha256':digest(refpath),
      'scope':'Water230, primary-only, no transverse transport; PCG nonuniform41 alpha3; empirical elastic energy-only P1 remap. Independent peak normalization with reference normalized before interpolation; errors are percentage points on 0-40cm. No IDD fitting. Not full coupled/bone validation.',
      'limits':'Elastic angular deflection and correlated energy-angle kernel absent; angular diffusion unchanged. Elastic recoil energy not scored as local deposition. Signed P1 tails preserved; not positivity proof. Fixed10.36MeV rate bins and200000 histories; quantile/depth controls do not establish parent-bin or Monte Carlo convergence.'}
    write(OUT/'summary.json',summary)
    lines=['# Water230 primary 核弹性能量转移对照','',summary['scope'],'',
      '使用独立 FLUKA 原 primary 延续身份匹配的55110次核弹性事件；每个能量箱事件数/primary路径长度给出事件率，出射/入射能量比构造非局部 P1 能量转移。未通过 IDD 曲线拟合参数。',
      '', '## 数值验证','',
      '- GPU算子与独立CPU稀疏更新最大差3.4e-16；与矩阵指数对比，步长减半误差约降至1/4。',
      '- 关闭算子复现历史前10步（见 off_regression/status.json）；所有完整对照检查剂量/角矩有限、PCG真实相对残差<1e-9且无显著breakdown/maxiter。',
      '- P1重映射验证质量不增、能量不增（下边界允许流出），未截断负尾。核弹性事件不是直接删除primary。',
      '', '| Case | Peak MeV/cm | MAE pp | RMSE pp |', '|---|---:|---:|---:|']
    for r in metrics:lines.append(f"| {r['case']} | {r['peak_MeV_cm']:.6f} | {r['full_mae_pp']:.6f} | {r['full_rmse_pp']:.6f} |")
    lines+=['','## 32.56 cm primary存活率','',f"FLUKA = {next(r for r in fluka if r['depth_cm']==32.56)['fluka_survival_Ege1']:.6f}",'']
    for r in survival:
        if r['depth_cm']==32.56:lines.append(f"- {r['case']}: {r['solver_J_mass']:.6f}, relative error {r['relative_count_error_percent']:.3f}%")
    lines+=['','## 判断与下一步','',
      '核弹性能量转移显著降低深部primary存活率偏高，支持它是缺失机制之一。32.56cm存活率相对偏差从14.77%降到4.11%，步长减半后4.08%，改善不依赖单档深度步长。',
      '', '但MAE/RMSE尚未稳定双双低于1pp：标准步长0.02cm为0.861/0.987pp，减半0.01cm后为0.906/1.039pp。能量比64→128档变化很小（峰值约0.00754%），深度步长对临界达标判断仍有影响。',
      '', '新增0.005cm步长结果见本表与resolution_comparison.csv；它用于检查趋向，不能用三档步长替代能量网格/角度联合核验证。',
      '', '下一步优先检查剩余约4%的存活率差：建立核弹性角度—能量联合转移前，先核对现有角扩散系数已包含的核散射贡献，避免重复计入；同时收敛峰区的能量/深度推进。独立确认后再扩展到完整primary+secondary及bone。',
      '', '## 限制','',summary['limits'],'',
      'primary_continuous保留原连续stopping计分。跳跃转移给反冲核/其他粒子的能量没有直接加成本地沉积，不能将本实验当成完整总剂量预测或water/bone<1%达标。',
      '', '产物：primary_elastic_comparison.pdf、metrics.csv、survival_spectra.csv、resolution_comparison.csv、summary.json。',
      '', '复现：`verification/figure9/venv/bin/python verification/figure9/run_primary_elastic_controls.py`，随后运行同目录 `report_primary_elastic_controls.py`。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'metrics':metrics,'resolution':comparisons,'peak_survival':[r for r in survival if r['depth_cm']==32.56]},indent=2))
if __name__=='__main__':main()
