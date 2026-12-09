"""Show measured nonelastic coefficient control without elastic jump."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_primary_elastic_controls import OUT,BASE,EVENT
from run_low_energy_stopping_audit import ROOT,write
from analyze_water_dst import normalized

def main():
    folder=OUT/'sigma_only_comparison';folder.mkdir(exist_ok=True)
    ref=np.loadtxt(ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt')
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained');rows=[];data={}
    for label,path in [('Original sigma; no jump',BASE),('Measured sigma; no jump',EVENT)]:
        assert json.loads((path/'status.json').read_text())['complete']
        d=np.genfromtxt(path/'dose_components_audit.csv',delimiter=',',names=True);x=d['depth_cm'];raw=d['primary_continuous'];y=normalized(raw);err=100*(y-np.interp(x,ref[:,0],normalized(ref[:,1])))
        ax[0,0].plot(x,raw,label=label);ax[0,1].plot(x,y,label=label);ax[1,0].plot(x,err,label=label)
        m=np.memmap(path/'primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8));mass=m[:,:,0].sum(axis=1)*.518
        ax[1,1].plot(x,mass,label=label)
        rows.append({'case':label,'peak_MeV_cm':float(raw.max()),'full_mae_pp':float(abs(err).mean()),'full_rmse_pp':float(np.sqrt(np.mean(err**2))),'survival_6cm':float(mass[299]),'survival_20cm':float(mass[999]),'survival_32_56cm':float(mass[1627])})
        data[label]=(raw,y,err,mass)
    ax[0,0].plot(ref[:,0],1000*ref[:,1],'k--',label='FLUKA primary');ax[0,0].set(xlim=(0,35),ylabel='MeV/cm',title='Raw primary continuous IDD')
    ax[0,1].plot(ref[:,0],normalized(ref[:,1]),'k--',label='FLUKA primary');ax[0,1].set(xlim=(0,35),title='Own-peak normalized IDD')
    ax[1,0].axhline(0,color='k',lw=.6);ax[1,0].set(xlim=(0,35),ylabel='Percentage points',title='Normalized IDD minus FLUKA')
    f=json.loads((ROOT/'consistent_source_primary_audit/primary_crossing_summary.json').read_text())['rows']
    ax[1,1].errorbar([r['depth_cm'] for r in f],[r['fluka_survival_Ege1'] for r in f],yerr=[r['fluka_survival_se'] for r in f],fmt='k.',label='FLUKA forward first crossing');ax[1,1].set(xlim=(0,35),ylabel='Per incident',title='Primary current / crossing survival')
    for a in ax.flat:a.grid(alpha=.25);a.set_xlabel('Depth (cm)');a.legend(fontsize=8)
    fig.savefig(folder/'sigma_only_vs_fluka.pdf');fig.savefig(folder/'sigma_only_vs_fluka.png',dpi=150);plt.close(fig)
    write(folder/'summary.json',{'complete':True,'metrics':rows,'scope':'Water230 primary-only, no transverse, nonuniform41 alpha3 PCG, dx.02cm,500energy groups. Both cases have NO elastic jump. Only measured nonelastic loss coefficient replaces original. All IDD errors use independent peak normalization on0-40cm.'})
    np.savetxt(folder/'curves.csv',np.column_stack([x]+[v for c in data.values() for v in c]),delimiter=',',header='depth_cm,original_raw,original_normalized,original_error_pp,original_J_mass,measured_sigma_raw,measured_sigma_normalized,measured_sigma_error_pp,measured_sigma_J_mass',comments='')
    (folder/'README.md').write_text('# 仅替换sigma_c,t，不加核弹性能量转移项\n\nWater230 primary-only，关闭横向输运，非均匀41×41角网格(alpha3)，500能群，2000深度步至40cm。两条PCG曲线均不含核弹性能量跳跃；使用已有完整原始运行，无重跑或拟合。\n\n'+ '\n'.join(f"- {r['case']}: peak={r['peak_MeV_cm']:.6f} MeV/cm, MAE={r['full_mae_pp']:.6f}pp, RMSE={r['full_rmse_pp']:.6f}pp, survival32.56cm={r['survival_32_56cm']:.6f}" for r in rows)+'\n\n原始幅度更接近FLUKA，但峰值归一化形状误差几乎没有改善。不是角度/深度网格收敛性验证。\n\n输入运行：water230_nonuniform_primary_verified/n41_alpha3 和 consistent_source_primary_audit/primary_event_sigma。\n')
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
