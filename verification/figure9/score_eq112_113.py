"""Export only algorithm (112), (113), and their raw sum from completed states."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
RUN=args.run.resolve()
OUT=args.output.resolve()
if (OUT/'baseline.lock.json').exists():
    parser.error(f'Baseline is locked at {OUT}; choose a new --output directory')
OUT.mkdir(parents=True,exist_ok=True)
m=json.loads((RUN/'run_manifest.json').read_text())
cmd=m['command']
forbidden=['--primary-dose-exclude-loss','--total-primary-exclude-loss',
           '--secondary-dose-exclude-loss','--secondary-eq24-formula',
           '--secondary-eq13-formula','--strict-dose-no-t',
           '--catastrophic-loss-local-deposit-energy','--secondary-dose-slope-only']
assert not set(cmd)&set(forbidden)
d=np.genfromtxt(RUN/'dose_components_audit.csv',delimiter=',',names=True)
x=d['depth_cm'];p=d['primary_material'];s=d['secondary_material'];t=p+s
assert len(x)==2000 and np.isfinite(np.column_stack([x,p,s,t])).all()
savedp=np.loadtxt(RUN/'idd_output.txt'); savedt=np.loadtxt(RUN/'idd_total_output.txt')
rp=float(abs(savedp[:,1]-p).max());rt=float(abs(savedt[:,1]-t).max())
assert rp<1e-10 and rt<1e-10
def norm(y):
    y=np.maximum(y,0);return y/y.max()
pn,tn=norm(p),norm(t)
np.savetxt(OUT/'dose_eq112_113.csv',np.column_stack([x,p,s,t,pn,tn]),delimiter=',',
    header='depth_cm,primary_eq112_raw,secondary_eq113_raw,total_raw,primary_normalized,total_normalized',comments='')
for label,y in [('primary_eq112',p),('secondary_eq113',s),('total_eq112_plus_eq113',t)]:
    np.savetxt(OUT/f'{label}.txt',np.column_stack([x,y]),fmt='%.17g')
fig,axes=plt.subplots(1,2,figsize=(12,3.8),layout='constrained')
metrics=[]
for ax,mode,y,label in zip(axes,['primary','total'],[pn,tn],['Eq. (112)','Eq. (112) + Eq. (113)']):
    tx,ty=np.loadtxt(ROOT/'target'/f'water230_{mode}.csv',delimiter=',',skiprows=1).T
    reference=ROOT.parents[2]/'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
    f=np.loadtxt(reference/('idd_primary_output.txt' if mode=='primary' else 'idd_secondary_difference.txt'))
    fy=norm(f[:,1 if mode=='primary' else 3])
    mask=(tx>=x[0])&(tx<=x[-1]);err=100*(np.interp(tx[mask],x,y)-ty[mask])
    metrics.append({'mode':mode,'formula':label,'pdf_vertex_max_pp':float(abs(err).max()),
                    'pdf_vertex_rmse_pp':float(np.sqrt(np.mean(err**2)))})
    ax.plot(f[:,0],fy,'k--',lw=1,label='FLUKA')
    ax.plot(tx,ty,'r--',lw=1.3,label='Target PDF red trace')
    ax.plot(x,y,color='#0072b2',lw=1.4,label=label)
    ax.set(title=f'Water 230 MeV | {label}',xlabel='Depth (cm)',ylabel='Normalized IDD',xlim=(0,40),ylim=(-.02,1.06))
    ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower left')
fig.savefig(OUT/'comparison.pdf');fig.savefig(OUT/'comparison.png',dpi=170)
validation={'source_run':str(RUN),'grid':m['user_grids'],
    'formula':'Primary=(112), secondary=(113); sum raw components before normalization. No direct source moment or angular dose term.',
    'run_note':m.get('note','Baseline run'),'rows':len(x),'primary_vs_saved_residual':rp,'total_vs_saved_residual':rt,
    'inputs_sha256':m['inputs_sha256'],
    'source_outputs_sha256':{name:hashlib.sha256((RUN/name).read_bytes()).hexdigest()
        for name in ['dose_components_audit.csv','idd_output.txt','idd_total_output.txt']},
    'metrics':metrics,'caveat':'The PDF water230 primary excludes catastrophic loss, whereas Eq112 retains it; primary trace comparison is between different scoring definitions.'}
(OUT/'validation.json').write_text(json.dumps(validation,indent=2))
(OUT/'README.md').write_text('''# Water230：仅用式 (112)+(113)

使用已完成的 Nx2000、Ny=Nz=14、Ng500、角11×11 状态和同步剂量分项；
横向域8×8 cm，S=T=1。本脚本读取指定运行的状态分项，不重新推进状态。
实际输入、源项实现与运行说明见 validation.json 的 source_run 和 run_note。

- primary：式 (112)，含 stopping、straggling、catastrophic loss。
- secondary：式 (113)，保留相同三项。
- total：先相加未归一化的 primary 和 secondary，再除以 total 自身峰值。

不直接加入/扣除三重积分源能量，不加角扩散剂量项，不删除 primary loss。
源项仍参与 secondary 状态的推进，这是式 (113) 通过状态间接包含源的方式。
分项已与原求解器2000步输出逐点核对，见 validation.json。

comparison.pdf/png 只显示上述定义，CSV 和三个 TXT 保留原始分量。
目标 PDF 的230MeV primary 明确去掉了 loss 计分项，故其与式 (112)
的直接差异包含定义不同的影响，不能将该差异全部视为数值误差。
此前关于材料 total 的能量账本疑问仍需独立核查；这里严格按用户指定公式输出。
''')
print(json.dumps(validation,indent=2))
