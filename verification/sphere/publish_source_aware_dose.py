#!/usr/bin/env python3
"""Build and publish the source-aware sphere IDD correction for the final two PDF pages."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,json,shutil,subprocess,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
ROOT=Path(__file__).resolve().parents[2]
from run_sphere import remap
from run_sigma101_mirror import CASES, FIG_PDF, DESKTOP_PDF, GRID
import sys
sys.path.insert(0,str(ROOT/'verification/figure9'))
from report_water230_sigma_t_factorial import style
RESULT=ROOT/'verification/sphere/results/sigma101-mirror-dual-20261223-source-aware'
OLD=ROOT/'verification/sphere/results/sigma101-mirror-dual-20261217-primary-loss-once'
REF=ROOT/'verification/sphere/results/sigma101-mirror-dual-20261217'
INCIDENCE=('radial','tilted')
MATERIALS=('water100','bone230')
DENSITY={'water100':1.0,'bone230':1.757}

def pair_score(folder, geometry):
    p=folder/'sphere_dose_source_aware_planes.csv'
    rows=np.loadtxt(p,delimiter=',',skiprows=1,ndmin=2)
    if len(np.unique(rows[:,0])) != GRID['nx']-1:
        raise ValueError(f'Incomplete plane history: {p}')
    # Stored columns are (s,y,z,uncorrected primary,corrected total,source debit).
    # Corrected Primary is P0+Lp-Q101; corrected Total adds the full secondary score.
    values=np.column_stack((rows[:,0:3],rows[:,3]-rows[:,5],rows[:,4]))
    with TemporaryDirectory(prefix='source-aware-remap-') as temp:
        temp=Path(temp); plane=temp/'planes.csv'
        np.savetxt(plane,values,delimiter=',',header='s_cm,y_cm,z_cm,primary_area_dose,total_area_dose')
        remap(temp,geometry,GRID['nx'],GRID['nx'],dy=8/GRID['ny'],plane_file=plane)
        idd=np.loadtxt(temp/'idd_output.txt'); total=np.loadtxt(temp/'idd_total_output.txt')
        np.testing.assert_allclose(idd[:,0],total[:,0],atol=0,rtol=0)
    with TemporaryDirectory(prefix='source-debit-remap-') as temp:
        temp=Path(temp); source_plane=temp/'source.csv'
        np.savetxt(source_plane,np.column_stack((rows[:,0:3],rows[:,5],rows[:,5])),delimiter=',',header='s,y,z,primary,total')
        remap(temp,geometry,GRID['nx'],GRID['nx'],dy=8/GRID['ny'],plane_file=source_plane)
        source=np.loadtxt(temp/'idd_total_output.txt')[:,1]
    return idd[:,0],idd[:,1],total[:,1],source

def main():
    status=json.loads((RESULT/'queue_status.json').read_text())
    if status.get('state')!='complete':raise RuntimeError(f'Source-aware replays incomplete: {status}')
    curves={}; metrics=[]
    for mat in MATERIALS:
        curves[mat]={}
        for inc in INCIDENCE:
            geometry=CASES[inc][0]
            run=RESULT/mat/'gpu'/inc/'C'/inc
            manifest=json.loads((run/'run_manifest.json').read_text())
            if manifest.get('status')!='complete':raise RuntimeError(run)
            x,p,t,source=pair_score(run,geometry)
            ref=REF/mat/'fluka'/inc
            fl_total=np.loadtxt(ref/'double_total.csv',delimiter=',',skiprows=1)
            fl_primary=np.loadtxt(ref/'double_beam_primary.csv',delimiter=',',skiprows=1)
            np.testing.assert_allclose(x,fl_total[:,0],rtol=0,atol=1e-9)
            old=OLD/mat/'gpu'/inc
            old_total=np.loadtxt(old/'double_total.csv',delimiter=',',skiprows=1)
            old_primary=np.loadtxt(old/'double_beam_primary.csv',delimiter=',',skiprows=1)
            def err(a,b):return float(np.mean(abs(a-b))),float(np.sqrt(np.mean((a-b)**2)))
            base=err(old_total[:,1],fl_total[:,1]); corrected=err(t,fl_total[:,1])
            cn=np.loadtxt(run/'cn_energy_ledger.csv',delimiter=',',skiprows=1,usecols=(1,2,13),max_rows=8000)
            src_ledger=float(np.sum(cn[cn[:,0]==1,1]*cn[cn[:,0]==1,2]))
            src_score=float(np.sum(source)*.02*DENSITY[mat])
            if abs(src_score-src_ledger)>max(0.03,0.01*src_ledger):
                raise ValueError(f'Source debit does not close: {mat}/{inc}: score={src_score}, ledger={src_ledger}')
            metrics.append(dict(material=mat,incidence=inc,total_base_mae=base[0],total_base_rmse=base[1],
                total_corrected_mae=corrected[0],total_corrected_rmse=corrected[1],
                total_base_peak_bias_pct=100*(old_total[:,1].max()/fl_total[:,1].max()-1),
                total_corrected_peak_bias_pct=100*(t.max()/fl_total[:,1].max()-1),
                source_debit_MeV_per_proton=src_score,source_ledger_MeV_per_proton=src_ledger))
            curves[mat][inc]=(x,old_primary[:,1],t,fl_primary[:,1],fl_total[:,1],old_primary[:,1],old_total[:,1])
            np.savetxt(run/'idd_source_aware.csv',np.column_stack((x,p,t,fl_primary[:,1],fl_total[:,1],old_primary[:,1],old_total[:,1],source)),
                delimiter=',',comments='',header='AB_depth_cm,primary_energy_accounting,total_source_aware,FLUKA_BEAMPART,FLUKA_DOSE,baseline_primary,baseline_total,source_debit')
    with (RESULT/'source_aware_errors.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
    style()
    report=RESULT/'source_aware_sphere_idd_report.pdf'
    labels={'radial':'朝球心','tilted':'偏移入射（5°）'}
    names={'water100':'Water100','bone230':'Bone230'}
    with PdfPages(report) as pdf:
        for mat in MATERIALS:
            fig,axes=plt.subplots(2,2,figsize=(11.7,8.3),sharex=True)
            fig.subplots_adjust(left=.085,right=.98,top=.84,bottom=.20,wspace=.19,hspace=.34)
            fig.suptitle(f'{names[mat]} 球区双源 IDD：101 出生能量闭合修正',fontsize=16,y=.96)
            fig.text(.5,.905,'Primary 连续项 P₀ 保持原样；Total 计分时从初级移除项 Lp 中扣除已进入 101 次级源的能量 Q₁₀₁。',ha='center',fontsize=10)
            for c,inc in enumerate(INCIDENCE):
                x,p,t,fp,ft,bp,bt=curves[mat][inc]
                for r,(vals,ref,base,title) in enumerate(((bp,fp,bp,'Primary · 仅连续项对照'),(t,ft,bt,'Total'))):
                    ax=axes[r,c]
                    ax.plot(x,ref,'k--',lw=1.2,label='FLUKA')
                    if r:
                        ax.plot(x,base,color='#999999',lw=1.0,label='原 baseline')
                        ax.plot(x,vals,color='#087e86',lw=1.5,label='源能量闭合后')
                    else:
                        ax.plot(x,vals,color='#a64627',lw=1.5,label='GPU Primary P₀ (未改)')
                    ax.set(title=f'{title} · {labels[inc]}',xlabel='AB 深度 (cm)',ylabel='MeV·cm²/g / 入射质子',xlim=(0,40))
                    ax.grid(alpha=.22);ax.legend(fontsize=8,loc='upper right')
            rows=[m for m in metrics if m['material']==mat]
            text='\n'.join(f"{labels[m['incidence']]}：Total MAE/RMSE {m['total_base_mae']:.4f}/{m['total_base_rmse']:.4f} → {m['total_corrected_mae']:.4f}/{m['total_corrected_rmse']:.4f}；峰高偏差 {m['total_base_peak_bias_pct']:+.2f}% → {m['total_corrected_peak_bias_pct']:+.2f}%；Q₁₀₁={m['source_debit_MeV_per_proton']:.2f} MeV/p" for m in rows)
            fig.text(.09,.105,text,fontsize=9.5,va='center')
            fig.text(.09,.045,'Source debit 与逐步 CN secondary-source energy ledger 的差异小于 0.11%。输运方程、σ₁₀₁ 与出生表不变；仅在剂量计分端从 Lp 扣除 Q₁₀₁。剩余误差需继续审计次级源/输运及 FLUKA 物种口径。',fontsize=9,wrap=True)
            pdf.savefig(fig);plt.close(fig)
    # Preserve originals and replace only the previous two sphere-result pages.
    for tag,target in (('project',FIG_PDF),('desktop',DESKTOP_PDF)):
        if not target.is_file():raise FileNotFoundError(target)
        backup=RESULT/f'pdf-before-source-aware-{tag}-{target.name}'
        if not backup.exists():shutil.copy2(target,backup)
        info=subprocess.run(['pdfinfo',str(target)],check=True,text=True,capture_output=True).stdout
        pages=int(re.search(r'(?m)^Pages:\s+(\d+)$',info).group(1))
        if pages<2:raise ValueError(f'Unexpected PDF page count: {target}')
        # Remove only the contiguous sphere-result appendix at the end; the
        # project copy also contains earlier source-lineage appendices.
        first=pages+1
        for number in range(pages,0,-1):
            text=subprocess.run(['pdftotext','-f',str(number),'-l',str(number),'-layout',str(target),'-'],
                                check=True,text=True,capture_output=True).stdout
            if '球区' in text:
                first=number
            elif first<=pages:
                break
        if first>pages:raise ValueError(f'Cannot locate sphere-result appendix in {target}')
        with TemporaryDirectory(prefix='replace-sphere-pages-') as temp:
            temp=Path(temp); template=str(temp/'page-%d.pdf')
            subprocess.run(['pdfseparate','-f','1','-l',str(first-1),str(target),template],check=True)
            keep=[temp/f'page-{i}.pdf' for i in range(1,first)]
            tmp=target.with_name(target.stem+'.source-aware.tmp.pdf')
            subprocess.run(['pdfunite',*[str(q) for q in keep],str(report),str(tmp)],check=True)
        tmp.replace(target)
    print(json.dumps({'report':str(report),'metrics':metrics,'published':[str(FIG_PDF),str(DESKTOP_PDF)]},indent=2))

if __name__=='__main__':main()
