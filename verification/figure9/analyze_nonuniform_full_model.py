"""Full primary/secondary IDD and FLUKA errors for center-clustered N41."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from run_nonuniform_full_model import OUT
from run_low_energy_stopping_audit import ROOT,digest,write
from analyze_water_dst import normalized,crossing
from analyze_water230_peak_refinement import write_csv


def main():
    folder=OUT/'n41_alpha3';assert json.loads((folder/'status.json').read_text())['complete']
    assert json.loads((OUT/'source_validation.json').read_text())['complete']
    refs=ROOT.parents[2]/'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
    p=np.loadtxt(refs/'idd_primary_output.txt');s=np.loadtxt(refs/'idd_secondary_difference.txt')
    definitions={'primary':('primary_continuous',p[:,0],p[:,1],'Primary continuous (previous Figure9 convention)'),
        'secondary':('secondary_material',s[:,0],s[:,1],'Secondary (FLUKA total minus primary)'),
        'total':(None,s[:,0],s[:,3],'Total material dose'),
        'primary_material':('primary_material',p[:,0],p[:,1],'Primary material (includes catastrophic loss)')}
    folders={'centered41':folder,'uniform11':ROOT/'water230_depth_energy_order_angle11/discrete_energy_ledger/fixed_nx2000',
        'uniform41':ROOT/'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle41/fluka_S'}
    data={};metrics=[];columns=[];headers=[];hashes={}
    for case,path in folders.items():
        d=np.genfromtxt(path/'dose_components_audit.csv',delimiter=',',names=True);x=d['depth_cm'];assert len(x)==2000
        data[case]={}
        if not columns:columns=[x];headers=['depth_cm']
        for component,(key,fx,fy,title) in definitions.items():
            raw=d[key] if key else d['primary_material']+d['secondary_material']
            y=normalized(raw);reference=np.interp(x,fx,normalized(fy));err=100*(y-reference)
            plateau=(x>0)&(x<6)&(reference>.1)
            row={'case':case,'component':component,'mae_pp':float(abs(err).mean()),'rmse_pp':float(np.sqrt(np.mean(err**2))),
                'max_error_pp':float(max(abs(err))),'plateau_mae_pp':float(abs(err[plateau]).mean()),
                'plateau_rmse_pp':float(np.sqrt(np.mean(err[plateau]**2))),
                'raw_peak':float(max(raw)),'peak_depth_cm':float(x[np.argmax(raw)]),
                'delta_r80_mm':float(10*(crossing(x,y,.8)-crossing(fx,normalized(fy),.8)))}
            metrics.append(row);data[case][component]=(x,raw,y,reference,err)
            if case=='centered41':np.savetxt(OUT/f'idd_{component}_raw.txt',np.column_stack((x,raw)),header='depth_cm raw_IDD',fmt='%.17g')
            columns.extend((raw,y,err));headers.extend((f'{case}_{component}_raw',f'{case}_{component}_normalized',f'{case}_{component}_error_pp'))
        hashes[str(path/'dose_components_audit.csv')]=digest(path/'dose_components_audit.csv')
    # Secondary on a common total-peak scale avoids amplifying a small component
    # by independently normalizing it to one. Keep both conventions explicit.
    shared=[]
    raw_ref_total=s[:,1]+np.interp(s[:,0],p[:,0],p[:,1])
    ref_sec=s[:,1]/max(raw_ref_total)
    ref_pri=np.interp(s[:,0],p[:,0],p[:,1])/max(raw_ref_total)
    for case in folders:
        x,total,*_=data[case]['total'];peak=max(total)
        for component,refraw in [('secondary',ref_sec),('primary_material',ref_pri)]:
            raw=data[case][component][1];reference=np.interp(x,s[:,0],refraw)
            err=100*(np.maximum(raw,0)/peak-reference)
            shared.append({'case':case,'component':component,'normalization':'Each model/reference total peak shared by pri and sec',
                'mae_pp_total_peak':float(abs(err).mean()),'rmse_pp_total_peak':float(np.sqrt(np.mean(err**2)))})
    write_csv(OUT/'common_total_peak_metrics.csv',shared)
    write_csv(OUT/'metrics.csv',metrics)
    np.savetxt(OUT/'idd_curves.csv',np.column_stack(columns),delimiter=',',header=','.join(headers),comments='')
    with PdfPages(OUT/'idd_comparison.pdf') as pdf:
        fig,axs=plt.subplots(2,3,figsize=(16,8),layout='constrained')
        fig.suptitle('Water 230 MeV | full primary + secondary | center-clustered 41x41, alpha=3')
        for col,c in enumerate(('primary','secondary','total')):
            key,fx,fy,title=definitions[c]
            for row in (0,1):
                ax=axs[row,col];ax.plot(fx,normalized(fy),'k--',label='FLUKA')
                for case,label in [('uniform11','Uniform 11'),('uniform41','Uniform 41'),('centered41','Centered 41')]:
                    x,raw,y,ref,err=data[case][c];ax.plot(x,y,label=label,lw=1.6 if case=='centered41' else 1.1)
                ax.set(title=title if row==0 else 'Peak / distal region',xlim=(0,40) if row==0 else (29,35),xlabel='Depth (cm)',ylabel='Peak-normalized IDD')
                ax.grid(alpha=.2)
                if row==0:ax.legend(fontsize=8)
        pdf.savefig(fig);fig.savefig(OUT/'idd_comparison.png',dpi=160);plt.close(fig)
        fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
        for ax,c in zip(axs,('primary','secondary','total')):
            for case in folders:
                x,raw,y,ref,err=data[case][c];ax.plot(x,err,label=case)
            ax.set(title=c,xlabel='Depth (cm)',ylabel='BFPn - FLUKA (pp)',xlim=(0,40));ax.grid(alpha=.2);ax.legend(fontsize=8)
        pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(13,7));ax.axis('off');fig.suptitle('MAE / RMSE against FLUKA (percentage points)')
        cells=[[r['case'],r['component'],f"{r['mae_pp']:.5f}",f"{r['rmse_pp']:.5f}",f"{r['plateau_mae_pp']:.5f}",f"{r['plateau_rmse_pp']:.5f}"] for r in metrics]
        table=ax.table(cellText=cells,colLabels=['Grid','Component','MAE','RMSE','Plateau MAE','Plateau RMSE'],cellLoc='center',bbox=[0,.13,1,.83])
        table.auto_set_font_size(False);table.set_fontsize(9)
        fig.text(.04,.065,'All 2000 depths: 0<x<=40 cm. Each curve clipped at zero and normalized to its own peak. No range shift.',fontsize=9)
        fig.text(.04,.035,'Plateau: 0<x<6 cm and reference >0.1. Secondary reference: FLUKA total-primary difference.',fontsize=9)
        pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        comps=('primary','secondary','total');positions=np.arange(3);width=.25
        for j,case in enumerate(folders):
            for ax,key in zip(axs,('mae_pp','rmse_pp')):
                vals=[next(r[key] for r in metrics if r['case']==case and r['component']==c) for c in comps]
                ax.bar(positions+(j-1)*width,vals,width,label=case)
        for ax,key in zip(axs,('MAE','RMSE')):
            ax.set_xticks(positions,comps);ax.set(ylabel=f'{key} (pp)',title=f'{key} against FLUKA, 0-40 cm');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
        pdf.savefig(fig);fig.savefig(OUT/'mae_rmse.png',dpi=160);plt.close(fig)
        fig,axs=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
        for ax,c in zip(axs,('primary','secondary','total')):
            for case in folders:
                x,raw,*_=data[case][c];ax.plot(x,raw,label=case)
            ax.set(title=c,xlabel='Depth (cm)',ylabel='Raw solver IDD',xlim=(0,40));ax.grid(alpha=.2);ax.legend(fontsize=8)
        pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for ax,component,reference in zip(axs,('primary_material','secondary'),(ref_pri,ref_sec)):
            ax.plot(s[:,0],reference,'k--',label='FLUKA')
            for case in folders:
                x,raw,*_=data[case][component];peak=max(data[case]['total'][1]);ax.plot(x,np.maximum(raw,0)/peak,label=case)
            ax.set(title=component,xlim=(0,40),xlabel='Depth (cm)',ylabel='IDD / same total peak');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Primary and secondary share each calculation / reference total peak')
        pdf.savefig(fig);fig.savefig(OUT/'components_common_total_peak.png',dpi=160);plt.close(fig)
    for filename in ('idd_primary_output.txt','idd_secondary_difference.txt'):hashes[str(refs/filename)]=digest(refs/filename)
    write(OUT/'summary.json',{'complete':True,'metrics':metrics,'common_total_peak_metrics':shared,'input_sha256':hashes,
        'metrics_convention':'Each curve clipped at zero, normalized to own peak; interpolate normalized FLUKA to all 2000 solver depths; no shift; errors in pp.',
        'primary_convention':'Primary continuous excludes catastrophic loss, matching prior Figure9; strict primary material reported separately.',
        'secondary_reference':'FLUKA total minus primary difference; independently peak-normalized.',
        'baseline_limit':'Uniform41 uses historical secondary clipping behavior and uniform P2; uniform11 uses corrected clipping. Baselines retained verbatim.'})
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
