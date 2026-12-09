"""Analyze completed background bone11/21 and water230 PCG21 comparisons."""
import json,csv,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from run_pcg_galerkin_bone_water230_moments import OUT
from analyze_full_metric_cases import folder,REFERENCE
from analyze_water_dst import normalized,crossing

def path(case,method,n):
    if case=='water230':
        if method=='galerkin':return OUT.parent/f'water230_galerkin_psi_order/angle{n}/fluka_S'
        if n==11:return folder(case,method,11)
    return OUT/case/method/f'angle{n}/fluka_S'

def main():
    output=OUT/'analysis';output.mkdir(exist_ok=True)
    rows=[]
    with PdfPages(output/'pcg_galerkin_11_vs21.pdf') as pdf:
        for case in ('water230','bone100','bone230'):
            material,energy=case[:-3],int(case[-3:]);end=25 if case=='bone230' else (10 if energy==100 else 40)
            curves={}
            for method in ('pcg','galerkin'):
                for n in (11,21):
                    p=path(case,method,n);assert json.loads((p/'status.json').read_text())['complete']
                    d=np.genfromtxt(p/'dose_components_audit.csv',delimiter=',',names=True)
                    assert len(d)==2000
                    curves[method,n]={'x':d['depth_cm'],'primary':normalized(d['primary_continuous']),'total':normalized(d['primary_material']+d['secondary_material'])}
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            fig.suptitle(f'{material.title()} {energy} MeV | Full angular operator + FLUKA S(E) | 2000/500 | 11 vs 21')
            for col,component in enumerate(('primary','total')):
                ref=np.loadtxt(REFERENCE/f'{material}_{energy}'/('idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt'))
                fx,fy=ref[:,0],normalized(ref[:,1 if component=='primary' else 3]);peak=fx[np.argmax(fy)]
                for (method,n),c in curves.items():
                    delta=100*(c[component]-np.interp(c['x'],fx,fy));mask=c['x']<=end
                    rows.append({'case':case,'method':method,'angle':n,'component':component,'comparison_end_cm':end,'mae_pp':float(np.mean(abs(delta[mask]))),'rmse_pp':float(np.sqrt(np.mean(delta[mask]**2))),'r80_error_mm':10*(crossing(c['x'],c[component],.8)-crossing(fx,fy,.8))})
                for row in (0,1):
                    ax=axes[row,col];ax.plot(fx,fy,':',color='black',label='FLUKA')
                    for (method,n),c in curves.items():ax.plot(c['x'],c[component],color='#c85a17' if method=='pcg' else '#007d91',ls='--' if n==11 else '-',label=f'{method} {n}x{n}',lw=1.4)
                    ax.set(xlim=(0,end) if row==0 else (peak-.9,peak+.9),ylim=(-.02,1.06),xlabel='Depth (cm)',ylabel='Peak-normalized IDD',title=component+(' | full' if row==0 else ' | peak'));ax.grid(alpha=.2)
                    if row==0:ax.legend(fontsize=8)
            pdf.savefig(fig);fig.savefig(output/f'{case}_overlay.png',dpi=160);plt.close(fig)
    with (output/'comparison_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (output/'summary.json').write_text(json.dumps({'metrics':rows,'normalization':'individual peaks; clipped display negatives; no depth shifts'},indent=2)+'\n')
    print('Analysis completed',flush=True)

if __name__=='__main__':
    import sys
    if '--wait' in sys.argv:
        while True:
            status=json.loads((OUT/'batch_status.json').read_text())
            if status.get('error'):raise RuntimeError(status['error'])
            if status.get('complete'):break
            time.sleep(20)
    main()
