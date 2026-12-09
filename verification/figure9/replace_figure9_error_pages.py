"""Replace historical error table with current full-metric PCG/Galerkin errors."""
import csv,json,shutil,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pymupdf
from analyze_full_metric_cases import BASE,REFERENCE,folder
from analyze_bone_water230_moments import path as batch_path
from analyze_water_dst import normalized,crossing

ROOT=BASE.parent;PDF=ROOT/'figure9_idd_uv_angle11_vs21_errors.pdf';OUT=ROOT/'figure9_current_errors'

def source(case,method,n):
    return folder(case,method,n) if case=='water100' else batch_path(case,method,n)

def main():
    OUT.mkdir(exist_ok=True);records=[];provenance={}
    for case in ('water100','water230','bone100','bone230'):
        material,energy=case[:-3],int(case[-3:]);end=25 if case=='bone230' else (10 if energy==100 else 40)
        for component in ('primary','total'):
            ref=np.loadtxt(REFERENCE/f'{material}_{energy}'/('idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt'))
            fx,fy=ref[:,0],normalized(ref[:,1 if component=='primary' else 3])
            for method in ('pcg','galerkin'):
                for n in (11,21):
                    p=source(case,method,n);s=p/'status.json'
                    r={'case':case,'component':component,'method':method,'angle':n,'comparison_end_cm':end,'complete':s.exists() and json.loads(s.read_text()).get('complete',False)}
                    if r['complete']:
                        d=np.genfromtxt(p/'dose_components_audit.csv',delimiter=',',names=True)
                        assert len(d)==2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
                        x=d['depth_cm'];y=normalized(d['primary_continuous'] if component=='primary' else d['primary_material']+d['secondary_material'])
                        delta=100*(y-np.interp(x,fx,fy));active=x<=end
                        plateau=(x>0)&(x<min(6,crossing(fx,fy,.5,distal=False)))&(np.interp(x,fx,fy)>.1)
                        for level in (.9,.8,.5):r[f'dr{int(level*100)}_mm']=10*(crossing(x,y,level)-crossing(fx,fy,level))
                        r['dw80_20_mm']=10*((crossing(x,y,.2)-crossing(x,y,.8))-(crossing(fx,fy,.2)-crossing(fx,fy,.8)))
                        r.update(mae_pp=float(np.mean(abs(delta[active]))),rmse_pp=float(np.sqrt(np.mean(delta[active]**2))),plateau_mae_pp=float(np.mean(abs(delta[plateau]))),plateau_rmse_pp=float(np.sqrt(np.mean(delta[plateau]**2))),plateau_max_pp=float(np.max(abs(delta[plateau]))))
                        provenance[f'{case}/{method}/{n}']={'folder':str(p),'audit_sha256':hashlib.sha256((p/'dose_components_audit.csv').read_bytes()).hexdigest()}
                    records.append(r)
    fields=['case','component','method','angle','comparison_end_cm','complete','dr90_mm','dr80_mm','dr50_mm','dw80_20_mm','mae_pp','rmse_pp','plateau_mae_pp','plateau_rmse_pp','plateau_max_pp']
    with (OUT/'comparison_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    headers=['Case','Component','Method','Angle','dR90\n(mm)','dR80\n(mm)','dR50\n(mm)','dW80-20\n(mm)','MAE\n(pp)','RMSE\n(pp)','Plateau\nMAE (pp)','Plateau\nRMSE (pp)','Plateau\nmax (pp)']
    keys=['dr90_mm','dr80_mm','dr50_mm','dw80_20_mm','mae_pp','rmse_pp','plateau_mae_pp','plateau_rmse_pp','plateau_max_pp']
    tablepdf=OUT/'current_error_tables.pdf'
    with PdfPages(tablepdf) as pages:
        for material in ('water','bone'):
            selected=[r for r in records if r['case'].startswith(material)];rows=[]
            for r in selected:
                rows.append([f'{material.title()} {r["case"][-3:]}',r['component'],'PCG' if r['method']=='pcg' else 'Galerkin',f'{r["angle"]}x{r["angle"]}']+[f'{r[k]:+.3f}' if i<4 else f'{r[k]:.3f}' for i,k in enumerate(keys)] if r['complete'] else [f'{material.title()} {r["case"][-3:]}',r['component'],'PCG' if r['method']=='pcg' else 'Galerkin',f'{r["angle"]}x{r["angle"]}']+['pending']*len(keys))
            fig,ax=plt.subplots(figsize=(18,10.4));ax.set_position([0,0,1,1]);ax.axis('off')
            fig.text(.025,.965,f'Figure 9 | {material.title()}: current PCG and sine Galerkin errors vs FLUKA',fontsize=18,weight='bold',va='top')
            fig.text(.025,.92,'Full angular operator + FLUKA S(E) | 2000 depth steps / 500 energy groups / 14x14 lateral cells',fontsize=11)
            table=ax.table(cellText=rows,colLabels=headers,cellLoc='center',colWidths=[.095,.075,.075,.065]+[.075]*4+[.073,.073,.083,.088,.075],bbox=[.025,.18,.95,.69])
            table.auto_set_font_size(False);table.set_fontsize(9.5)
            for (i,j),cell in table.get_celld().items():
                cell.set_edgecolor('#c8ced2');cell.set_linewidth(.5)
                if i==0:cell.set_facecolor('#dfe6e9');cell.set_text_props(weight='bold')
                else:cell.set_facecolor('#f1f7f8' if selected[i-1]['method']=='galerkin' else '#fff5ef')
            notes=['Range and width: model minus FLUKA, in mm. MAE/RMSE/max: percentage points (pp); smaller is better.',
              'MAE/RMSE depth intervals: water100/bone100 0-10 cm; water230 0-40 cm; bone230 0-25 cm (all include the Bragg peak).',
              'Plateau: 0 < depth < min(6 cm, proximal R50 of FLUKA), with normalized FLUKA IDD > 0.1.',
              'Each curve clipped at zero and normalized to its own peak; no depth shifts. Primary: continuous score; total: primary + secondary.',
              'Pending means the full run is unfinished; partial outputs are excluded. FLUKA agreement is not a PDE convergence-order estimate.']
            for i,line in enumerate(notes):fig.text(.025,.14-.025*i,line,fontsize=9.8)
            pages.savefig(fig);plt.close(fig)
    backup=OUT/'before_error_table_replacement.pdf'
    if not backup.exists():shutil.copy2(PDF,backup)
    old=pymupdf.open(PDF);new=pymupdf.open();new.insert_pdf(old,to_page=1)
    with pymupdf.open(tablepdf) as table:new.insert_pdf(table)
    for i in (0,1):assert old[i].get_pixmap().samples==new[i].get_pixmap().samples
    metadata=old.metadata;metadata['subject']='21x21 PCG/Galerkin IDD; historical UV page; current 11/21 PCG/Galerkin FLUKA errors.';new.set_metadata(metadata)
    temp=OUT/'updated.pdf';new.save(temp,garbage=4,deflate=True);new.close();old.close();temp.replace(PDF)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(f'Updated error pages: {sum(r["complete"] for r in records)}/32 completed curves; total PDF 4 pages.')

if __name__=='__main__':main()
