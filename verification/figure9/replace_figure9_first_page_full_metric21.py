"""Replace only Figure9 page one with completed full-metric PCG/Galerkin21."""
import json,hashlib,shutil,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pymupdf
from analyze_full_metric_cases import BASE, REFERENCE, load
from analyze_bone_water230_moments import path as batch_path
from analyze_water_dst import normalized

ROOT=BASE.parent
PDF=ROOT/'figure9_idd_uv_angle11_vs21_errors.pdf'
OUT=ROOT/'figure9_full_metric21_first_page'

def main():
    OUT.mkdir(exist_ok=True)
    fig,axes=plt.subplots(4,2,figsize=(14,13.4),layout='constrained')
    fig.suptitle('Water and bone | Full angular operator | PCG vs sine Galerkin | 21 x 21\n2000 depth steps / 500 energy groups | FLUKA S(E)',fontsize=15)
    provenance={}
    for row,case in enumerate(('water100','water230','bone100','bone230')):
        curves={}
        for method in ('pcg','galerkin'):
            if case=='water100':
                c=load(case,method,21)
                p=BASE.with_name('full_metric_four_cases_angle21')/case/method/'fluka_S'
            else:
                p=batch_path(case,method,21)
                if not (p/'status.json').exists() or not json.loads((p/'status.json').read_text()).get('complete'):
                    provenance[f'{case}/{method}']={'folder':str(p),'status':'pending; omitted from plot'}
                    continue
                d=np.genfromtxt(p/'dose_components_audit.csv',delimiter=',',names=True)
                assert len(d)==2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
                c={'x':d['depth_cm'],'primary':normalized(d['primary_continuous']), 'total':normalized(d['primary_material']+d['secondary_material'])}
            curves[method]=c
            provenance[f'{case}/{method}']={'folder':str(p),'dose_audit_sha256':hashlib.sha256((p/'dose_components_audit.csv').read_bytes()).hexdigest()}
        material,energy=case[:-3],int(case[-3:])
        for col,component in enumerate(('primary','total')):
            ref=np.loadtxt(REFERENCE/f'{material}_{energy}'/('idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt'))
            fx,fy=ref[:,0],normalized(ref[:,1 if component=='primary' else 3])
            ax=axes[row,col];ax.plot(fx,fy,color='black',ls='--',lw=1.6,label='FLUKA',zorder=4)
            for method,color,label in (('pcg','#d4551b','PCG 21 x 21'),('galerkin','#007f86','Galerkin 21 x 21')):
                if method not in curves:continue
                c=curves[method];ax.plot(c['x'],c[component],color=color,lw=1.6,label=label)
            ax.set(title=f'{material.title()} {energy} MeV | '+('Primary (continuous score)' if component=='primary' else 'Primary + secondary'),xlim=(0,10 if energy==100 else 40),ylim=(-.02,1.08),xlabel='Depth (cm)',ylabel='Peak-normalized IDD')
            if 'galerkin' not in curves:
                ax.text(.98,.15,'Galerkin 21 x 21: computing',transform=ax.transAxes,ha='right',fontsize=9,color='#007f86')
            ax.grid(alpha=.22);ax.legend(fontsize=9,loc='upper left',framealpha=.9)
    fig.supxlabel('Each curve clipped at zero and normalized to its own peak; no depth shifts.',fontsize=10)
    page=OUT/'idd_pcg_galerkin_angle21.pdf';fig.savefig(page);fig.savefig(page.with_suffix('.png'),dpi=145);plt.close(fig)
    backup=OUT/'original_before_page1_replacement.pdf'
    if not backup.exists():shutil.copy2(PDF,backup)
    old=pymupdf.open(PDF);new=pymupdf.open();new.insert_pdf(pymupdf.open(page));new.insert_pdf(old,from_page=1)
    assert len(new)==len(old)
    for i in range(1,len(old)):
        assert old[i].get_text()==new[i].get_text()
        assert old[i].get_pixmap().samples==new[i].get_pixmap().samples
    metadata=old.metadata;metadata['subject']='Page 1: full-metric PCG and sine Galerkin at 21x21 with FLUKA stopping. Later pages retained as historical comparisons.'
    new.set_metadata(metadata)
    temp=OUT/'updated.pdf';new.save(temp,garbage=4,deflate=True);new.close();old.close();temp.replace(PDF)
    (OUT/'provenance.json').write_text(json.dumps({'curves':provenance,'unchanged_pages':[2,3,4,5],'target':str(PDF)},indent=2)+'\n')
    print('Replaced page 1; pages 2-5 verified unchanged.',flush=True)

if __name__=='__main__':
    import sys
    if '--wait' in sys.argv:
        p=batch_path('bone230','galerkin',21)/'status.json'
        while not json.loads(p.read_text()).get('complete'):
            batch=ROOT/'pcg_galerkin_bone_water230_moments/batch_status.json'
            status=json.loads(batch.read_text())
            if status.get('error'):raise RuntimeError(status['error'])
            time.sleep(20)
    main()
