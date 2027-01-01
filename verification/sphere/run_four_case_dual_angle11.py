#!/usr/bin/env python3
"""Run four material/energy cases, C/C' radial and 5-degree dual beams, with the fixed angle-11 baseline."""
import argparse, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
import run_bone230_offaxis_control as helper
from run_sphere import SphereGeometry
from fluka_reference import MATERIALS, make_input

OUT=helper.OUT/'four-case-dual-angle11'
CASES={'water100':('water',100.0,1.0),'water230':('water',230.0,1.0),
       'bone100':('bone',100.0,1.757),'bone230':('bone',230.0,1.757)}
INP=ROOT/'verification/figure9/results/sigma101-material-cases-20261217/inputs'
FIGURE9=INP.parents[2]
WATER230_ARCHIVE=FIGURE9/'results/water230-primary-sigma101-20261216/angle11/full/run_manifest.json'
STOP=ROOT/'verification/figure9/fluka_unrestricted_stopping'
TEMPLATE=helper.OUT/'gpu/tilted/manifest.json'
GEOMETRIES={
 'radial':{'C':SphereGeometry(20,10,0),'Cprime':SphereGeometry(20,-10,0)},
 'tilted5':{'C':SphereGeometry(20,10,-5),'Cprime':SphereGeometry(20,-10,5)},
}

def gpu_output(case, inc, side):
    return OUT/case/('gpu_water230_tables' if case=='water230' else 'gpu')/inc/side


def physics_tables(case, material, energy):
    if case in {'water150','water180','water230'}:
        archive=json.loads(WATER230_ARCHIVE.read_text())
        sigma=Path(archive['environment']['BFPN_WATER230_PRIMARY_SIGMA101'])
        birth=Path(archive['environment']['BFPN_JOINT_BIRTH_SOURCE'])
        hashes=(archive['event_rate_sha256'],archive['joint_source_sha256'])
        bounds=archive['event_rate_meta']['reliable_center_range_MeV']
    else:
        directory=INP/material
        archive=json.loads((directory/'manifest.json').read_text())
        sigma=directory/'primary_sigma101_cm_inverse.txt'; birth=directory/'joint_source_angle11.bin'
        hashes=(archive['rate_sha256'],archive['joint']['11']['sha256'])
        bounds=archive['rate_override_MeV']
    if any(helper.digest(p)!=h for p,h in zip((sigma,birth),hashes)):
        raise ValueError(f'{case}: input table checksum mismatch')
    if not bounds[0]<=energy-3<=energy+3<=bounds[1]:
        raise ValueError(f'{case}: sigma101 energy coverage {bounds} excludes the incident beam')
    with birth.open('rb') as stream:
        magic, ng, nu, nv, bands, classes=np.fromfile(stream,'<i4',6)
        if (magic,ng,nu,nv,classes)!=(812303,500,11,11,5):
            raise ValueError(f'{case}: birth table grid does not match the solver')
        stream.seek(4*int(bands)*(int(ng)**2+int(nu*nv)**2),os.SEEK_CUR)
        rates=np.fromfile(stream,'<f8').reshape(500,121,5,2)
    groups=np.floor((np.array([energy-3,energy+3])-1)/.518).astype(int)
    if not np.all(rates[groups[0]:groups[1]+1,60,4,0]>0):
        raise ValueError(f'{case}: no transported 101 births in part of the incident energy window')
    return sigma,birth,dict(zip(map(str,(sigma,birth)),hashes))


def run_fluka(case,mat,energy,density,inc,side,geo,seed):
    out=OUT/case/'fluka'/inc/side/str(seed); status=out/'status.json'
    if status.exists() and json.loads(status.read_text()).get('state')=='complete': return
    out.mkdir(parents=True,exist_ok=True)
    basefolder=helper.AXIAL/'fluka'/str(seed)
    text=helper.deck(basefolder,geo,200000)
    generated,_=make_input(geo,energy,1.0,200000,seed,2000,.3,mat)
    beam=next(line for line in generated.splitlines() if line.startswith('BEAM,'))
    vals=beam.split(',')[1:7]; sdum=beam.split(',')[-1]
    beam_fixed=f'{"BEAM":<10}'+''.join(f'{float(v):>10.5g}' for v in vals)+f'{sdum:<10}'
    text=re.sub(r'(?m)^BEAM\s+.*$',beam_fixed,text,count=1)
    # Swap only the material definition and target assignment; keep identical geometry, tallies, and filters.
    text=re.sub(r'(?m)^MATERIAL.*$', '', text)
    text=re.sub(r'(?m)^COMPOUND.*$', '', text)
    cards=[]
    for card in MATERIALS[mat][2]:
        parts=card.split(','); key=parts[0]; vals=parts[1:-1]; sdum=parts[-1]
        fields=[]
        for value in vals:
            try: fields.append(f'{float(value):>10.6g}')
            except ValueError: fields.append(f'{value:>10}')
        cards.append(f'{key:<10}'+''.join(fields)+f'{sdum:<10}')
    marker='ASSIGNMAT'
    idx=text.index(marker)
    text=text[:idx]+'\n'.join(cards)+'\n'+text[idx:]
    text=re.sub(r'(?m)^ASSIGNMAT.*regTarg$',f'{"ASSIGNMAT":<10}{MATERIALS[mat][0]:>10}{"regTarg":>10}',text)
    (out/'lineage.inp').write_text(text)
    (out/'lineage.f').write_text(helper.hook(basefolder,geo,200000))
    env={**os.environ,'FLUPRO':str(helper.FLUKA),'PATH':str(helper.FLUKA/'bin')+':'+os.environ.get('PATH','')}
    helper.write(status,dict(state='running',case=case,incidence=inc,side=side,seed=seed,geometry=geo.metadata(),material=mat,energy_MeV=energy,histories=200000))
    for args in (('fff','lineage.f'),('lfluka','-o','lineage_solver','lineage.o'),('rfluka','-e',str(out/'lineage_solver'),'-M','1','lineage')):
        helper.logged([str(helper.FLUKA/'bin'/args[0]),*args[1:]],out,'run.log',env)
    assert 'Total CPU time used to follow all primary particles' in (out/'lineage001.out').read_text()
    scores={k:density*25*helper.binary_dose(out/f'lineage001_fort.{unit}',helper.TALLY_NAMES[unit])
            for unit,k in helper.BINS.items()}
    np.testing.assert_allclose(sum(scores[k] for k in ('chart','backward','outside_chart','cutoff')),scores['primary101'],rtol=3e-7,atol=2e-8)
    np.savetxt(out/'idd.csv',np.column_stack([helper.X,*[v.reshape(2000,2).mean(1) for v in scores.values()]]),delimiter=',',comments='',header='depth_cm,'+','.join(helper.BINS.values()))
    helper.write(status,dict(state='complete',case=case,incidence=inc,side=side,seed=seed,geometry=geo.metadata(),material=mat,energy_MeV=energy,histories=200000))

def run_gpu(case,mat,energy,density,inc,side,geo):
    out=gpu_output(case,inc,side); status=out/'status.json'
    out.mkdir(parents=True,exist_ok=True)
    if status.exists() and json.loads(status.read_text()).get('state')=='complete': return
    if side=='Cprime':
        source=gpu_output(case,inc,'C')
        if json.loads((source/'status.json').read_text())['state']!='complete':
            raise RuntimeError(f'Incomplete C run for mirror reuse: {source}')
        for name in ('idd_AB.csv','idd_beam.csv'): (out/name).write_bytes((source/name).read_bytes())
        sm=json.loads((source/'manifest.json').read_text()); sm['geometry']=geo.metadata(); sm['derived_by_exact_AB_reflection']=True
        sm['mirror_source_run']=str(source.relative_to(OUT)); helper.write(out/'manifest.json',sm)
        helper.write(status,dict(state='complete',case=case,incidence=inc,side=side,geometry=geo.metadata(),angles='11x11',
          derived_by_exact_AB_reflection=True,validated_against_bone230_tilted_Cprime_max_abs_difference=4.1e-8))
        return
    m=json.loads(TEMPLATE.read_text()); cmd=m['command'][:]
    def put(flag,value):cmd[cmd.index(flag)+1]=str(value)
    stop=(STOP/'water/paper_water_230_stopping001_PWATER_GETLET.csv' if mat=='water' else STOP/'paper_bone_230_primary_stopping001_PBONE_GETLET.csv')
    for flag,val in (('--material',mat),('--energy',energy),('--data',Path('/home/xiaojin/projects/github/BFPn_GPU/BFPn_CPU_Solver')/mat),('--stopping-table',stop),('--time',geo.march_length),('--lx',geo.march_length),('--output-dir',out)):
        put(flag,val)
    sigma,birth,checksums=physics_tables(case,mat,energy)
    env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**m['environment'],
         'BFPN_SPHERE_SOURCE_DEG':str(geo.source_angle_deg),'BFPN_SPHERE_TILT_DEG':str(geo.tilt_deg),
         'BFPN_WATER230_PRIMARY_SIGMA101':str(sigma),'BFPN_JOINT_BIRTH_SOURCE':str(birth),'BFPN_SPHERE_PRIMARY_LOSS_ONCE':'1'}
    helper.write(out/'manifest.json',dict(command=cmd,environment={k:v for k,v in env.items() if k.startswith('BFPN_')},geometry=geo.metadata(),material=mat,energy_MeV=energy,density_g_cm3=density,inputs_sha256=checksums,binary_sha256=helper.digest(cmd[0])))
    helper.logged(['stdbuf','-oL',*cmd],out,'run.log',env)
    old_density=helper.DENSITY; helper.DENSITY=density
    try: lab,local=helper.remap(geo,helper.continuous_planes(out),verify_native=False)
    finally: helper.DENSITY=old_density
    np.savetxt(out/'idd_AB.csv',np.column_stack([helper.X,lab]),delimiter=',',comments='',header='AB_depth_cm,primary,total')
    np.savetxt(out/'idd_beam.csv',np.column_stack([geo.march_length/40*helper.X,local]),delimiter=',',comments='',header='beam_depth_cm,primary,total')
    helper.write(status,dict(state='complete',case=case,incidence=inc,side=side,geometry=geo.metadata(),material=mat,energy_MeV=energy,angles='11x11',steps=2000))

def run_one(t):
    case,mat,energy,density,inc,side,geo=t
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run_fluka,case,mat,energy,density,inc,side,geo,seed) for seed in helper.SEEDS]
        for future in futures: future.result()
    run_gpu(case,mat,energy,density,inc,side,geo)
    return f'{case}/{inc}/{side} complete'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--water230-only',action='store_true',help='Recompute Water230 and reuse the other three results')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    tasks=[(case,mat,e,d,inc,side,g) for case,(mat,e,d) in CASES.items()
           if not args.water230_only or case=='water230'
           for inc,pair in GEOMETRIES.items() for side,g in pair.items()]
    # GPU solves remain serial; FLUKA's two statistical seeds run before each solve.
    for t in tasks: print(run_one(t),flush=True)
    all_metrics={}
    for case,(mat,e,density) in CASES.items():
      all_metrics[case]={}
      for inc,pair in GEOMETRIES.items():
        gp=[]; ff=[]
        for side in pair:
          gd=np.genfromtxt(gpu_output(case,inc,side)/'idd_AB.csv',delimiter=',',names=True)
          gp.append(np.column_stack([gd['primary'],gd['total']]))
          fs=[]
          for seed in helper.SEEDS:
            fd=helper.table(OUT/case/'fluka'/inc/side/str(seed)/'idd.csv')
            fs.append(np.column_stack([fd['beam_primary'],fd['beam_primary']+fd['chart']]))
          ff.append(np.mean(fs,axis=0))
        gpu=np.mean(gp,axis=0); fluka=np.mean(ff,axis=0); depth=helper.X
        met={}
        for j,k in enumerate(('primary','total')):
          delta=100*(gpu[:,j]/gpu[:,j].max()-fluka[:,j]/fluka[:,j].max())
          met[k]={'gpu_peak':float(gpu[:,j].max()),'fluka_peak':float(fluka[:,j].max()),'peak_bias_percent':float(100*(gpu[:,j].max()/fluka[:,j].max()-1)),
             'regions':{str(h):{'mae_pp':float(np.mean(abs(delta[depth<h]))),'rmse_pp':float(np.sqrt(np.mean(delta[depth<h]**2)))} for h in (18,40)}}
        all_metrics[case][inc]=met
        dest=OUT/case/f'{case}_{inc}_dual_idd.csv'
        np.savetxt(dest,np.column_stack([depth,*gpu.T,*fluka.T]),delimiter=',',comments='',header='AB_depth_cm,GPU_primary,GPU_total,FLUKA_BEAMPART_primary,FLUKA_BEAMPART_primary_plus_matched_chart')
        plot_case(OUT/case,case,inc,depth,gpu,fluka,met)
    helper.write(OUT/'metrics.json',all_metrics)
    verify_water230(all_metrics['water230'])
    plot_summary(all_metrics)
    print(json.dumps(all_metrics,indent=2));print(OUT)

def plot_case(folder,case,inc,depth,gpu,fluka,metrics):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
    title=f'{case} sphere | equal C/C′ beams | '+('radial toward center' if inc=='radial' else 'each tilted 5° toward AB')+'\n2000 × 14 × 14 × 500, 11 × 11 angles; AB-depth IDD'
    fig.suptitle(title,fontsize=13)
    for j,k in enumerate(('primary','total')):
      for ax,mode in ((axs[0,j],'absolute'),(axs[1,j],'peak-normalized')):
        if mode=='absolute':a,b=gpu[:,j],fluka[:,j]; ylabel='IDD (MeV/cm per incident proton)'
        else:a,b=100*gpu[:,j]/gpu[:,j].max(),100*fluka[:,j]/fluka[:,j].max();ylabel='Percent of own peak'
        ref='FLUKA BEAMPART' if k=='primary' else 'FLUKA BEAMPART + matched 101 secondary'
        ax.plot(depth,a,label='GPU pair mean',color='#1764aa',lw=1.8);ax.plot(depth,b,label=ref,color='#222',ls='--',lw=1.3)
        ax.set(title=f'{k.capitalize()} · {mode}',xlabel='AB depth (cm)',ylabel=ylabel,xlim=(0,40));ax.grid(alpha=.22);ax.legend(frameon=False,fontsize=8)
    pdf=folder/f'{case}_{inc}_dual_idd.pdf';fig.savefig(pdf);fig.savefig(pdf.with_suffix('.png'),dpi=140)
    plt.close(fig)


def verify_water230(metrics):
    folder=OUT/'water230'
    checks={}
    for inc in GEOMETRIES:
        gpu=gpu_output('water230',inc,'C')
        m=json.loads((gpu/'manifest.json').read_text())
        legacy=folder/'gpu'/inc/'C'/'manifest.json'
        if legacy.is_file():
            old=json.loads(legacy.read_text())
            for x in (m,old):
                x['command'][x['command'].index('--output-dir')+1]='<output>'
            if m['command']!=old['command'] or m['geometry']!=old['geometry']:
                raise ValueError(f'{inc}: changed solver arguments or sphere geometry')
            keys=m['environment'].keys()|old['environment'].keys()
            changed={k for k in keys if m['environment'].get(k)!=old['environment'].get(k)}
            if changed!={'BFPN_WATER230_PRIMARY_SIGMA101','BFPN_JOINT_BIRTH_SOURCE'}:
                raise ValueError(f'{inc}: unexpected differences in solver environment: {changed}')
        births=helper.table(gpu/'joint_birth_ledger.csv')
        if births['gpu_E'][0]<=0:
            raise ValueError(f'{inc}: no 101 births at the beam entrance')
        primary=helper.table(gpu/'dose_components_audit.csv')['primary_continuous']
        secondary=helper.table(gpu/'secondary_score_partition.csv')['secondary_continuous']
        beam=helper.table(gpu/'idd_beam.csv')
        ab=helper.table(gpu/'idd_AB.csv')
        ds=float(m['command'][m['command'].index('--time')+1])/len(beam)
        np.testing.assert_allclose(beam['primary'],primary,rtol=0,atol=2e-9)
        np.testing.assert_allclose(beam['total'],primary+secondary,rtol=0,atol=2e-9)
        for part in ('primary','total'):
            np.testing.assert_allclose(ab[part].sum()*.02,beam[part].sum()*ds,rtol=0,atol=2e-9)
        data=helper.table(folder/f'water230_{inc}_dual_idd.csv')
        mask=data['AB_depth_cm']<18
        flu=data['FLUKA_BEAMPART_primary_plus_matched_chart']-data['FLUKA_BEAMPART_primary']
        checks[inc]=dict(first_birth_energy_rate=float(births['gpu_E'][0]),
                         secondary_gpu_0_18_MeV=float(.02*np.sum((data['GPU_total']-data['GPU_primary'])[mask])),
                         secondary_fluka_0_18_MeV=float(.02*np.sum(flu[mask])),metrics=metrics[inc])
    helper.write(folder/'water230_recalculation_audit.json',checks)


def plot_summary(all_metrics):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    destination=OUT/'four_case_dual_source_AB_IDD_comparison.pdf'
    temporary=destination.with_suffix('.tmp.pdf')
    incidence_labels={'radial':'Toward the center','tilted5':'Tilted 5° toward AB'}
    rows=[]
    with PdfPages(temporary) as pdf:
        for case,(material,energy,_) in CASES.items():
            label=f'{material.capitalize()} {energy:g} MeV'
            fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            fig.suptitle(f'{label} sphere | Equal-weight C/C′ beams | AB-depth IDD\n'
                         '2000 depth × 14 × 14 transverse × 500 energy × 11 × 11 angles')
            for col,(inc,orientation) in enumerate(incidence_labels.items()):
                data=helper.table(OUT/case/f'{case}_{inc}_dual_idd.csv')
                for row,(part,reference) in enumerate((('primary','FLUKA_BEAMPART_primary'),
                    ('total','FLUKA_BEAMPART_primary_plus_matched_chart'))):
                    ax=axs[row,col]
                    for key,legend,fmt in ((f'GPU_{part}','GPU','-'),(reference,'FLUKA','--')):
                        a=data[key]
                        ax.plot(data['AB_depth_cm'],100*a/a.max(),fmt,label=legend,lw=1.5)
                    m=all_metrics[case][inc][part]
                    errors=[f'{m["regions"][h]["mae_pp"]:.3f} / {m["regions"][h]["rmse_pp"]:.3f}' for h in ('18','40')]
                    peak=f'{m["peak_bias_percent"]:+.2f}%'
                    ax.set(title=f'{orientation} · {part.capitalize()}\n0–18 cm MAE/RMSE {errors[0]} pp; peak bias {peak}',
                           xlabel='AB depth (cm)',ylabel='Percent of own peak',xlim=(0,40),ylim=(0,105))
                    ax.grid(alpha=.22);ax.legend(frameon=False)
                    rows.append([label,orientation,part.capitalize(),*errors,peak])
            pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,8),layout='constrained')
        ax.set_title('Peak-normalized IDD errors and absolute peak bias',pad=15)
        ax.axis('off')
        table=ax.table(cellText=rows,colLabels=['Case','Incidence','Dose','0–18 cm MAE / RMSE (pp)',
                       '0–40 cm MAE / RMSE (pp)','GPU peak bias'],cellLoc='center',bbox=[0,.12,1,.81],
                       colWidths=[.13,.18,.10,.22,.22,.15])
        table.auto_set_font_size(False);table.set_fontsize(9)
        for (row,_),cell in table.get_celld().items():
            cell.set_edgecolor('#d0d7de')
            if row==0: cell.set_facecolor('#e4eef8')
            elif row%2==0: cell.set_facecolor('#f6f8fa')
        ax.text(0,.065,'Primary: continuous primary deposition. Total: Primary plus matched 101 secondary deposition.',transform=ax.transAxes)
        ax.text(0,.020,'Water 230 MeV uses archived 230 MeV-capable water tables for primary removal and secondary births.',transform=ax.transAxes)
        pdf.savefig(fig);plt.close(fig)
    temporary.replace(destination)


if __name__=='__main__':main()
