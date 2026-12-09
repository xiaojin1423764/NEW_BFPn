"""No extra physics terms: independent nonelastic-rate inputs and controls."""
import csv,json,os,shutil,subprocess,time
import numpy as np
from run_low_energy_stopping_audit import ROOT,write,digest
from run_primary_elastic_controls import BASE
from analyze_water_dst import normalized
OUT=ROOT/'original_equation_input_audit'
RAW=[ROOT/'consistent_source_primary_audit/fluka_removal_usdraw/water_removal001_PRIMARY_REMOVAL.csv',ROOT/'primary_elastic_jump_audit/fluka_continuation/continuation001_PRIMARY_REMOVAL.csv']

def csvout(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def build(group,minimum):
    a=[np.genfromtxt(p,delimiter=',',names=True) for p in RAW];h=.518;rows=[]
    for start in range(0,500,group):
        b=[v[start:min(start+group,500)] for v in a];N=[v['inelastic_101_count'].sum() for v in b];L=[v['track_length_cm'].sum() for v in b];n=sum(N);length=sum(L)
        rows.append({'Elo':1+start*h,'Ehi':1+min(start+group,500)*h,'energy_MeV':float(b[0]['energy_mid_mev'].mean()),'events':int(n),'track_length':float(length),'rate':float(n/length) if length else 0,'poisson_relative_se':float(1/np.sqrt(n)) if n else None,'seed1_rate':float(N[0]/L[0]) if L[0] else 0,'seed2_rate':float(N[1]/L[1]) if L[1] else 0,'seed_rate_z_approx':float((N[0]/L[0]-N[1]/L[1])/np.sqrt(N[0]/L[0]**2+N[1]/L[1]**2)) if min(N)>0 else None})
    reliable=[r for r in rows if r['events']>=200 and r['Elo']>=minimum]
    centers=np.array([r['energy_MeV'] for r in reliable]);rates=np.array([r['rate'] for r in reliable]);E=a[0]['energy_mid_mev']
    original=ROOT.parents[2]/'BFPn_GPU/BFPn_CPU_Solver/water';sig=np.loadtxt(original/'cross_total.txt');use=(E>=centers[0])&(E<=centers[-1]);sig[use]=np.interp(E[use],centers,rates)
    folder=OUT/f'pooled_g{group}_min{minimum:g}';inputs=folder/'input';inputs.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(original/'data_cross.txt',inputs/'data_cross.txt');np.savetxt(inputs/'cross_total.txt',sig,fmt='%.17g');csvout(folder/'event_rates.csv',rows)
    write(folder/'input_manifest.json',{'group_cells':group,'minimum_bin_lower_MeV':minimum,'reliable_center_range_MeV':[float(centers[0]),float(centers[-1])],'event_histories':400000,'raw_sha256':{str(p):digest(p) for p in RAW},'policy':'events/primary track length, pool independent runs, >=200 events/bin, interpolate only inside reliable centers; original outside. No IDD fitting, no elastic jump, original equation.'})
    return folder

def run(folder,steps=2000,angle=41):
    if steps!=2000:
        source=folder;folder=OUT/(source.name+f'_nx{steps}');folder.mkdir(exist_ok=True);inputs=source/'input'
    else:inputs=folder/'input'
    if angle!=41:
        source=folder;folder=OUT/(source.name+f'_angle{angle}');folder.mkdir(exist_ok=True)
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):return folder
    template=json.loads((BASE/'run_manifest.json').read_text());cmd=template['command'].copy();cmd[1]=str(steps)
    for flag,value in [('--data',inputs),('--output-dir',folder)]:cmd[cmd.index(flag)+1]=str(value)
    for flag in ['--nmu','--nom']:cmd[cmd.index(flag)+1]=str(angle)
    # Use the historical solver without the new jump include/patch.
    assert cmd[0]==str(ROOT/'water230_nonuniform_primary_verified/build/bfp_full_metric_solver')
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')};env.update(OPENBLAS_NUM_THREADS='1',BFPN_ANGLE_MESH_ALPHA='3',BFPN_FULL_MODEL_CAPTURE='1')
    write(folder/'run_manifest.json',{'command':cmd,'environment':{k:v for k,v in env.items() if k.startswith('BFPN_')},'binary_sha256':digest(cmd[0]),'sigma_sha256':digest(inputs/'cross_total.txt'),'scope':'Original equation/baseline binary; only sigma_c,t input changes. No new physical terms.'})
    write(folder/'status.json',{'complete':False});print('Start',folder.name,flush=True);start=time.monotonic()
    with (folder/'run.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True);assert len(d)==steps and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    audits=[dict(v.split('=',1) for v in l.split() if '=' in v) for l in (folder/'run.log').read_text().splitlines() if l.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert float(a['max_true_rel'])<1e-9
        assert all(int(a[k])==0 for k in ['over_1e-9','significant_breakdown','significant_maxiter'])
    write(folder/'status.json',{'complete':True,'seconds':time.monotonic()-start,'pcg_audits':audits});print('Finish',folder.name,flush=True);return folder

def main():
    OUT.mkdir(exist_ok=True)
    cases=[run(build(g,minimum)) for g,minimum in [(20,30),(20,11),(10,11),(40,20)]]
    cases.append(run(cases[1],4000))
    cases.append(run(cases[1],angle=61))
    write(OUT/'run_list.json',{'complete':True,'folders':[str(p) for p in cases]})
if __name__=='__main__':main()
