"""Validated compact FP64 spectral Galerkin water230 continuation to 41x41.

Preserves yesterday's inputs, discretization, moments and all old outputs.
Run with the Figure9 venv; progress and validation are persisted under OUT.
"""
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy.linalg import eigh, expm
from prepare_sine_galerkin_angle import assemble
from prepare_full_metric_sine_angle import strong_form_check
from prepare_water_dst_angle import water_sigma_tr
from run_full_metric_case import digest, finalize

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'eq112_113_weak_reference_secondary/water230_galerkin_psi_order'
OPT = OUT/'optimization41'
SOLVER = ROOT/'build-water41-optimized/bfp_full_metric_solver'
BASE = ROOT/'eq112_113_weak_reference_secondary/full_metric_four_cases'
STATE = OPT/'status.json'


def write(path, data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(path)


def spectral_operator(n):
    folder=OPT/'operators'; folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'water230_n{n}_spectral.bin'
    if path.exists():
        info=json.loads(path.with_suffix('.json').read_text())
        assert digest(path)==info['sha256']
        return path
    started=time.time()
    if n in (11,21):
        old=BASE if n==11 else BASE.with_name('full_metric_four_cases_angle21')
        z=np.load(old/'operators/water230_galerkin_matrices.npz')
        mass,stiffness,nodal,inverse,eig,vectors,q,sigma=[z[k] for k in
            ('mass','stiffness','nodal','inverse','eigenvalues','eigenvectors','sqrt_q','sigma_tr')]
        checks={'reference_matrices_sha256':digest(old/'operators/water230_galerkin_matrices.npz')}
    else:
        mass,stiffness,nodal,inverse=assemble(n,nq=96)
        ml,kl,_,_=assemble(n,nq=128)
        me=float(np.linalg.norm(mass-ml)/np.linalg.norm(mass))
        ke=float(np.linalg.norm(stiffness-kl)/np.linalg.norm(stiffness))
        assert me<2e-12 and ke<2e-12,(me,ke)
        del ml,kl
        checks={**strong_form_check(n,mass,stiffness),'mass_96_vs_128':me,'stiffness_96_vs_128':ke}
        eig,vectors=eigh(stiffness,mass)
        grid=-1+(np.arange(n)+1)*2/(n+1)
        u,v=np.meshgrid(grid,grid,indexing='ij'); q=np.sqrt(1+u.ravel()**2+v.ravel()**2)
        sigma=np.array([water_sigma_tr(1+(g+.5)*259/500) for g in range(500)])
    assert eig.min()>0
    left=(nodal@vectors)/q[:,None]
    right=(vectors.T@mass@inverse)*q[None,:]
    ident=float(np.max(np.abs(left@right-np.eye(n*n))))
    residual=float(np.linalg.norm(stiffness@vectors-(mass@vectors)*eig)/np.linalg.norm(stiffness@vectors))
    assert ident<3e-12 and residual<2e-12,(ident,residual)
    decay=np.exp(-.01*sigma[:,None]*eig)
    g=442
    direct=nodal@expm(-.01*sigma[g]*np.linalg.solve(mass,stiffness))@inverse
    direct*=q[None,:]/q[:,None]
    spectral=(left*decay[g])@right
    err=float(np.max(np.abs(direct-spectral)))
    assert err<3e-12,err
    checks.update(identity_max_abs=ident,eigen_relative_residual=residual,direct_expm_max_abs=err)
    with path.open('wb') as f:
        np.array([n,500],dtype='<i4').tofile(f)
        np.asarray(left.T,dtype='<f8').tofile(f)
        np.asarray(right.T,dtype='<f8').tofile(f)
        np.asarray(decay,dtype='<f8').tofile(f)
    np.savez(folder/f'water230_n{n}_matrices.npz',mass=mass,stiffness=stiffness,
        nodal=nodal,inverse=inverse,eigenvalues=eig,eigenvectors=vectors,sqrt_q=q,sigma_tr=sigma)
    write(path.with_suffix('.json'),{'n':n,'ng':500,'dt_cm':.02,'density':1.,'small_angle_approximation':False,
        'method':'same full-metric sine Galerkin exponential L exp(-tau lambda) R, FP64',
        'validation':checks,'sha256':digest(path),'bytes':path.stat().st_size,'seconds':time.time()-started})
    print('operator',n,checks,flush=True)
    return path


def operator(n):
    old=spectral_operator(n)
    path=old.with_name(f'water230_n{n}_parity.bin')
    if path.exists():
        assert digest(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
        return path
    z=np.load(old.with_name(f'water230_n{n}_matrices.npz'))
    mass,stiffness,nodal,inverse,q,sigma=[z[k] for k in
        ('mass','stiffness','nodal','inverse','sqrt_q','sigma_tr')]
    h=n//2
    bases=[]
    for parity in (0,1):
        b=np.zeros((n,h+(parity==0)))
        for j in range(b.shape[1]):
            if j==h:b[j,j]=1.
            else:b[j,j]=2**-.5;b[n-1-j,j]=(1 if parity==0 else -1)*2**-.5
        bases.append(b)
    groups=[];reconstructed=np.zeros((n*n,n*n));checks=[]
    for pu in (0,1):
        for pv in (0,1):
            # Sine mode k (1-based) has reflection parity (-1)^(k+1).
            ids=np.array([i*n+j for i in range(n) for j in range(n) if i%2==pu and j%2==pv])
            mb=mass[np.ix_(ids,ids)]; kb=stiffness[np.ix_(ids,ids)]
            eig,v=eigh(kb,mb)
            basis=np.kron(bases[pu],bases[pv])
            left=(basis.T@(nodal[:,ids]/q[:,None]))@v
            right=(v.T@mass[ids,:]@inverse*q[None,:])@basis
            identity=float(np.max(np.abs(left@right-np.eye(len(ids)))))
            assert identity<3e-12
            decay=np.exp(-.01*sigma[:,None]*eig)
            probe=(left*decay[442])@right
            reconstructed+=basis@probe@basis.T
            groups.append((len(ids),left,right,decay))
            checks.append(identity)
    full=np.fromfile(old,dtype='<f8',offset=8)
    m=n*n;left=full[:m*m].reshape(m,m).T;right=full[m*m:2*m*m].reshape(m,m).T
    decay=full[2*m*m:].reshape(500,m)
    error=float(np.max(np.abs(reconstructed-(left*decay[442])@right)))
    assert error<3e-12,error
    with path.open('wb') as f:
        np.array([n,500]+[g[0] for g in groups],dtype='<i4').tofile(f)
        for d,left,right,decay in groups:
            left.T.astype('<f8').tofile(f);right.T.astype('<f8').tofile(f);decay.astype('<f8').tofile(f)
    write(path.with_suffix('.json'),{'n':n,'ng':500,'dt_cm':.02,'density':1.,'small_angle_approximation':False,
        'method':'FP64 full-metric sine Galerkin exponential, all four reflection parity sectors',
        'dimensions':[g[0] for g in groups],'identity_errors':checks,'parity_vs_full_exponential_max_abs':error,
        'base_spectral_metadata':str(old.with_suffix('.json')),'bytes':path.stat().st_size,'sha256':digest(path)})
    print('parity operator',n,error,flush=True)
    return path


def run(n,steps,label,optimized=True):
    output=OPT/label
    if output.exists():
        status=json.loads((output/'status.json').read_text())
        assert status['complete'],f'Incomplete existing output {output}'
        return output,status
    op=operator(n) if optimized else (BASE if n==11 else BASE.with_name('full_metric_four_cases_angle21'))/f'operators/water230_n{n}_full_metric.bin'
    baseline=json.loads((OUT/f'angle{n if n!=41 else 21}/fluka_S/run_manifest.json').read_text())
    for file,sha in baseline['inputs_sha256'].items(): assert digest(file)==sha,file
    table=Path(baseline['stopping_table']);assert digest(table)==baseline['stopping_table_sha256']
    cmd=baseline['command'].copy();cmd[0]=str(SOLVER if optimized else OUT/'bfp_full_metric_solver');cmd[1]=str(steps)
    for flag,val in (('--nmu',n),('--nom',n),('--time',steps*.02),('--lx',steps*.02),('--output-dir',output)):
        cmd[cmd.index(flag)+1]=str(val)
    output.mkdir(parents=True)
    start=time.time()
    source=OUT/('optimized_source' if optimized else 'source')
    manifest={**baseline,'command':cmd,'started_unix':start,'grid':{**baseline['grid'],'nx':steps,'nmu':n,'nom':n},
        'binary_sha256':digest(cmd[0]),'operator':str(op),'operator_sha256':digest(op),'operator_metadata':json.loads(op.with_suffix('.json').read_text()),
        'source_files_sha256':{str(p.relative_to(source)):digest(p) for p in sorted(source.rglob('*')) if p.is_file()},
        'optimization':'FP64 reflection parity batched spectral exponential, native sm120 compilation' if optimized else 'original reference'}
    write(output/'run_manifest.json',manifest)
    write(output/'status.json',{'complete':False,'started_unix':start})
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',BFPN_FULL_METRIC_SINE_ANGLE_FILE=str(op),
        BFPN_FULL_METRIC_SINE_DT='.02',BFPN_FULL_METRIC_SINE_DENSITY='1')
    with (output/'run.log').open('w') as f:
        p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
    assert p.returncode==0,f'Solver failure: {output}/run.log'
    moments=np.loadtxt(output/'energy_moments.txt').reshape(steps,500,5)
    assert np.isfinite(moments).all()
    np.testing.assert_array_equal(moments[:,:,2],np.broadcast_to(np.arange(500),(steps,500)))
    np.testing.assert_allclose(moments[:,0,1],np.arange(1,steps+1)*.02,atol=1e-12,rtol=0)
    finalize('water230','galerkin',output,steps,.02,table,start,n)
    status=json.loads((output/'status.json').read_text())
    status.update(moments_rows=steps*500,moments_sha256=digest(output/'energy_moments.txt'))
    write(output/'status.json',status)
    print(label,status,flush=True)
    return output,status


def compare(reference,actual,steps):
    report={}
    for filename in ('energy_moments.txt','dose_components_audit.csv'):
        kwargs={} if filename.endswith('.txt') else {'delimiter':',','skiprows':1}
        a=np.loadtxt(reference/filename,**kwargs,max_rows=steps*500 if filename.endswith('.txt') else steps)
        b=np.loadtxt(actual/filename,**kwargs)
        assert a.shape==b.shape and np.isfinite(b).all()
        # Per-column scale avoids allowing a large energy column to mask psi errors.
        scale=np.max(np.abs(a),axis=0)
        normalized=np.max(np.abs(a-b),axis=0)/np.maximum(scale,1e-30)
        assert np.max(normalized)<2e-10,(filename,normalized)
        report[filename]={'max_abs_by_column':np.max(np.abs(a-b),axis=0).tolist(),
            'relative_to_column_max':normalized.tolist()}
    return report


def main():
    OPT.mkdir(exist_ok=True)
    state={'complete':False,'started_unix':time.time(),'phase':'validation'};write(STATE,state)
    try:
        checks={}
        for n in (11,21):
            state['current']=f'validate_angle{n}';write(STATE,state)
            ref,old=run(n,100,f'reference{n}_100',False)
            fast,new=run(n,100,f'parity{n}_100')
            checks[str(n)]={'comparison':compare(ref,fast,100),
                'yesterday_prefix':compare(OUT/f'angle{n}/fluka_S',fast,100),
                'reference_seconds':old['seconds'],'optimized_seconds':new['seconds'],
                'speedup':old['seconds']/new['seconds']}
            write(OPT/'validation.json',checks)
        state.update(phase='build41',current='operator41');write(STATE,state)
        operator(41)
        state.update(phase='smoke41',current='angle41_10');write(STATE,state)
        smoke,smoke_status=run(41,10,'angle41_parity_smoke10')
        old_smoke=OPT/'angle41_smoke10'
        if (old_smoke/'energy_moments.txt').exists():
            checks['41_smoke_vs_full_spectral']=compare(old_smoke,smoke,10)
            write(OPT/'validation.json',checks)
        state.update(phase='production',current='angle41/fluka_S');write(STATE,state)
        # Production remains alongside yesterday's angle11/angle21 outputs.
        prod=OUT/'angle41'
        prod.mkdir(exist_ok=True)
        # run() owns its output directory; use a relative path into the sibling.
        folder,status=run(41,2000,'../angle41/fluka_S')
        state.update(complete=True,phase='complete',current=None,seconds=time.time()-state['started_unix'])
    except BaseException as exc:
        state.update(phase='failed',error=repr(exc));raise
    finally:write(STATE,state)

if __name__=='__main__':main()
