"""Independent CPU sparse-direct check of optimized GPU Q1/CN PCG."""
from pathlib import Path
import json
import re
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve

BASE=Path(__file__).resolve().parent/'eq112_113_weak_reference_secondary/water230_pcg_psi_order/kernel_validation'

def main():
    sigma=np.fromfile(BASE/'sigma.bin')
    report={}
    for n in (11,21,41):
        m=n*n
        x=np.fromfile(BASE/f'input{n}.bin').reshape(500,8,m)
        y=np.fromfile(BASE/f'output{n}.bin').reshape(500,8,m)
        assert np.isfinite(y).all()
        stencil=np.fromfile(BASE/f'stencil{n}.bin').reshape(m,9)
        q=np.fromfile(BASE/f'sqrtq{n}.bin');weight=np.fromfile(BASE/f'weight{n}.bin')
        row=[];col=[];val=[]
        for a in range(m):
            j,i=divmod(a,n)
            for dj in (-1,0,1):
                for di in (-1,0,1):
                    if 0<=j+dj<n and 0<=i+di<n:
                        row.append(a);col.append(a+dj*n+di);val.append(stencil[a,(dj+1)*3+di+1])
        d=coo_matrix((val,(row,col)),shape=(m,m)).tocsc()
        assert np.max(abs((d-d.T).data),initial=0)<1e-11
        maxres=0.;maxerror=0.
        for g in (0,1,10,50,100,191,300,442,499):
            k=.005*sigma[g]
            a=diags(weight)-k*d
            b=(diags(weight)+k*d)@(x[g]*q).T
            numerical=(y[g]*q).T
            reference=spsolve(a,b)
            np.testing.assert_allclose(numerical,reference,rtol=2e-8,atol=3e-10)
            norms=np.linalg.norm(b,axis=0)
            rel=np.linalg.norm(b-a@numerical,axis=0)/np.maximum(norms,1e-30)
            # The legacy solver's absolute residual floor applies to tiny tails.
            active=norms>1e-7
            maxres=max(maxres,float(np.max(rel[active],initial=0)))
            maxerror=max(maxerror,float(np.max(abs(numerical-reference))))
        assert maxres<1e-9
        report[str(n)]={'independent_sparse_direct_max_absolute_error':maxerror,
            'independent_true_relative_residual':maxres,'checked_energy_groups':[0,1,10,50,100,191,300,442,499]}
    log=(BASE/'benchmark.log').read_text()
    audits=[dict(t.split('=',1) for t in line.split() if '=' in t) for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
    for a in audits:
        assert int(a['significant_breakdown'])==0 and int(a['significant_maxiter'])==0 and int(a['over_1e-9'])==0
        assert float(a['max_true_rel'])<1e-9
    report['gpu_audits']=audits
    report['complete']=True
    (BASE/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
