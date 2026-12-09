"""Check angular density transfer with physical areas and uniform regression."""
import json
import numpy as np
from run_nonuniform_full_model import OUT
from run_angle_peak_resolution import OUT as ANGLE_REFERENCE
from run_low_energy_stopping_audit import ROOT,write,digest


def validate(folder,n):
    ptr=np.fromfile(folder/'angle_source_ptr.bin',dtype=np.int32).reshape(500,n*n+1)
    idx=np.fromfile(folder/'angle_source_idx.bin',dtype=np.int32)
    values=np.fromfile(folder/'angle_source_values.bin')
    area=np.fromfile(folder/'angle_area_ratio.bin');omega=np.fromfile(folder/'angle_physical_nodes.bin').reshape(n*n,2)
    assert len(idx)==len(values) and np.isfinite(values).all() and min(values)>=0
    maxclosure=0.;minp=1.;maxdrift=0.;maxraw=0.
    for g in range(499):
        lo,hi=ptr[g,0],ptr[g,-1]
        if hi==lo:continue
        ins=idx[lo:hi];outs=np.repeat(np.arange(n*n),np.diff(ptr[g]))
        coeff=values[lo:hi];prob=coeff*area[outs]/area[ins]
        sums=np.bincount(ins,weights=prob,minlength=n*n)
        maxclosure=max(maxclosure,float(max(abs(sums-1))));minp=min(minp,float(min(prob)))
        # Arbitrary signed input verifies density conversion conservation, independently
        # of the probability-only audit and energy/source-specific q factors.
        x=np.sin(np.arange(n*n)*.131)+2.
        y=np.bincount(outs,weights=coeff*x[ins],minlength=n*n)
        maxraw=max(maxraw,float(abs(area@y-area@x)/max(abs(area@x),1e-30)))
    assert maxclosure<1e-11 and maxraw<1e-11
    nodes=omega[:n,0]
    np.testing.assert_allclose(omega[:,0],np.tile(nodes,n),atol=1e-14)
    np.testing.assert_allclose(omega[:,1],np.repeat(nodes,n),atol=1e-14)
    return {'n':n,'max_probability_row_error':maxclosure,'max_area_weighted_density_conservation_error':maxraw,'min_probability':minp,
        'nnz':len(values),'physical_center_step':float(nodes[n//2+1]-nodes[n//2]),
        'payload_sha256':{p.name:digest(p) for p in folder.glob('angle_*.bin')}}


def main():
    rows=[validate(OUT/'n11_alpha0_smoke',11),validate(OUT/'n41_alpha3_smoke',41)]
    # Full coupled first ten steps must reproduce uniform baseline after memory reuse.
    old=ROOT/'water230_depth_energy_order_angle11/discrete_energy_ledger/fixed_nx2000'
    a=np.genfromtxt(old/'dose_components_audit.csv',delimiter=',',names=True)
    b=np.genfromtxt(OUT/'n11_alpha0_smoke/dose_components_audit.csv',delimiter=',',names=True)
    checks={k:float(max(abs(a[k][:10]-b[k]))) for k in a.dtype.names if k in b.dtype.names}
    assert max(checks.values())<1e-9,checks
    write(OUT/'source_validation.json',{'complete':True,'cases':rows,'uniform_full_model_first10_max_errors':checks})
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
