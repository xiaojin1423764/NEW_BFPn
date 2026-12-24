#!/usr/bin/env python3
"""Audit that the two elastic controls use exactly the same P1 energy marginal."""
import argparse
import json
from pathlib import Path

import numpy as np

from build_water230_joint_elastic import EDGES, GROUP, paired_samples, sha


def read_kernel(folder):
    data=folder/'kernel.bin'
    meta=json.loads((folder/'kernel_manifest.json').read_text())
    assert sha(data)==meta['kernel_sha256']
    with data.open('rb') as f:
        magic,ng,n,ns,nb,na,ne=np.fromfile(f,'<i4',7)
        assert magic==713302 and n==meta['n'] and ns==meta['strata']
        rates=np.fromfile(f,'<f8',ng)
        f.seek(4*(ns*nb*n*n+1)+12*na,1)
        offsets=np.fromfile(f,'<i4',ns*ng+1)
        source=np.fromfile(f,'<i4',ne)
        coefficients=np.fromfile(f,'<f8',4*ne).reshape(ne,4)
    rows=np.repeat(np.arange(ns*ng),np.diff(offsets))%ng
    energy=np.zeros((ng,ng,4))
    np.add.at(energy,(rows,source),coefficients)
    return meta,rates,energy


def direct_at_axis(c):
    """Analytic azimuth integration; no node interpolation or angular quadrature."""
    backward=c<=0
    r=np.sqrt(np.maximum(0,1-c*c))/np.maximum(c,1e-20)
    p=np.zeros_like(r)
    upper=r>=np.sqrt(2)
    mid=(r>1)&~upper
    p[upper]=1
    p[mid]=(4/np.pi)*np.arccos(1/r[mid])
    return np.mean(backward),np.mean(np.where(backward,0.,p))


def audit(work):
    pairs,_,_,_,_=paired_samples()
    ib=np.digitize(pairs[:,0],EDGES[::GROUP])-1
    result={}
    for n in (11,21):
        folder=work/'input'
        e,re,ae=read_kernel(folder/f'angle{n}-energy-marginal')
        trials=[('default',folder/f'angle{n}-joint')]
        if (folder/f'angle{n}-joint-dense'/'kernel_manifest.json').exists():
            trials.append(('dense',folder/f'angle{n}-joint-dense'))
        reports={}
        for label,path in trials:
            j,rj,aj=read_kernel(path)
            assert e['input_sha256']==j['input_sha256']
            np.testing.assert_array_equal(re,rj)
            np.testing.assert_allclose(ae,aj,atol=4e-16,rtol=2e-13)
            report=dict(energy_marginal_max_abs=float(np.max(abs(ae-aj))), bins=[])
            for b,m in enumerate(j['measurement_bins']):
                if not m['events']:
                    continue
                back,out=direct_at_axis(pairs[ib==b,2])
                report['bins'].append(dict(Elo=m['Elo'],Ehi=m['Ehi'],event_count=m['events'],
                    exact_axis_backwards=back,exact_axis_outside=out,
                    numerical_axis_backwards=m['axis_backwards'], numerical_axis_angular_loss=m['axis_angular_loss'],
                    mixed_moment_relative_error=(m['represented_mixed']/m['observed_mixed']-1)))
            reports[label]=report
        result[n]=reports
    (work/'analysis'/'kernel_resolution_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for n,v in result.items():
        for variant,m in v.items():
            print(n,variant,'maximum energy coefficient difference',m['energy_marginal_max_abs'])
            b=min(m['bins'],key=lambda k:abs((k['Elo']+k['Ehi'])/2-230.))
            print('  230 MeV interval:',b)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    audit(p.parse_args().work.resolve())
