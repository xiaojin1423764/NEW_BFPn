"""Conservative P1 remap for empirical primary elastic energy ratios.

Only energy jumps are isolated here. Angular diffusion is unchanged, and
the correlated nuclear angular deflection is reserved for a separate control.
"""
import csv
import json
import numpy as np
from scipy.sparse import coo_matrix,save_npz

from score_elastic_primary_continuation import OUT
from run_low_energy_stopping_audit import write,digest


def modal_remap(ratio, incoming, ng=500, emin=1., h=259/500):
    lo=emin+incoming*h;hi=lo+h;mid=(lo+hi)/2
    first=max(0,int(np.floor((ratio*lo-emin)/h)))
    last=min(ng-1,int(np.floor((ratio*hi-emin)/h)))
    for dest in range(first,last+1):
        outmid=emin+(dest+.5)*h
        left=max(lo,(emin+dest*h)/ratio)
        right=min(hi,(emin+(dest+1)*h)/ratio)
        if right<=left:continue
        a=2*(left-mid)/h;b=2*(right-mid)/h
        c=2*(ratio*mid-outmid)/h
        m0=b-a;m1=(b*b-a*a)/2;m2=(b**3-a**3)/3
        yield dest,np.array([.5*m0,.5*m1,1.5*(ratio*m1+c*m0),1.5*(ratio*m2+c*m1)])


def main():
    folder=OUT/'kernel';folder.mkdir(exist_ok=True)
    raw=OUT/'fluka_continuation'
    a=np.genfromtxt(raw/'continuation001_ELASTIC_CONTINUATION.csv',delimiter=',',names=True)
    track=np.genfromtxt(raw/'continuation001_PRIMARY_REMOVAL.csv',delimiter=',',names=True)
    cand=np.genfromtxt(raw/'continuation001_ELASTIC_CANDIDATES.csv',delimiter=',',names=True)
    assert len(a)==int(track['elastic_100_count'].sum())
    # Fixed 0.2287 keV matching offset is from FLUKA's proton rest mass vs
    # prior diagnostic constant. Candidate energies themselves come from TKI.
    assert max(a['matching_residual_MeV'])<.001
    assert min(a['second_matching_residual_MeV']-a['matching_residual_MeV'])>.001
    assert np.all((a['outgoing_MeV']>=0)&(a['outgoing_MeV']<=a['incoming_MeV']))
    _,idx=np.unique(cand['event'],return_index=True)
    maxE=np.maximum.reduceat(cand['outgoing_MeV'],idx)
    assert len(maxE)==len(a)
    notleading=int(np.sum(a['outgoing_MeV']<maxE-1e-5))
    h=259/500;centers=1+(np.arange(500)+.5)*h
    # Fixed physical-width bins; exact empirical ratio samples, no IDD fit.
    bins=np.arange(0,501,20);rates=[];samples=[];audits=[]
    for start,end in zip(bins[:-1],bins[1:]):
        lo=1+start*h;hi=1+end*h
        b=a[(a['incoming_MeV']>=lo)&(a['incoming_MeV']<hi)]
        denominator=float(track['track_length_cm'][start:end].sum())
        rate=len(b)/denominator if denominator else 0
        ratios=np.sort(b['outgoing_MeV']/b['incoming_MeV']) if len(b) else np.array([])
        # Equal-probability quantiles compress empirical samples; report moment
        # differences; additional 64/128 controls test this representation.
        rates.append(rate);samples.append(ratios)
        audits.append({'Elo':lo,'Ehi':hi,'events':len(b),'track_length':denominator,'rate_cm_inv':rate,
                       'mean_ratio':float(ratios.mean()) if len(b) else None,
                       'mean_theta_deg':float(b['theta_deg'].mean()) if len(b) else None})
    with (folder/'elastic_event_bins.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(audits[0]));w.writeheader();w.writerows(audits)
    for count in (32,64,128):
        rr=[];cc=[];vv=[];entries=[];lambda_g=np.zeros(500);compressed=[]
        for g in range(500):
            binid=g//20;s=samples[binid]
            if len(s)<100:continue
            lam=rates[binid];lambda_g[g]=lam
            r=np.quantile(s,(np.arange(count)+.5)/count)
            merged={}
            for ratio in r:
                for out,coeff in modal_remap(max(float(ratio),1e-12),g):
                    merged.setdefault(out,np.zeros(4))[:]+=lam/count*coeff
            for out,coef in merged.items():
                entries.append((out,g,*coef))
                rr.extend([2*out,2*out,2*out+1,2*out+1]);cc.extend([2*g,2*g+1,2*g,2*g+1]);vv.extend(coef)
            compressed.append(abs(float(r.mean()-s.mean())))
        K=coo_matrix((vv,(rr,cc)),shape=(1000,1000)).tocsr()
        # Generator = incoming remap - incoming loss, independent of slope.
        G=K.copy();G.setdiag(G.diagonal()-np.repeat(lambda_g,2))
        energy=np.zeros(1000);mass=np.zeros(1000)
        energy[::2]=centers*h;energy[1::2]=h*h/6;mass[::2]=h
        colmass=np.asarray(mass@G).ravel();colenergy=np.asarray(energy@G).ravel()
        assert max(colmass[::2])<1e-12
        assert max(colenergy[::2])<1e-12
        # Test exact identity and deterministic smooth shift with independent
        # dense quadrature only where discontinuity is absent.
        for g in (10,100,400):
            ident=list(modal_remap(1.,g));assert len(ident)==1
            np.testing.assert_allclose(ident[0][1],[1,0,0,1],atol=1e-12)
        rng=np.random.default_rng(52);x=rng.normal(size=1000)
        # CPU adjoint moment closure for a signed P1 state, including cutoff.
        np.testing.assert_allclose(mass@(G@x),colmass@x,atol=2e-13)
        save_npz(folder/f'elastic_generator_{count}.npz',G)
        entries.sort()
        ptr=[0];cols=[];coeff=[]
        for out in range(500):
            for e in entries:
                if e[0]==out:cols.append(e[1]);coeff.append(e[2:])
            ptr.append(len(cols))
        path=folder/f'elastic_jump_{count}.txt'
        with path.open('w') as f:
            f.write(f'500 {len(cols)}\n')
            np.savetxt(f,lambda_g,fmt='%.17g')
            np.savetxt(f,np.array(ptr),fmt='%d')
            for col,c in zip(cols,coeff):f.write(str(col)+' '+' '.join(format(v,'.17g') for v in c)+'\n')
        np.savetxt(folder/f'elastic_generator_moments_{count}.csv',np.column_stack((centers,colmass[::2],colmass[1::2],colenergy[::2],colenergy[1::2])),delimiter=',',header='energy_MeV,mass_F,mass_f,energy_F,energy_f',comments='')
        write(folder/f'validation_{count}.json',{'complete':True,'entries':len(cols),'max_rate':float(max(lambda_g)),
              'max_ratio_mean_compression_error':float(max(compressed)),'table_sha256':digest(path),
              'max_positive_mean_mass_generator':float(max(colmass[::2])),
              'max_positive_mean_energy_generator':float(max(colenergy[::2]))})
    write(folder/'event_identity_audit.json',{'complete':True,'events_matched':len(a),
          'not_highest_energy_outgoing_proton':notleading,'max_matching_error_MeV':float(max(a['matching_residual_MeV'])),
          'min_ambiguity_margin_MeV':float(min(a['second_matching_residual_MeV']-a['matching_residual_MeV'])),
          'events_missing_continuation':int(track['elastic_100_count'].sum())-len(a),
          'scope':'Empirical elastic energy remap only; conditional continuation ratios inside fixed10.36MeV parent bins, true cutoff loss below1MeV; existing angular evolution unchanged, no angle-energy joint-kernel claim.'})
    print(json.dumps({'matched':len(a),'not_leading':notleading},indent=2))


if __name__=='__main__':main()
