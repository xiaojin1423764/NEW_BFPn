"""Audit angular model provenance and measured nuclear elastic correlations."""
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_primary_elastic_controls import OUT,BASE,EVENT
from run_low_energy_stopping_audit import write,digest,ROOT

def coulomb(E):
    b=E*(E+2*938.3)/(E+938.3)**2;v=2.998e8*np.sqrt(b);p=1.673e-27*v/np.sqrt(1-b);total=0.
    for Z,A,w in [(1,1,.1111),(8,16,.8889)]:
        mu=1.673e-27*A/(1+A);screen=max(Z**(2/3)*((1/137)*9.10956e-31*2.998e8/p)**2,1e-10)
        length=Z*(1.6e-19)**2/(4*np.pi*8.8541878128e-12*mu*v*v)
        total+=w*6.02214076e23/A*2*np.pi*length**2*(np.log((1+screen)/screen)-1/(1+screen))*1e4
    return total

def main():
    folder=OUT/'angular_audit';folder.mkdir(exist_ok=True)
    raw=OUT/'fluka_continuation/continuation001_ELASTIC_CONTINUATION.csv'
    a=np.genfromtxt(raw,delimiter=',',names=True)
    t=np.genfromtxt(OUT/'fluka_continuation/continuation001_PRIMARY_REMOVAL.csv',delimiter=',',names=True)
    rows=[];h=.518
    for start in range(0,500,20):
        lo=1+start*h;hi=lo+20*h;b=a[(a['incoming_MeV']>=lo)&(a['incoming_MeV']<hi)]
        if len(b)<100:continue
        theta=np.deg2rad(b['theta_deg']);loss=b['incoming_MeV']-b['outgoing_MeV'];ratio=b['outgoing_MeV']/b['incoming_MeV']
        # Exact uniform-azimuth on-axis square acceptance: max(|u|,|v|)<=1.
        radius=np.tan(theta);accept=np.zeros(len(b));small=(theta<=np.pi/4);mid=(theta>np.pi/4)&(theta<np.arctan(np.sqrt(2)))
        accept[small]=1;accept[mid]=1-4/np.pi*np.arccos(1/radius[mid])
        rate=len(b)/t['track_length_cm'][start:start+20].sum();sig=coulomb((lo+hi)/2)
        rows.append({'Elo':lo,'Ehi':hi,'events':len(b),'rate_cm_inv':rate,
          'mean_theta_deg':float(b['theta_deg'].mean()),'mean_loss_MeV':float(loss.mean()),
          'corr_loss_theta':float(np.corrcoef(loss,theta)[0,1]),'corr_ratio_costheta':float(np.corrcoef(ratio,np.cos(theta))[0,1]),
          'mean_one_minus_cos':float(np.mean(1-np.cos(theta))),
          'nuclear_transport_rate_cm_inv':float(rate*np.mean(1-np.cos(theta))),
          'coulomb_sigma_tr_cm2_g':float(sig),'nuclear_transport_over_coulomb':float(rate*np.mean(1-np.cos(theta))/sig),
          'fraction_theta_gt45':float(np.mean(theta>np.pi/4)),
          'fraction_backward':float(np.mean(theta>=np.pi/2)),
          'on_axis_square_escape_probability':float(1-accept.mean()),
          'on_axis_square_escape_rate_cm_inv':float(rate*(1-accept.mean())),
          'mean_loss_times_one_minus_cos':float(np.mean(loss*(1-np.cos(theta)))),
          'independent_product_loss_times_one_minus_cos':float(loss.mean()*np.mean(1-np.cos(theta)))})
    with (folder/'event_angle_energy.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    crossing=ROOT/'consistent_source_primary_audit/fluka_primary/n200000_seed1230039/water_crossing001_PRIMARY_CROSSINGS.csv'
    c=np.genfromtxt(crossing,delimiter=',',names=True);_,idx=np.unique(np.column_stack((c['history'],c['plane'])),axis=0,return_index=True);c=c[np.sort(idx)]
    states=[]
    for label,p in [('baseline',BASE),('event_sigma_only',EVENT),('event_sigma_jump64',OUT/'event_sigma_jump64')]:
        m=np.memmap(p/'primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8))
        for depth in np.unique(c['depth_cm']):
            b=c[(c['depth_cm']==depth)&(c['energy_MeV']>=1)];cos=b['cos_depth'];mom=m[round(depth/.02)-1].sum(axis=0)
            states.append({'case':label,'depth_cm':float(depth),'solver_mean_r2':float(mom[4]/mom[0]),
              'FLUKA_full_mean_r2':float(np.mean(1/cos**2-1)),
              'FLUKA_r2_core45_contribution':float(np.mean(np.where(cos>=1/np.sqrt(2),1/cos**2-1,0))),
              'FLUKA_path_excess_core45_contribution':float(np.mean(np.where(cos>=1/np.sqrt(2),1/cos-1,0))),
              'solver_mean_pathfactor':float(mom[2]/mom[0]),'FLUKA_full_mean_pathfactor':float(np.mean(1/cos)),
              'FLUKA_fraction_theta_gt45':float(np.mean(cos<1/np.sqrt(2))),
              'FLUKA_fraction_certainly_outside_square':float(np.mean(cos<1/np.sqrt(3))),
              'FLUKA_count':len(b)})
    with (folder/'crossing_angle_moments.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(states[0]));w.writeheader();w.writerows(states)
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained');x=[(r['Elo']+r['Ehi'])/2 for r in rows]
    axes[0,0].plot(x,[r['coulomb_sigma_tr_cm2_g'] for r in rows],label='Coulomb sigma_tr at rho=1')
    axes[0,0].plot(x,[r['nuclear_transport_rate_cm_inv'] for r in rows],label='Nuclear lambda <1-cos theta>');axes[0,0].set(yscale='log',ylabel='1/cm',title='Distinct transport contributions')
    axes[0,1].plot(x,[r['corr_loss_theta'] for r in rows],label='corr(loss,theta)');axes[0,1].set(title='Measured energy-angle dependence',ylabel='Correlation')
    axes[1,0].plot(x,[r['on_axis_square_escape_probability'] for r in rows],label='On-axis square escape');axes[1,0].set(ylabel='Probability / event',title='Geometric diagnostic, not physical removal')
    for label in ['baseline','event_sigma_only','event_sigma_jump64']:
        b=[r for r in states if r['case']==label];axes[1,1].plot([r['depth_cm'] for r in b],[r['solver_mean_pathfactor'] for r in b],'.-',label=label)
    b=[r for r in states if r['case']=='baseline'];axes[1,1].plot([r['depth_cm'] for r in b],[r['FLUKA_full_mean_pathfactor'] for r in b],'k--',label='FLUKA full forward crossing')
    axes[1,1].set(title='Conditional path factor (different angular supports)',ylabel='<1/cos(theta)>')
    for i,ax in enumerate(axes.flat):ax.set_xlabel('Incoming energy (MeV)' if i<3 else 'Depth (cm)');ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.savefig(folder/'angular_audit.pdf');plt.close(fig)
    write(folder/'summary.json',{'complete':True,'rows':rows,'crossing_moments':states,'event_csv_sha256':digest(raw),
       'provenance':'computeTransportCrossSection: screened Rutherford from Z,A,mass fractions; no ICODE100 or measured nuclear angular table. straggling_at_energy: electron-collision formula. data_cross.txt controls secondary P2, not primary Coulomb sigma_tr.',
       'limits':'Nuclear transport first angular harmonic compared with Coulomb sigma_tr; not a justified coefficient replacement. Event angles are relative to incoming direction. Square escape assumes on-axis incidence/uniform azimuth, not actual transported loss. FLUKA crossing angles have full forward support while PCG has finite square; conditional moments are not identical-domain tests. Nuclear/Coulomb interference and Coulomb large-angle overlap cannot be excluded solely by this source audit.'})
    print(json.dumps({'selected_bins':[r for r in rows if (r['Elo']<30 or 100<r['Elo']<115 or 218<r['Elo']<230)],'crossing_selected':[r for r in states if r['depth_cm'] in (6.,20.,32.56)]},indent=2))
if __name__=='__main__':main()
