"""Compare angle resolution, domain truncation and angular time-step controls."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from run_low_energy_stopping_audit import ROOT,digest,write
from run_angle_peak_resolution import OUT
from analyze_angle_peak_mechanism import energy_moment
from analyze_water230_peak_refinement import write_csv
from analyze_water_dst import crossing


def main():
    assert json.loads((OUT/'status.json').read_text())['complete']
    folders=[ROOT/'water230_angle_peak_mechanism'/f'n{n}_full' for n in (11,21)]
    folders+=sorted(p.parent for p in OUT.glob('n*/status.json'))
    edges=np.linspace(1,260,501);h=np.diff(edges)
    rows=[];profiles=[];data={};hashes={str(OUT/'source/src/angle_diffusion.cu'):digest(OUT/'source/src/angle_diffusion.cu'),str(OUT/'extended_pcg.patch'):digest(OUT/'extended_pcg.patch')}
    for folder in folders:
        assert json.loads((folder/'status.json').read_text())['complete']
        manifest=json.loads((folder/'run_manifest.json').read_text());d=manifest['diagnostic']
        n=manifest['grid']['nmu'];length=d.get('angle_domain_length',2.)
        y=np.loadtxt(folder/'idd_output.txt');x,raw=y[:,0],y[:,1]
        before=np.fromfile(folder/'before_angle_moments.bin').reshape(2000,500,8)
        after=np.fromfile(folder/'after_angle_moments.bin').reshape(2000,500,8)
        # Stage differences telescope over successive angle steps. No depth factor.
        lossE=energy_moment(before,edges)-energy_moment(after,edges)
        lossN=np.einsum('ng,g->n',before[:,:,0]-after[:,:,0],h)
        row={'case':folder.name,'n':n,'length':length,'h':length/(n+1),'substeps':d['angle_substeps'],
            'peak':float(max(raw)),'peak_depth_cm':float(x[np.argmax(raw)]),
            'fwhm_mm':float(10*(crossing(x,raw/max(raw),.5)-crossing(x,raw/max(raw),.5,False))),
            'plateau_mean':float(raw[(x>=.5)&(x<=6)].mean()),
            'angle_stage_energy_loss_MeV':float(sum(lossE)),
            'angle_stage_current_loss':float(sum(lossN)),
            'angle_stage_energy_loss_before30_MeV':float(sum(lossE[x<=30])),
            'angle_stage_energy_loss_before34_MeV':float(sum(lossE[x<=34]))}
        moments=np.memmap(folder/'primary_moments.bin',dtype=np.float64,mode='r',shape=(2000,500,8))
        for depth in (6.,30.,32.,32.56,33.2):
            m=moments[int(round(depth/.02))-1]
            mass=float(h@m[:,0]);r2=float(h@m[:,4]);r4=float(h@m[:,6])
            profiles.append({'case':folder.name,'depth_cm':depth,'current_mass':mass,
                'mean_r2':r2/mass,'radial_kurtosis':r4*mass/r2**2})
        rows.append(row);data[folder.name]=(x,raw,lossE)
        for name in ('idd_output.txt','run_manifest.json','before_angle_moments.bin','after_angle_moments.bin'):
            hashes[str(folder/name)]=digest(folder/name)
    pairs=[('n41_full','n61_full'),('n61_full','n41_full_L1.35483871'),
           ('n41_full_L1','n61_full_L1'),('n41_full_L0.5','n61_full_L1'),
           ('n61_full','n61_full_sub2'),('n41_full_L0.5','n41_full_sub2_L0.5')]
    comparisons=[];lookup={r['case']:r for r in rows}
    for a,b in pairs:
        ya=data[a][1];yb=data[b][1]
        comparisons.append({'reference':a,'comparison':b,
            'peak_change_percent':100*(max(yb)/max(ya)-1),
            'max_curve_difference_percent_reference_peak':float(100*max(abs(yb-ya))/max(ya)),
            'energy_loss_change_MeV':lookup[b]['angle_stage_energy_loss_MeV']-lookup[a]['angle_stage_energy_loss_MeV']})
    write_csv(OUT/'angular_profiles.csv',profiles);write_csv(OUT/'peak_metrics.csv',rows);write_csv(OUT/'pair_comparisons.csv',comparisons)
    with PdfPages(OUT/'angle_peak_resolution.pdf') as pdf:
        fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for r in rows:
            if r['substeps']!=1:continue
            x,y,_=data[r['case']]
            axs[0].plot(x,y,label=f"N={r['n']}, L={r['length']:.4g}")
            axs[1].scatter(r['h'],r['peak'])
            offsets={'n11_full':(-35,8),'n21_full':(6,-12),'n21_full_L0.5':(5,5),
                'n41_full':(8,-8),'n41_full_L0.5':(-3,8),'n41_full_L1':(-35,-20),
                'n41_full_L1.35483871':(10,-32),'n61_full':(8,20),'n61_full_L1':(-8,8)}
            axs[1].annotate(f"{r['n']}, {r['length']:.3g}",(r['h'],r['peak']),fontsize=8,
                xytext=offsets[r['case']],textcoords='offset points',arrowprops={'arrowstyle':'-','lw':.5})
        axs[0].set(xlim=(31,34),xlabel='Depth (cm)',ylabel='Raw primary IDD',title='Peak: angular resolution and domain')
        axs[0].legend(fontsize=8)
        axs[1].set(xlabel='Angular step h=L/(N+1)',ylabel='Peak IDD',ylim=(17.95,19.55),title='Labels: N, domain length L')
        for ax in axs:ax.grid(alpha=.25)
        pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for r in rows:
            if r['substeps']!=1:continue
            x,_,loss=data[r['case']]
            axs[0].plot(x,np.cumsum(loss),label=f"N={r['n']}, L={r['length']:.4g}")
        axs[0].set(xlabel='Depth (cm)',ylabel='Cumulative angle-stage energy removal (MeV)',xlim=(0,40))
        axs[0].legend(fontsize=8)
        for a,b in pairs:
            x,ya,_=data[a];yb=data[b][1]
            axs[1].plot(x,100*(yb-ya)/max(ya),label=f'{b} - {a}')
        axs[1].set(xlabel='Depth (cm)',ylabel='Curve difference (% reference peak)',xlim=(29,35))
        axs[1].legend(fontsize=6)
        for ax in axs:ax.grid(alpha=.25)
        pdf.savefig(fig);plt.close(fig)
    write(OUT/'summary.json',{'complete':True,'metrics':rows,'comparisons':comparisons,'input_sha256':hashes,'kernel_validation':{str(n):json.loads((OUT/('kernel_validation' if n==61 else f'kernel_validation_n{n}')/'validation.json').read_text()) for n in (21,61)},
        'limitations':['Primary only, no transverse transport; not full Figure9 or FLUKA validation.',
            'Angle-stage current/energy change measures signed numerical removal at angular boundaries, including numerical residual.',
            'Endpoint IDD integral is not an exact discrete energy ledger.']})
    print(json.dumps({'metrics':rows,'comparisons':comparisons},indent=2))

if __name__=='__main__':main()
