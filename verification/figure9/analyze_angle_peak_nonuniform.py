"""Analyze center-clustered primary angle/energy controls without peak normalization."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from run_angle_peak_nonuniform import OUT,REFERENCE
from run_low_energy_stopping_audit import ROOT,write,digest
from analyze_angle_peak_mechanism import energy_moment
from analyze_water_dst import crossing
from analyze_water230_peak_refinement import write_csv


def nodes(n,alpha):
    t=np.linspace(-1,1,n+2)
    return t if alpha==0 else np.sinh(alpha*t)/np.sinh(alpha)


def main():
    assert json.loads((OUT/'status.json').read_text())['complete']
    assert json.loads((OUT/'kernel_validation/validation.json').read_text())['complete']
    folders=[ROOT/'water230_angle_peak_mechanism'/f'n{n}_full' for n in (11,21)]
    folders+=[REFERENCE/f'n{n}_full' for n in (41,61)]
    folders+=sorted(p.parent for p in OUT.glob('alpha*/n*/status.json'))
    rows=[];profiles=[];data={};hashes={};edges=np.linspace(1,260,501);h=np.diff(edges)
    for folder in folders:
        assert json.loads((folder/'status.json').read_text())['complete']
        manifest=json.loads((folder/'run_manifest.json').read_text());diag=manifest['diagnostic'];n=manifest['grid']['nmu'];alpha=diag.get('angle_mesh',{}).get('alpha',0.)
        label=f'N{n}, alpha={alpha:g}'+(' (no angle)' if 'no_angle' in folder.name else '')
        y=np.loadtxt(folder/'idd_output.txt');x,raw=y[:,0],y[:,1]
        b=np.fromfile(folder/'before_angle_moments.bin').reshape(2000,500,8);a=np.fromfile(folder/'after_angle_moments.bin').reshape(2000,500,8)
        loss=energy_moment(b,edges)-energy_moment(a,edges)
        m=np.memmap(folder/'primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8))
        grid=nodes(n,alpha);steps=np.diff(grid)
        row={'case':str(folder.relative_to(ROOT)),'label':label,'n':n,'alpha':alpha,'no_angle':'no_angle' in folder.name,
            'center_step':float(steps[n//2]),'max_step':float(max(steps)),'peak':float(max(raw)),
            'peak_depth_cm':float(x[np.argmax(raw)]),'fwhm_mm':float(10*(crossing(x,raw/max(raw),.5)-crossing(x,raw/max(raw),.5,False))),
            'plateau_mean':float(raw[(x>=.5)&(x<=6)].mean()),'angle_stage_energy_loss_MeV':float(sum(loss)),
            'angle_stage_current_loss':float(np.einsum('ng,g->',b[:,:,0]-a[:,:,0],h)),
            'seconds':json.loads((folder/'status.json').read_text())['seconds']}
        # Distinguish same-node reproduction and fresh grid comparisons in labels.
        if folder.parent.name=='alpha0':label+=' (uniform reproduction)';row['label']=label
        rows.append(row);data[label]=(x,raw,loss)
        for depth in (6.,30.,32.,32.56,33.2):
            z=m[int(round(depth/.02))-1];mass=float(h@z[:,0]);r2=float(h@z[:,4]);r4=float(h@z[:,6])
            profiles.append({'label':label,'depth_cm':depth,'mass':mass,'mean_r2':r2/mass,'radial_kurtosis':r4*mass/r2**2 if r2 else None})
        for name in ('run_manifest.json','idd_output.txt','primary_moments.bin'):hashes[str(folder/name)]=digest(folder/name)
    ref=data['N61, alpha=0'][1]
    for r in rows:
        y=data[r['label']][1];r['peak_difference_vs_uniform61_percent']=float(100*(max(y)/max(ref)-1))
        r['max_curve_difference_vs_uniform61_percent_peak']=float(100*max(abs(y-ref))/max(ref))
    comparisons=[]
    for a,b in [('N21, alpha=2','N41, alpha=2'),('N41, alpha=2','N61, alpha=2'),('N41, alpha=3','N61, alpha=3'),('N61, alpha=2','N61, alpha=3')]:
        ya=data[a][1];yb=data[b][1]
        comparisons.append({'reference':a,'comparison':b,'peak_change_percent':float(100*(max(yb)/max(ya)-1)),
            'max_curve_difference_percent_reference_peak':float(100*max(abs(yb-ya))/max(ya))})
    control=max(abs(data['N21, alpha=2 (no angle)'][1]-data['N61, alpha=2 (no angle)'][1]));assert control<1e-9
    noangle_ref=np.loadtxt(ROOT/'water230_angle_peak_mechanism/n41_full_no_angle/idd_output.txt')[:,1]
    control_reference=float(max(abs(data['N61, alpha=2 (no angle)'][1]-noangle_ref)));assert control_reference<1e-9
    meshrows=[]
    for n,alpha in sorted({(r['n'],r['alpha']) for r in rows}):
        grid=nodes(n,alpha)
        for k,u in enumerate(grid):
            meshrows.append({'n':n,'alpha':alpha,'node':k,'coordinate':float(u),
                'dual_width':float((grid[k+1]-grid[k-1])/2) if 0<k<n+1 else None})
    write_csv(OUT/'mesh_nodes.csv',meshrows)
    write_csv(OUT/'peak_metrics.csv',rows);write_csv(OUT/'angular_profiles.csv',profiles);write_csv(OUT/'comparisons.csv',comparisons)
    with PdfPages(OUT/'angle_peak_nonuniform.pdf') as pdf:
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for alpha in (0.,2.,3.):
            for n in (21,41,61):
                if n==21 and alpha==3.:continue
                grid=nodes(n,alpha);axs[0].plot(grid,np.full(len(grid),n+alpha*35),'|',ms=7,label=f'N={n}, a={alpha:g}')
            vals=[r for r in rows if r['alpha']==alpha and not r['no_angle'] and 'reproduction' not in r['label']]
            axs[1].plot([r['n'] for r in vals],[r['peak'] for r in vals],'o-',label=f'alpha={alpha:g}')
        axs[0].set(xlabel='Physical angle coordinate u',ylabel='Mesh',title='Same angular domain [-1,1]')
        axs[0].set_yticks([21,41,61,91,111,131,146,166],['N21 a0','N41 a0','N61 a0','N21 a2','N41 a2','N61 a2','N41 a3','N61 a3'])
        axs[1].set(xlabel='Nodes per angular axis N',ylabel='Raw primary peak',title='Center clustering improves angular resolution')
        axs[1].legend()
        for ax in axs:ax.grid(alpha=.2)
        pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        labels=['N21, alpha=0','N41, alpha=0','N61, alpha=0','N21, alpha=2','N41, alpha=2','N61, alpha=2','N41, alpha=3','N61, alpha=3']
        for label in labels:
            x,y,loss=data[label];axs[0].plot(x,y,label=label);axs[1].plot(x,100*(y-ref)/max(ref),label=label)
        axs[0].set(xlim=(32,33.2),xlabel='Depth (cm)',ylabel='Raw primary IDD',title='Bragg peak (no individual normalization)')
        axs[1].set(xlim=(29,35),xlabel='Depth (cm)',ylabel='Difference (% uniform N61 peak)',title='Uniform N61 is a comparison, not exact reference')
        for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=7)
        pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for label in labels:
            x,y,loss=data[label];axs[0].plot(x,np.cumsum(loss),label=label)
            z=[r for r in profiles if r['label']==label];axs[1].plot([r['depth_cm'] for r in z],[r['radial_kurtosis'] for r in z],'o-',label=label)
        axs[0].set(xlabel='Depth (cm)',ylabel='Cumulative angle-stage energy removal (MeV)')
        axs[1].set(xlabel='Depth (cm)',ylabel='<r4>/<r2>^2',title='Actual slowing trajectory, signed P1 moments')
        for ax in axs:ax.grid(alpha=.2);ax.legend(fontsize=7)
        pdf.savefig(fig);plt.close(fig)
        exact=json.loads((OUT/'exact_time_path_moments.json').read_text())
        fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
        for alpha in (0.,2.,3.):
            vals=[r for r in exact['rows'] if r['alpha']==alpha]
            for ax,key in zip(axs,('radial_kurtosis','excess_path_std_cm')):
                ax.plot([r['n'] for r in vals],[r[key] for r in vals],'o-',label=f'alpha={alpha:g}')
        axs[0].set(ylabel='<r4>/<r2>^2')
        axs[1].set(ylabel='Accumulated excess path std (cm)')
        for ax in axs:ax.set(xlabel='Nodes per axis N');ax.grid(alpha=.2);ax.legend()
        fig.suptitle('Independent exact-time angle experiment: fixed 230 MeV, 32 cm')
        pdf.savefig(fig);plt.close(fig)
    write(OUT/'summary.json',{'complete':True,'metrics':rows,'comparisons':comparisons,'no_angle_max_difference':float(control),'no_angle_vs_uniform_reference_max_difference':control_reference,'input_sha256':hashes,
        'scope':'Primary-only, no transverse transport; secondary and spatial transport are not adapted to nonuniform angles.',
        'reference_limitation':'Uniform61 is not a converged continuum reference; compare multiple mesh families.'})
    print(json.dumps({'metrics':rows,'comparisons':comparisons,'no_angle_max_difference':control},indent=2))

if __name__=='__main__':main()
