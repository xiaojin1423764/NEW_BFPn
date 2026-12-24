#!/usr/bin/env python3
"""Plot Water230 IDD and calculate errors with the original comparison conventions."""
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from report_water230_sigma_t_factorial import FIELDS, X, crossing, normalized, plt, reference, style
from run_water230_product_straggling import FACTORIAL, OUT, digest


def verified_curve(folder):
    status = json.loads((folder/'status.json').read_text())
    assert status['complete'] and status['steps']==2000
    for name, expected in status['output_sha256'].items():
        assert digest(folder/name)==expected
    curve=np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    np.testing.assert_allclose(curve['depth_cm'],X,atol=2e-11,rtol=0)
    return curve


def compare(angle, xref, fluka):
    folder=OUT/f'angle{angle}-ng500-steps2000'
    manifest=json.loads((folder/'run_manifest.json').read_text())
    control=Path(manifest['comparison'])
    assert digest(control/'run_manifest.json')==manifest['comparison_manifest_sha256']
    cases={'original_split':verified_curve(control),'product_sipg':verified_curve(folder)}
    for f in ('straggling_audit.csv','stopping_faces_audit.csv',
              'weak_source_energy_audit.csv','secondary_kernel_audit.csv'):
        assert digest(folder/f)==digest(control/f)
    f='sigma101_coefficients.csv'
    assert digest(folder/f)==digest(FACTORIAL/'angle21/t_only'/f)
    rows=[]; peaks=[]
    for field in FIELDS:
        fy=fluka[field]
        ref_norm=100*np.interp(X,xref,normalized(fy))
        xmin=min(6.,crossing(xref,normalized(fy),.5,distal=False))
        masks={'global':np.ones_like(X,dtype=bool),'plateau':(X>0)&(X<xmin)&(ref_norm>10)}
        for name,y in [('FLUKA',fy),*((k,v[field]) for k,v in cases.items())]:
            x=xref if name=='FLUKA' else X
            peaks.append(dict(angle=angle,component=field,case=name,peak=float(y.max()),depth_cm=float(x[y.argmax()])))
        old=cases['original_split'][field]
        for name,curve in cases.items():
            y=curve[field]
            refs={'FLUKA':(np.interp(X,xref,fy),ref_norm)}
            if name=='product_sipg':
                refs['original_split']=old,100*normalized(old)
            for target,(absolute,percent) in refs.items():
                for unit,diff in [('absolute',y-absolute),('peak_normalized_pp',100*normalized(y)-percent)]:
                    for region,mask in masks.items():
                        d=diff[mask]
                        rows.append(dict(angle=angle,component=field,case=name,target=target,unit=unit,region=region,
                                         MAE=float(np.mean(abs(d))),RMSE=float(np.sqrt(np.mean(d*d)))))
    return cases,rows,peaks


def plot(angle,cases,xref,fluka):
    fig,axes=plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
    fig.suptitle(f'Water230 · {angle} × {angle}：固定新 T，只改变能量扩散离散')
    styles={'original_split':('原实现：分开计算两项','#727888'),
            'product_sipg':('试验：从 Tψ 构造通量','#027d86')}
    for axrow,relative in zip(axes,(False,True)):
        for ax,(field,label) in zip(axrow,FIELDS.items()):
            def scale(y):
                return 100*normalized(y) if relative else y
            ax.plot(xref,scale(fluka[field]),'k--',lw=1,label='FLUKA')
            for case,curves in cases.items():
                caption,color=styles[case]
                ax.plot(X,scale(curves[field]),color=color,lw=1.3,label=caption)
            ax.set(xlim=(0,40),xlabel='深度 (cm)',ylabel='峰归一 IDD (%)' if relative else 'MeV/cm/入射质子',title=label)
            ax.grid(alpha=.2)
            ax.legend(loc='upper left',fontsize=8)
            if not relative:
                inset=ax.inset_axes([.20,.23,.43,.34])
                inset.plot(xref,fluka[field],'k--',lw=.9)
                for case,curves in cases.items():
                    inset.plot(X,curves[field],color=styles[case][1],lw=1)
                inset.set_xlim(31.8,33.7)
                inset.set_ylim(0,1.03*max(np.max(curves[field]) for curves in cases.values()))
                inset.tick_params(labelsize=7)
                inset.grid(alpha=.2)
    with PdfPages(OUT/f'idd_angle{angle}.pdf', metadata={'Title':'Water230 IDD: product diffusion vs split diffusion'}) as pdf:
        pdf.savefig(fig)
        plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
        fig.suptitle(f'Water230 · {angle} × {angle}：两种能量离散的逐点差（试验减原实现）')
        for row,(field,label) in zip(axes,FIELDS.items()):
            diff=cases['product_sipg'][field]-cases['original_split'][field]
            peak=X[np.argmax(cases['original_split'][field])]
            for ax,(low,high,title) in zip(row,((0,40,'全程'),(peak-.7,peak+.7,'峰区'))):
                ax.plot(X,diff,color='#027d86',lw=1.2)
                ax.axhline(0,color='.45',lw=.75)
                if low>0:
                    ax.axvline(peak,color='.5',lw=.75,ls='--',label='原实现峰位')
                    ax.legend(loc='best',fontsize=8)
                    mask=(X>=low)&(X<=high)
                    bound=1.08*np.max(abs(diff[mask]))
                    if bound>0:
                        ax.set_ylim(-bound,bound)
                ax.set(xlim=(low,high),title=f'{label} · {title}',xlabel='深度 (cm)',ylabel='差值 (MeV/cm/入射质子)')
                ax.grid(alpha=.2)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    style()
    xref,fluka,_=reference()
    rows,peaks=[],[]
    for angle in (11,21):
        if not (OUT/f'angle{angle}-ng500-steps2000'/'status.json').is_file():
            continue
        cases,errors,values=compare(angle,xref,fluka)
        rows.extend(errors)
        peaks.extend(values)
        plot(angle,cases,xref,fluka)
    if not rows:
        raise SystemExit('No complete runs')
    for name,data in [('metrics',rows),('peaks',peaks)]:
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


if __name__=='__main__':
    main()
