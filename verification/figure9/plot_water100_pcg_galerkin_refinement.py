"""Overlay full-metric water100 PCG/Galerkin at both angular resolutions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyze_full_metric_cases import BASE, REFERENCE, load
from analyze_water_dst import normalized


def main():
    out = BASE.with_name('full_metric_four_cases_angle21')/'water100_analysis'
    curves = {(m,n):load('water100',m,n) for m in ('pcg','galerkin') for n in (11,21)}
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    fig.suptitle('Water 100 MeV | PCG and sine Galerkin | 11 x 11 vs 21 x 21\nFull angular operator + FLUKA S(E) | 2000 depth steps / 500 energy groups',fontsize=14)
    styles={('pcg',11):('#c85a17','--'),('pcg',21):('#c85a17','-'),
            ('galerkin',11):('#007d91','--'),('galerkin',21):('#007d91','-')}
    columns=[];headers=[]
    for col,component in enumerate(('primary','total')):
        name='idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt'
        ref=np.loadtxt(REFERENCE/'water_100'/name)
        fx,fy=ref[:,0],normalized(ref[:,1 if component=='primary' else 3])
        peak=fx[np.argmax(fy)]
        for row in (0,1):
            ax=axes[row,col]
            ax.plot(fx,fy,color='#333333',ls=':',lw=1.9,label='FLUKA',zorder=5)
            for (method,n),c in curves.items():
                color,ls=styles[method,n]
                ax.plot(c['x'],c[component],color=color,ls=ls,lw=1.65,
                        label=f'{"PCG" if method=="pcg" else "Galerkin"} {n} x {n}')
            ax.set(xlim=(0,10) if row==0 else (peak-.65,peak+.5),ylim=(-.015,1.06),
                   xlabel='Depth (cm)',ylabel='Peak-normalized IDD',
                   title=('Primary protons' if component=='primary' else 'Total dose')+(' | full depth' if row==0 else ' | Bragg peak'))
            ax.grid(alpha=.22);ax.spines[['top','right']].set_visible(False)
            if row==0:ax.legend(fontsize=9,loc='upper left')
        for (method,n),c in curves.items():
            if not columns:columns.append(c['x']);headers.append('depth_cm')
            columns.append(c[component]);headers.append(f'{component}_{method}_{n}')
    fig.supxlabel('Each curve normalized to its own peak; no depth shifts. Negative tails clipped for display only.',fontsize=10)
    stem=out/'water100_idd_pcg_galerkin_11_vs21_overlay'
    fig.savefig(stem.with_suffix('.pdf'))
    fig.savefig(stem.with_suffix('.png'),dpi=190)
    np.savetxt(stem.with_suffix('.csv'),np.column_stack(columns),delimiter=',',header=','.join(headers),comments='')
    plt.close(fig)
    print(stem)

if __name__=='__main__':main()
