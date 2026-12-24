#!/usr/bin/env python3
"""Compare Appendix A.1 Bethe stopping with the actual FLUKA PWATER GETLET table."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parent
TABLE = ROOT/'fluka_unrestricted_stopping/water/paper_water_230_stopping001_PWATER_GETLET.csv'
PAPER = ROOT.parents[1]/'docs/projected_boltzmann/references/2504.00340v1.pdf'
COMPOSITION = ((1, 1, .1111), (8, 16, .8889))


def stopping(energy, literal_printed_z=False):
    """Mass stopping [MeV cm^2/g], zi=1, delta=0, paper Table 1 fractions."""
    e = np.asarray(energy, dtype=float)
    beta2 = e*(e+2*938.3)/(e+938.3)**2
    gamma2 = 1/(1-beta2)
    result = np.zeros_like(e)
    for z, a, fraction in COMPOSITION:
        excitation_eV = 19. if z==1 else 11.2+11.7*z
        prefactor = z if literal_printed_z else z/a
        result += fraction*.307*prefactor/beta2*(
            np.log(2*.51099895e6*beta2*gamma2/excitation_eV)-beta2)
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'results/water-stopping-paper-vs-fluka')
    args=p.parse_args(); out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    table=np.genfromtxt(TABLE,delimiter=',',names=True)
    e=table['energy_MeV']
    # PWATER rho=1 g/cm^3. GETLET mass units are keV/(um g/cm^3).
    density=1.
    fluka=table['stopping_MeV_per_cm']/density
    np.testing.assert_allclose(fluka,10*table['unrestricted_LET_keV_per_um_per_g_cm3'],rtol=1e-11)
    assert len(e)==10001 and e[0]==1 and e[-1]==260 and np.all(np.diff(e)>0)
    theory=stopping(e);literal=stopping(e,True)
    assert np.isfinite(theory).all() and np.all(theory>0)
    relative=100*(theory/fluka-1)
    # Independent existing implementation used in the earlier water audit.
    from fluka_unrestricted_stopping.water.analyze_water import stopping as previous_stopping
    np.testing.assert_allclose(theory,previous_stopping(e),rtol=2e-15,atol=0)
    columns=np.column_stack((e,theory,fluka,relative,literal))
    np.savetxt(out/'stopping_curves.csv',columns,delimiter=',',comments='',
        header='energy_MeV,bethe_mass_MeV_cm2_per_g,fluka_mass_MeV_cm2_per_g,bethe_minus_fluka_percent,literal_printed_Z_mass_MeV_cm2_per_g')
    samples=[]
    for value in (1,2,5,10,20,50,100,150,230,260):
        a=float(stopping(value));b=float(np.interp(value,e,fluka))
        samples.append(dict(energy_MeV=value,bethe_MeV_cm2_per_g=a,
                            fluka_MeV_cm2_per_g=b,bethe_minus_fluka_percent=100*(a/b-1)))
    with (out/'sample_values.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=samples[0]);writer.writeheader();writer.writerows(samples)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.3))
    fig.subplots_adjust(left=.09,right=.98,bottom=.16,top=.87,hspace=.36,wspace=.25)
    blue,orange='#1768ac','#d45b24'
    label='Bethe reconstruction: Z/A, delta=0'
    for ax,lo,hi,title in ((axes[0,0],0,260,'Full energy range (same scale as Fig. 15)'),
                          (axes[0,1],50,260,'50-260 MeV: the curves nearly overlap')):
        ax.plot(e,theory,color=orange,lw=2,label=label)
        ax.plot(e,fluka,color=blue,lw=1.8,ls='--',label='FLUKA 4-5.2: PWATER GETLET')
        ax.set(xlim=(lo,hi),xlabel='Proton kinetic energy E (MeV)',
               ylabel=r'Mass stopping $S(E)$ (MeV cm$^2$/g)',title=title)
        ax.grid(alpha=.22);ax.legend(fontsize=9)
    axes[0,0].set(yscale='log',ylim=(1,1000))
    axes[0,1].set_ylim(3.5,13)
    for ax,lo,hi,title in ((axes[1,0],1,260,'Relative difference over the full range'),
                          (axes[1,1],1,20,'Low-energy difference: 1-20 MeV')):
        ax.plot(e,relative,color=orange,lw=1.7)
        ax.axhline(0,color='#555555',lw=.8)
        ax.set(xlim=(lo,hi),ylim=(-.1,4.1),xlabel='Proton kinetic energy E (MeV)',
               ylabel=r'$100\,(S_{Bethe}/S_{FLUKA}-1)$ (%)',title=title)
        ax.grid(alpha=.22)
    for value in (100,230):
        item=next(r for r in samples if r['energy_MeV']==value)
        y=item['bethe_minus_fluka_percent']
        axes[1,0].plot(value,y,'o',color=blue,ms=4)
        axes[1,0].annotate(f'{value} MeV: +{y:.3f}%',(value,y),
                           xytext=(-48,18),textcoords='offset points',fontsize=9)
    fig.suptitle('Proton stopping power in water: paper formula vs FLUKA',fontsize=17,y=.96)
    fig.text(.5,.91,'Appendix A.1, Eq. (26), Fig. 15 | H: 0.1111, O: 0.8889 by mass',ha='center',fontsize=11)
    fig.text(.09,.085,'Conventions: zi=1; I(H)=19 eV; I(O)=104.8 eV; density=1 g/cm3; no fit or peak normalization.',fontsize=10)
    fig.text(.09,.055,'Eq. (26) prints Z; the mass-stopping reconstruction uses Z/A, as in the existing solver. Delta=0 is an explicit assumption.',fontsize=9)
    fig.text(.09,.025,'FLUKA curve: actual unrestricted GETLET export (10,001 energy samples), not a Bethe fit.',fontsize=9)
    fig.savefig(out/'stopping_comparison.png',dpi=200)
    with PdfPages(out/'stopping_comparison.pdf') as pdf:
        pdf.savefig(fig)
        # Retain the literal printed formula so the convention is reviewable.
        note,axs=plt.subplots(1,2,figsize=(12.5,7.5))
        note.subplots_adjust(left=.085,right=.98,bottom=.35,top=.84,wspace=.27)
        for values,color,style,name in ((literal,'#76528b','-', 'Literal printed Eq. (26): Z, delta=0'),
                                       (theory,orange,'-',label),(fluka,blue,'--','FLUKA GETLET')):
            axs[0].plot(e,values,color=color,ls=style,label=name)
        axs[0].set(xlim=(0,260),yscale='log',xlabel='Energy (MeV)',
                   ylabel=r'$S(E)$ (MeV cm$^2$/g)',title='Printed coefficient versus mass-stopping coefficient')
        axs[0].legend(fontsize=8);axs[0].grid(alpha=.22)
        axs[1].plot(e,literal/fluka,color='#76528b')
        axs[1].set(xlim=(1,260),xlabel='Energy (MeV)',ylabel='Literal printed curve / FLUKA',
                   title='Literal Z does not reproduce the scale of Fig. 15')
        axs[1].grid(alpha=.22)
        note.suptitle('Formula conventions and reproducibility',fontsize=17)
        note.text(.085,.26,r'$S_{water}(E)=\sum_k w_k\,\frac{0.307\,(Z_k/A_k)}{\beta^2}'
                  r'\left[\ln\!\left(\frac{2m_ec^2\beta^2\gamma^2}{I_k}\right)-\beta^2-\frac{\delta_k}{2}\right]$',fontsize=16)
        note.text(.085,.17,'The PDF prints Z without A, while the stated mass-stopping units require Z/A.\n'
                  'Its Fig. 15 is consistent with the Z/A scale; the literal printed-Z result is about 11-12 times larger.\n'
                  'The paper cites a density correction but gives no numerical prescription; delta=0 is used here.\n'
                  'Consequently, this is a documented formula reconstruction, not an exact digitization of the authors\' Fig. 15.',
                  fontsize=11,linespacing=1.6)
        pdf.savefig(note);plt.close(note)
    plt.close(fig)
    maximum=int(np.argmax(np.abs(relative)))
    metadata=dict(material='water',density_g_cm3=density,energy_range_MeV=[1,260],points=len(e),
                  paper_path=str(PAPER),paper_sha256=digest(PAPER),paper_equation=26,paper_figure=15,
                  fluka_path=str(TABLE),fluka_sha256=digest(TABLE),fluka_version='4-5.2',
                  formula_conventions=dict(kappa=.307,mp_MeV=938.3,me_MeV=.51099895,
                      projectile_charge=1,delta=0,composition=COMPOSITION,excitation_eV={'H':19.,'O':104.8},
                      coefficient='Z/A for mass stopping; literal printed Z also provided'),
                  relative_difference_definition='100*(Bethe/FLUKA-1)',
                  maximum_absolute_relative_difference_percent=float(abs(relative[maximum])),
                  maximum_difference_energy_MeV=float(e[maximum]),sample_values=samples)
    (out/'comparison.json').write_text(json.dumps(metadata,indent=2)+'\n')
    lines=['# 水中质子 S(E)：论文公式与 FLUKA 对比','',
           '主图为 `stopping_comparison.png`；两页 PDF 的第二页保留论文印刷 Z 的字面计算。','',
           '采用论文附录 A.1 式(26)、表1的水质量分数 H=0.1111/O=0.8889，以及分段激发能公式。',
           '质量阻止本领采用标准 Z/A 系数；原 PDF 印为 Z。δ 的具体取值未给出，本图显式取 δ=0，与现有原始 S 实现一致。',
           'β²=E(E+2mp)/(E+mp)²，γ²=1/(1-β²)，mp=938.3 MeV，me=0.51099895 MeV。',
           'FLUKA 使用当前求解器加载的 PWATER unrestricted GETLET 实际导出表，没有重新拟合或归一化。',
           '两者统一为 MeV cm²/g；水密度为1 g/cm³，因此与 MeV/cm 数值相同。','',
           '| E (MeV) | 论文公式重建 | FLUKA | (公式/FLUKA−1) % |','|---:|---:|---:|---:|']
    lines += [f"| {r['energy_MeV']} | {r['bethe_MeV_cm2_per_g']:.6f} | {r['fluka_MeV_cm2_per_g']:.6f} | {r['bethe_minus_fluka_percent']:+.4f} |" for r in samples]
    lines += ['', '式(26)中 Z/A 的处理与 δ=0 均已在图中标注；没有把这些约定冒充论文中明确给出的参数。',
              '曲线数据见stopping_curves.csv，采样表见sample_values.csv，输入SHA256见comparison.json。','']
    (out/'README.md').write_text('\n'.join(lines))
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
