"""Separate entrance energy-removal scoring from continuous deposition."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from report_water230_sigma_t_factorial import OUT, OUTDIR, PREVIOUS, csvdata, digest, normalized, reference, style


def main():
    paths = [PREVIOUS/'old_T_control', OUT/'angle11/sigma_only']
    cases = []
    for folder in paths:
        filename = folder/'dose_components_audit.csv'
        status = json.loads((folder/'status.json').read_text())
        assert status['complete'] and status['steps'] == 2000
        assert digest(filename) == status['output_sha256'][filename.name]
        cases.append(csvdata(filename))
    old, new = cases
    x = old['depth_cm']
    np.testing.assert_array_equal(x, new['depth_cm'])
    fx, f, _ = reference()
    def channels(d):
        return (d['primary_continuous'], d['primary_material'] - d['primary_continuous'], d['secondary_material'])
    sums = [channels(d) for d in cases]
    for d, terms in zip(cases,sums):
        np.testing.assert_allclose(d['last_total'], sum(terms), atol=2e-12, rtol=0)
    dc, loss, ds = [b-a for a,b in zip(*sums)]
    total = new['last_total'] - old['last_total']
    mask = (x > 0) & (x < 6)
    style()
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), layout='constrained')
    fig.suptitle('Water230 · 11×11 · 只换初级 σ101：入口上翘来自哪里', fontsize=20)
    gray, blue = '#5f666b', '#007781'
    for ax, field, title in [(axes[0,0], 'last_total', '绝对 PCG 总 IDD'),
                             (axes[0,1], 'primary_continuous', '绝对初级连续 IDD')]:
        ax.plot(fx,f[field],'k--',lw=.9,label='FLUKA 局部沉积')
        ax.plot(x,old[field],color=gray,label='同求解器旧值')
        ax.plot(x,new[field],color=blue,label='只换初级 σ101')
        ax.set(title=title, ylabel='MeV/cm/入射质子')
    ax = axes[1,0]
    for y,c,label in [(total, '#293942','总 IDD 差'),(loss,'#b85921','初级非弹性移除计分差'),
                      (dc,blue,'初级连续计分差'),(ds,'#8a6da0','次级计分差')]:
        ax.plot(x,y,lw=1.5,color=c,label=label)
    ax.axhline(0,color='.6',lw=.6)
    ax.set(title='换表后的绝对变化（新 − 旧）', ylabel='MeV/cm/入射质子')
    ax = axes[1,1]
    ax.plot(fx,100*normalized(f['last_total']),'k--',lw=.9,label='FLUKA 各自峰')
    ax.plot(x,100*normalized(old['last_total']),color=gray,label='旧值，各自峰')
    ax.plot(x,100*normalized(new['last_total']),color=blue,label='只换 σ101，各自峰')
    ax.plot(x,100*np.maximum(new['last_total'],0)/old['last_total'].max(),color=blue,ls=':',label='只换 σ101，固定旧峰作分母')
    ax.set(title='峰归一会放大差异，但上翘在绝对值中已经出现',ylabel='归一 PCG 总 IDD (%)')
    for ax in axes.flat:
        ax.set(xlim=(0,6), xlabel='深度 (cm)'); ax.legend(fontsize=8); ax.grid(alpha=.18)
    OUTDIR.mkdir(exist_ok=True)
    fig.savefig(OUTDIR/'sigma101_entrance_score_audit.pdf'); plt.close(fig)
    np.savetxt(OUTDIR/'sigma101_entrance_score_audit.csv', np.column_stack((x, total, dc, loss, ds))[mask],
               delimiter=',',header='depth_cm,total_delta,primary_continuous_delta,primary_loss_score_delta,secondary_score_delta',comments='')


if __name__ == '__main__':
    main()
