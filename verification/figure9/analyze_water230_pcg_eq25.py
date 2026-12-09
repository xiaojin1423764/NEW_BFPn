"""Use identical paper Eq.25 norm/order estimator for completed PCG11/21/41."""
from pathlib import Path
import json
import re
import analyze_water230_eq25_angular as analysis
from run_full_metric_case import digest

def main():
    base=Path(__file__).resolve().parent/'eq112_113_weak_reference_secondary/water230_pcg_psi_order'
    analysis.BASE=base;analysis.OUT=base/'eq25_angular_convergence'
    analysis.main()
    out=analysis.OUT
    summary=json.loads((out/'summary.json').read_text())
    summary.update(method='Q1 full metric + CN + Jacobi PCG, tolerance 1e-10',
        analysis_wrapper_sha256=digest(Path(__file__)))
    summary['limitations']=[s.replace('Galerkin spectral error need not follow a fixed power law.',
        'Other fixed discretizations and angular-dependent source representation can mask Q1 angular asymptotics.') for s in summary['limitations']]
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    p=out/'README.md';s=p.read_text().replace('# Water230:', '# Water230 PCG:')
    s+='\nAll three runs use Q1 full-metric angular discretization with CN stepping, Jacobi PCG tolerance 1e-10, and max 200 iterations. The 21-grid history reuses the previous complete run; its moment hash is verified. The optimized 11/21 prefixes were compared against the original solver before production.\n'
    p.write_text(s)
    # Compare observed order to the completed Galerkin experiment.
    gal=base.with_name('water230_galerkin_psi_order')/'eq25_angular_convergence/summary.json'
    g=json.loads(gal.read_text())
    comparison={'pcg':summary['full_depth_results'],'galerkin':g['full_depth_results'],
        'norm':'same integrated moment L1 norm, all 2000 depths x 500 groups',
        'refinement':'actual spacings 2/12, 2/22, 2/42; nonuniform Richardson fit'}
    (out/'pcg_vs_galerkin_order.json').write_text(json.dumps(comparison,indent=2)+'\n')
    performance={}
    for n in (11,21):
        performance[str(n)]={}
        for label in ('reference','optimized'):
            folder=base/f'validation/{label}{n}_100'
            log=(folder/'run.log').read_text()
            performance[str(n)][label]={k:float(re.search(r'^  '+k+r'\s+([\d.]+) s',log,re.M)[1]) for k in ('total','energy','transport','angle','diagnostics')}
    log=(base/'angle41/fluka_S/run.log').read_text()
    performance['41_full']={k:float(re.search(r'^  '+k+r'\s+([\d.]+) s',log,re.M)[1]) for k in ('total','energy','transport','angle','diagnostics')}
    (out/'performance.json').write_text(json.dumps(performance,indent=2)+'\n')
    status={'complete':True,'analysis_core_sha256':digest(Path(analysis.__file__)),
        'wrapper_sha256':digest(Path(__file__)),'summary_sha256':digest(out/'summary.json')}
    (out/'analysis_status.json').write_text(json.dumps(status,indent=2)+'\n')

if __name__=='__main__':main()
