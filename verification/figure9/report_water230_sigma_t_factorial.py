"""Export the Water230 T and IDD PDF and the separate full-matrix audit data."""
import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, fontManager
import numpy as np

from analyze_water_dst import crossing, normalized
from run_water230_sigma_t_factorial import CASES, OUT, PREVIOUS, RATE, ROOT, TABLE, digest
from run_water230_full_fine_t import BASE, checked_input

LABELS = dict(baseline='同求解器旧 T', t_only='新 T')
PDF_CASES = ('historical', *LABELS)
FIELDS = dict(primary_continuous='初级连续 IDD', last_total='PCG 总 IDD（初级＋次级）')
HIST = '原 PCG baseline'
ANG = (11,21)
COL = {11:'#027d86',21:'#bf4d30'}
X = np.arange(1,2001)*.02
OUTDIR = OUT/'analysis'
S_TEST = ROOT/'water230_S_inv_mu_test'
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'


def csvdata(path):
    return np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')


def style():
    fontManager.addfont(FONT)
    plt.rcParams.update({'font.family':['DejaVu Sans', FontProperties(fname=FONT).get_name()], 'pdf.fonttype':42,
                         'font.size':10, 'axes.unicode_minus':False, 'axes.spines.top':False,
                         'axes.spines.right':False, 'mathtext.fontset':'dejavusans'})


def original_controls():
    historical = {n:BASE.parent.parent/f'angle{n}'/'fluka_S' for n in ANG}
    official = json.loads((ROOT/'results/water230-joint-source-20261215/analysis/idd_original_pcg_baseline_provenance.json').read_text())
    assert digest(historical[11]/'idd_total_output.txt') == next(iter(official['original_pcg_files'].values()))
    runs = {11:{'baseline':PREVIOUS/'old_T_control','t_only':PREVIOUS/'new_T'},21:{}}
    for n in ANG:
        for case, *_ in CASES:
            path = OUT/f'angle{n}'/case
            status = path/'status.json'
            if status.is_file() and json.loads(status.read_text()).get('factorial_verified'):
                runs[n][case] = path
    return historical,runs


def read_runs():
    historical, runs = original_controls()
    curves, provenance = {}, {}
    _, inputs = checked_input()
    for n in ANG:
        for case, folder in [('historical',historical[n]),*runs[n].items()]:
            s=json.loads((folder/'status.json').read_text()); assert s['complete']
            m=json.loads((folder/'run_manifest.json').read_text())
            assert m['grid']==dict(nx=2000,ny=14,nz=14,ng=500,nmu=n,nom=n)
            for path,checksum in inputs.items():
                if path in m['inputs_sha256']:
                    assert m['inputs_sha256'][path]==checksum
            dose,tot=[folder/f for f in ('dose_components_audit.csv','idd_total_output.txt')]
            if case!='historical':
                for f in (dose,tot,folder/'straggling_audit.csv'):
                    assert digest(f)==s['output_sha256'][f.name]
                if case in ('sigma_only','both') or s.get('factorial_verified'):
                    sigma=folder/'sigma101_coefficients.csv'
                    assert digest(sigma)==s['output_sha256'][sigma.name]
                assert (m.get('new_primary_sigma',False)) == (case in ('sigma_only','both'))
                assert ('--straggling-table' in m['command']) == (case in ('t_only','both'))
            d=csvdata(dose); idd=np.loadtxt(tot)
            np.testing.assert_allclose(d['depth_cm'],X,atol=2e-11,rtol=0)
            np.testing.assert_allclose(idd[:,0],X,atol=2e-11,rtol=0)
            np.testing.assert_allclose(d['last_total'],idd[:,1],atol=2e-11,rtol=0)
            curves[n,case]={k:d[k] for k in FIELDS}
            assert all(np.isfinite(y).all() for y in curves[n,case].values())
            provenance[f'{n}/{case}']=dict(path=str(folder.relative_to(ROOT)),dose_sha256=digest(dose),
                                             idd_total_sha256=digest(tot),manifest_sha256=digest(folder/'run_manifest.json'))
    return curves,provenance


def reference():
    folder=ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous'
    files=[folder/f'water_230_{s}.txt' for s in ('idd_primary_output','idd_secondary_difference')]
    p,s=[np.loadtxt(f) for f in files]
    np.testing.assert_array_equal(p[:,0],s[:,0]); x=p[:,0]
    y={'primary_continuous':p[:,1]*1000,'last_total':(p[:,1]+s[:,1])*1000}
    np.testing.assert_allclose(normalized(y['last_total']),s[:,3],atol=2e-12,rtol=0)
    return x,y,{str(f.relative_to(ROOT.parents[1])):digest(f) for f in files}


def numbers(curves,fx,fluka):
    rows=[]; peaks=[]; windows={}
    for f in FIELDS:
        y=fluka[f]; norm=normalized(y)
        end=min(6.,crossing(fx,norm,.5,distal=False))
        ref=np.interp(X,fx,y)
        ref_norm=100*np.interp(X,fx,norm)
        masks={'global':np.ones(len(X),bool),'plateau':(X>0)&(X<end)&(ref_norm>10)}
        windows[f]={k:int(v.sum()) for k,v in masks.items()}
        windows[f]['end_cm']=end
        peaks.append(dict(component=f,case='FLUKA',angle=None,peak=float(y.max()),peak_depth_cm=float(fx[y.argmax()])))
        def calc(case,angle,kind,aa,bb,an,bn):
            for region,mask in masks.items():
                for unit,d in (('absolute',aa-bb),('peak_normalized_pp',an-bn)):
                    err=d[mask]
                    rows.append(dict(component=f,case=case,angle=angle,comparison=kind,region=region,unit=unit,
                                     nodes=int(mask.sum()),MAE=float(np.mean(abs(err))),RMSE=float(np.sqrt(np.mean(err*err)))))
        for (n,case),c in curves.items():
            a=c[f]; an=100*normalized(a)
            peaks.append(dict(component=f,case=case,angle=n,peak=float(a.max()),peak_depth_cm=float(X[a.argmax()])))
            calc(case,n,'vs FLUKA',a,ref,an,ref_norm)
            if case!='historical':
                b=curves[n,'historical'][f]
                calc(case,n,'vs original PCG',a,b,an,100*normalized(b))
            if case not in ('historical','baseline') and (n,'baseline') in curves:
                b=curves[n,'baseline'][f]
                calc(case,n,'vs same-solver control',a,b,an,100*normalized(b))
        for case in ('historical',*(c[0] for c in CASES)):
            if not all((n,case) in curves for n in ANG):
                continue
            a,b=[curves[n,case][f] for n in ANG]
            calc(case,'11 to 21','self',b,a,100*normalized(b),100*normalized(a))
    return rows,peaks,windows


def table(ax,headers,data, widths=None, fs=9.0):
    ax.axis('off')
    tb=ax.table(cellText=data,colLabels=headers,colWidths=widths,cellLoc='center',loc='center',bbox=[0,.01,1,.94])
    tb.auto_set_font_size(False);tb.set_fontsize(fs)
    for (i,j),cell in tb.get_celld().items():
        cell.set_edgecolor('#d2d9dd');cell.set_linewidth(.5)
        if i==0:
            cell.set_facecolor('#184b59');cell.get_text().set_color('white')
        elif i%2:
            cell.set_facecolor('#f0f5f6')
    return tb


def start(title,k,footer='Water230 · 独立控制实验 · 原次级源'):
    fig=plt.figure(figsize=(11.69,8.27),facecolor='white')
    fig.text(.075,.934,title,fontsize=24,color='#193b48',va='top')
    fig.text(.075,.032,footer,fontsize=9,color='#49616a')
    fig.text(.92,.032,f'{k:02d}',fontsize=9,color='#49616a',ha='right')
    return fig


def emit(pdf,fig):
    pdf.savefig(fig);plt.close(fig)


def cover(pdf,curves):
    complete=all((n,c) in curves for n in ANG for c in PDF_CASES)
    fig=start('Water230：能损涨落系数 T(E) 的对照',1)
    fig.text(.075,.831,'旧 T、新 T 与两档角网格的 IDD',fontsize=15,color='#0b6470')
    fig.text(.075,.769,
        '230 MeV 水模体，40 cm／2000 深度步，500 能群，横向 8 × 8 cm／14 × 14 步。\n'
        '固定原 FLUKA S、原次级出生源与次级移除率；保留全角度投影，不加入核弹性跳跃。\n'
        '新 T 同时用于初级和次级输运，其余物理输入沿用旧 T 对照。',
        fontsize=12,va='top',linespacing=1.6)
    titles=[HIST,*LABELS.values()]
    data=[[l,*['已验证' if (n,c) in curves else '待算例通过' for n in ANG]]
          for c,l in zip(PDF_CASES,titles)]
    table(fig.add_axes([.075,.38,.63,.23]),['配置','11 × 11','21 × 21'],data,[.54,.23,.23],fs=11)
    fig.text(.075,.346,'结果状态：'+('两档角网格的旧 T 和新 T 对照均已完成。' if complete else '只展示通过校验的 40 cm 曲线；缺少算例时不计算对应的网格自差。'),
             fontsize=11,color='#184b59')
    fig.text(.075,.286,
        '图中原 PCG baseline 来自对应角网格的历史归档；同求解器旧值用于隔离数值实现差别。\n'
        '两种计分全程一致：初级连续 IDD；PCG 原定义的总 IDD（不拼接 FLUKA 剂量）。\n'
        'PCG 总 IDD 保留历史计分定义，和 FLUKA 的实际局部沉积并不完全等价。',
        fontsize=11,va='top',linespacing=1.65)
    fig.text(.075,.133,'第 8–11 页：论文的方向变量替换、路径长度 s，以及 S 额外乘 1/μ 的独立试验。',
             fontsize=10.5,color='#184b59')
    emit(pdf,fig)


def t_coefficients(pdf):
    orig=csvdata(PREVIOUS/'old_T_control/straggling_audit.csv'); prevnew=csvdata(PREVIOUS/'new_T/straggling_audit.csv')
    center=orig['location']=='center'; en=orig['energy_MeV'][center]
    col='primary_T_MeV2_cm2_g'; to=orig[col][center]; tn=prevnew[col][center]
    tt=np.loadtxt(TABLE,delimiter=',',skiprows=1)
    np.testing.assert_allclose(tn,np.interp(en,tt[:,0],tt[:,1]),rtol=1e-12)
    nodes=csvdata(TABLE.parent/'T_energy_nodes.csv')
    fig=start('能损涨落系数 T(E)：解析式和薄层方差',2)
    fig.text(.075,.845,'论文式（2）用能损碰撞核的二阶矩形成扩散项；附录 A.2 式（27）采用含电子束缚修正的 Bohr 形式：',fontsize=11)
    fig.text(.075,.794,r'$T_{\rm paper}(E)=4\pi e^4\left[1+\frac{4I}{3m_e v^2}\ln\!\left(\frac{2m_e v^2}{I}\right)\right]$',fontsize=15)
    fig.text(.075,.740,
        '原 PCG 取 v=βc，用 H、O 各自的 I 值和质量分数加权 Z/A，并换算成质量形式 T。\n'
        '下图的原值直接取实际求解器的系数输出，而非从论文图读数。',fontsize=10.5,va='top',linespacing=1.5)
    a=fig.add_axes([.09,.29,.49,.322]);a.plot(en,to,color='.38',label='旧 PCG：式（27）')
    a.plot(en,tn,color='#027d86',label='新 T：实际能群输入')
    a.errorbar(nodes['energy_MeV'],nodes['T_zero_path'],yerr=nodes['T_zero_path_se'],fmt='.',markersize=3,
               color='#b45620',label='FLUKA 零路径截距（1 SE）',lw=.75)
    a.set(xlabel='质子能量 E (MeV)',ylabel=r'$T$ (MeV$^2$ cm$^2$/g)',xscale='log',xlim=(1,260));a.grid(alpha=.20);a.legend(fontsize=8)
    mask=np.isin(nodes['energy_MeV'],[1,2,5,25,45,100,150,230]); tab=nodes[mask]
    table(fig.add_axes([.625,.275,.30,.33]),['E (MeV)','旧 T','新 T'],
          [[f"{r['energy_MeV']:g}",f"{r['T_original']:.5f}",f"{r['T_zero_path']:.5f}"]for r in tab],fs=9)
    fig.text(.075,.207,r'$\rho T(E)=\lim_{\overline{\ell}\to0}\ \mathrm{Var}(E_{\rm in}-E_{\rm out})/\overline{\ell}$',fontsize=14)
    fig.text(.075,.152,
        '每个能点模拟 2–3 个水层厚度；取正向穿出的原初质子，排除核反应等离散事件，保留 δ 电子能损。\n'
        '横坐标用实际平均路径；图中的点为零路径截距，误差条为其 ±1 个标准误。计算过程见第 3 页。\n'
        '图中水密度为 1 g/cm³，所以 ρT（MeV²/cm）与质量形式 T 的数值相同。',
        fontsize=10,va='top',linespacing=1.55)
    emit(pdf,fig)



def t_estimation_page(pdf):
    nodes=csvdata(TABLE.parent/'T_energy_nodes.csv')
    layers=csvdata(TABLE.parent/'layers.csv')
    sel=layers['energy_MeV']==230
    x=layers['mean_path_cm'][sel]
    y=layers['T'][sel]
    se=layers['T_se'][sel]
    design=np.column_stack((np.ones_like(x),x/x[-1]))
    weighted=design/se[:,None]
    beta=np.linalg.lstsq(weighted,y/se,rcond=None)[0]
    cov=np.linalg.inv(weighted.T@weighted)
    intercept,se_intercept=beta[0],np.sqrt(cov[0,0])
    target=nodes[nodes['energy_MeV']==230][0]
    np.testing.assert_allclose(intercept,target['T_zero_path'],rtol=2e-5)
    np.testing.assert_allclose(se_intercept,target['T_zero_path_se'],rtol=2e-5)
    fig=start('FLUKA 零路径截距：逐层估计、加权拟合与误差',3)
    fig.text(.075,.852,'1. 对每个薄层分别估计单位路径能损方差',fontsize=13,color='#0b6470')
    fig.text(.09,.795,r'$\Delta E_h=E_{\rm in}-E_{\rm out},\qquad '
             r'\bar\ell_j=\frac{1}{N_j}\sum_h\ell_h$',fontsize=14)
    fig.text(.09,.749,r'$Y_j=\frac{1}{\bar\ell_j}\left['
             r'\frac{1}{N_j}\sum_h(\Delta E_h)^2-'
             r'\left(\frac{1}{N_j}\sum_h\Delta E_h\right)^2\right]$',fontsize=14)
    fig.text(.09,.703,
        '同一厚度合并各独立种子。只计正向穿出下游一次的原初质子；排除核弹性、核非弹性和其他离散事件，保留 δ 电子能损。\n'
        'N 为通过筛选的历史数，ℓ 为单条历史的实际路径；方差分母用 N。Y 是单位路径的能损方差，单位为 MeV²/cm。',
        fontsize=10.5,va='top',linespacing=1.5)
    fig.text(.075,.604,'2. 用分块删一法估计每层统计标准误，再作加权直线外推',fontsize=13,color='#0b6470')
    fig.text(.09,.550,r'$SE_j=\sqrt{B-1}\;SD(Y_{j,(-b)}),\qquad '
             r'Y_j=a+b\bar\ell_j,\qquad w_j=SE_j^{-2}$',fontsize=14)
    fig.text(.09,.504,r'$\hat\beta=(X^TWX)^{-1}X^TW\mathbf{Y},\quad '
             r'X_j=(1,\bar\ell_j),\quad W=\mathrm{diag}(w_j)$',fontsize=13)
    fig.text(.09,.458,r'$\rho T(E)=\hat a,\qquad '
             r'SE(\hat a)=\sqrt{[(X^TWX)^{-1}]_{11}}$',fontsize=14)
    fig.text(.09,.409,
        '每个种子按连续 5000 条原始历史分块（筛选前）。B 为该层合并后的块数；每次删一块都重算方差和平均路径。\n'
        'SD 为这 B 个估计的标准差（分母 B）。拟合把层间统计误差视为独立，截距误差不按拟合残差再缩放。',
        fontsize=10.5,va='top',linespacing=1.5)
    rows=[]
    for i in range(len(x)):
        rows.append([f'{x[i]:.9f}',f'{y[i]:.6f}',f'{se[i]:.6f}',f'{1/se[i]**2:.2g}'])
    table(fig.add_axes([.09,.172,.49,.17]),['平均实际路径 (cm)','Y（MeV²/cm）','SE（MeV²/cm）','权重 1/SE²'],rows,
          [.34,.20,.20,.26],fs=8.5)
    fig.text(.625,.305,'230 MeV 示例',fontsize=13,color='#0b6470')
    fig.text(.625,.260,
        f'加权拟合：Y(ℓ̄) = {intercept:.6f} {beta[1]/x[-1]:+.4f} ℓ̄\n'
        f'零路径截距：{intercept:.5f} ± {se_intercept:.5f} MeV²/cm\n'
        '水密度为 1 g/cm³，故数值等于质量形式 T。',
        fontsize=10.5,va='top',linespacing=1.6)
    fig.text(.625,.142,
        '误差条为截距的 ±1 SE，不包含 FLUKA 模型或外推模型的系统误差。\n'
        '31 个能点的绝对值线性插值到求解器的能群中心及边界。',
        fontsize=9.5,va='top',linespacing=1.45)
    emit(pdf,fig)


def eq2_derivation_pages(pdf,k):
    pos=r'\mathbf{r},\Omega,'
    rho=r'\rho(\mathbf{r})'
    gain=rf'\sigma_{{i,s}}({pos}E+W\to E)\,\psi({pos}E+W)'
    kernel=rf'\sigma_{{i,s}}({pos}E\to E-W)'
    psi=rf'\psi({pos}E)'
    product=rf'{kernel}\,{psi}'
    loss=r'\sigma_{i,t}(\mathbf{r},E)'
    printed_loss=r'\sigma_{i,s}(\mathbf{r},E)'
    integral=r'\int_0^{\infty}'
    d=r'\frac{\partial}{\partial E}'
    d2=r'\frac{\partial^2}{\partial E^2}'
    d3=r'\frac{\partial^3}{\partial E^3}'
    left=r'\mathcal{I}_i(\mathbf{r},\Omega,E)'
    S=r'S(\mathbf{r},E)'
    T=r'T(\mathbf{r},E)'

    def step(fig,y,text):
        fig.text(.075,y,text,fontsize=13,color='#0b6470')

    def eq(fig,y,text,fs=14):
        fig.text(.09,y,f'${text}$',fontsize=fs,va='center')

    def note(fig,y,text):
        fig.text(.09,y,text,fontsize=10.5,va='top',linespacing=1.5)

    fig=start('论文式（2）推导：从原始增益与损失开始',k)
    step(fig,.850,'1. 把式（2）左端记作下式，并用式（1）核对损失率')
    eq(fig,.783,rf'{left}={integral}{gain}\,dW-{printed_loss}\,{psi}')
    note(fig,.719,
         '这是论文式（2）印出的写法。损失率按式（1）理解为电子非弹性碰撞总率；\n'
         '即能量为 E 的质子因任意允许的 W 离开 E 的总概率率，按实际路径计。')
    eq(fig,.612,rf'{loss}={integral}{kernel}\,dW')
    note(fig,.553,'把损失率代入原式。两项使用同一个碰撞核；碰撞核在运动学不允许的范围为零。')
    eq(fig,.491,rf'{left}={integral}\left[{gain}-{product}\right]dW',13)
    step(fig,.403,'2. 固定 r、Ω 和 W；沿入射能量与出射能量一起增加的方向展开')
    note(fig,.352,
         '令起始能量为 E′，则终止能量为 E′−W。E′=E+W 时便是增益项的 E+W→E；\n'
         'E′=E 时便是 E→E−W。两端的能量都在变，能量差 W 始终不变。')
    eq(fig,.248,rf'\left.\sigma_{{i,s}}({pos}E^\prime\to E^\prime-W)'
       rf'\,\psi({pos}E^\prime)\right|_{{E^\prime=E+W}}={gain}',13)
    eq(fig,.161,rf'\left.\sigma_{{i,s}}({pos}E^\prime\to E^\prime-W)'
       rf'\,\psi({pos}E^\prime)\right|_{{E^\prime=E}}={product}',13)
    note(fig,.098,'下一页从这两个取值出发，代入泰勒公式并逐行化简原积分。')
    emit(pdf,fig)

    fig=start('论文式（2）推导：代入展开式，抵消零阶项',k+1)
    step(fig,.850,'3. 在 E′=E 处展开增益项；余项保留时等式仍成立')
    eq(fig,.786,gain)
    eq(fig,.730,rf'\quad={product}+W\,{d}\left[{product}\right]',13)
    eq(fig,.663,rf'\quad\quad+\frac{{W^2}}{{2}}\,{d2}\left[{product}\right]+R_3(\mathbf{{r}},\Omega,E,W)',13)
    note(fig,.603,'导数作用于核与 ψ 的乘积，且 W 固定。R₃ 是二阶泰勒余项，具体形式见第 7 页。')
    step(fig,.531,'4. 代回上页的增益减损失积分，按 W 的幂次拆开')
    eq(fig,.469,rf'{left}={integral}\left[{product}-{product}\right]dW',13)
    eq(fig,.400,rf'\quad\quad+{integral}W\,{d}\left[{product}\right]dW',13)
    eq(fig,.328,rf'\quad\quad+\frac{{1}}{{2}}{integral}W^2\,{d2}\left[{product}\right]dW'
       rf'+{integral}R_3(\mathbf{{r}},\Omega,E,W)\,dW',13)
    note(fig,.266,'第一行括号内两项完全相同，所以它们的差为零。第二、三行继续合并：')
    eq(fig,.199,rf'\quad={d}\left[{psi}\,{integral}W\,{kernel}\,dW\right]',13)
    eq(fig,.123,rf'\quad\quad+\frac{{1}}{{2}}{d2}\left[{psi}\,{integral}W^2\,{kernel}\,dW\right]'
       rf'+{integral}R_3(\mathbf{{r}},\Omega,E,W)\,dW',13)
    emit(pdf,fig)

    fig=start('论文式（2）推导：从能损矩到 S 和 T',k+2)
    step(fig,.850,'5. 定义保留的两个能损矩，并继续化简上页最后两行')
    note(fig,.811,
         '在能量区间内部，假定积分与能量导数可以交换。ψ 不依赖 W，可提到 W 积分外；\n'
         '它依赖 E，必须留在能量导数内。在各向同性水中，这两个标量矩与绝对入射方向无关。')
    eq(fig,.707,rf'{rho}\,{S}={integral}W\,{kernel}\,dW',14)
    eq(fig,.636,rf'{rho}\,{T}={integral}W^2\,{kernel}\,dW',14)
    eq(fig,.564,rf'{left}={d}\left[{rho}\,{S}\,{psi}\right]'
       rf'+\frac{{1}}{{2}}{d2}\left[{rho}\,{T}\,{psi}\right]+{integral}R_3(\mathbf{{r}},\Omega,E,W)\,dW',12)
    eq(fig,.501,rf'\quad={rho}\,{d}\left[{S}\,{psi}\right]'
       rf'+\frac{{{rho}}}{{2}}{d2}\left[{T}\,{psi}\right]+{integral}R_3(\mathbf{{r}},\Omega,E,W)\,dW',12)
    eq(fig,.438,rf'\quad\approx{rho}\,{d}\left[{S}\,{psi}\right]'
       rf'+{rho}\,\frac{{1}}{{2}}{d2}\left[{T}\,{psi}\right]\qquad\mathrm{{(2)}}',14)
    note(fig,.383,
         '第二行把与 E 无关的密度 ρ(r) 提到导数外；第三行舍弃余项。右端按乘积法则展开为：')
    eq(fig,.320,rf'{d}(S\psi)=\frac{{\partial S}}{{\partial E}}\,\psi+S\,\frac{{\partial\psi}}{{\partial E}}')
    eq(fig,.253,rf'{d2}(T\psi)=\frac{{\partial^2T}}{{\partial E^2}}\,\psi'
       rf'+2\,\frac{{\partial T}}{{\partial E}}\frac{{\partial\psi}}{{\partial E}}'
       rf'+T\,\frac{{\partial^2\psi}}{{\partial E^2}}')
    note(fig,.188,
         'ρS 是每单位实际路径的平均能损率。ρT 是 W 的二阶原始矩率；在无穷小路径上，\n'
         '平均能损的平方是路径长度的二阶小量，因此 ρT 也等于能损方差的增长率。\n'
         '这就是第 3 页用薄层方差率外推得到 T 的依据。')
    fig.text(.075,.067,'依据：2504.00340v1，式（1）–（2）。上面的推导用于能量区间内部；能量边界通量另行处理。',fontsize=9,color='#49616a')
    emit(pdf,fig)

    fig=start('论文式（2）推导：余项、方向与全角度投影',k+3)
    step(fig,.850,'余项：二阶近似具体舍弃了什么')
    note(fig,.804,'若增益项沿起始能量足够光滑，二阶泰勒余项可写成下式；τ 从 0 到 W，导数始终在固定 W 下计算。')
    product_tau=rf'\sigma_{{i,s}}({pos}E+\tau\to E+\tau-W)\,\psi({pos}E+\tau)'
    eq(fig,.731,rf'R_3(\mathbf{{r}},\Omega,E,W)=\int_0^W\frac{{(W-\tau)^2}}{{2}}'
       rf'\,\frac{{\partial^3}}{{\partial\tau^3}}\left[{product_tau}\right]d\tau',13)
    note(fig,.665,'若继续展开，首个被舍弃的项为下式。单次 W 越大，高阶矩对能损尾部越敏感。')
    eq(fig,.596,rf'\frac{{1}}{{6}}\,{d3}\left[{psi}\,{integral}W^3\,{kernel}\,dW\right]')
    step(fig,.496,'方向：为什么 S、T 不写 Ω，但 ψ 仍依赖 Ω？')
    note(fig,.451,
         '式（1）已经假定电子碰撞只改能量，不改变质子方向，所以增益与损失都使用同一个 Ω。\n'
         '能量展开本身不会消除方向依赖；系数不写 Ω 用的是各向同性。若保留能损与相对偏转的耦合，\n'
         '需要能量与方向的联合碰撞核。重估 T 只改变保留的二阶系数。')
    step(fig,.305,'全角度投影：实际路径换成纵深，漂移项和扩散项同乘一次')
    eq(fig,.235,r'\frac{ds}{dx}=\frac{1}{\mu}=\sqrt{q},\quad q=1+u^2+v^2,\qquad '
       rf'\sqrt{{q}}\left[{rho}\,{d}(S\psi)+\frac{{{rho}}}{{2}}\,{d2}(T\psi)\right]',13)
    note(fig,.166,
         'μ 是方向沿纵深的分量。项目保留完整的路径换算，S 项和 T 项都已乘过一次；\n'
         '单独给 S 再乘一次 1/μ 会重复计入路径增量，不能恢复被舍弃的余项或角能耦合。')
    fig.text(.075,.066,'全角度投影依据：项目《algorithm_for_projected_boltzmann_full》，第 2 节。',fontsize=9,color='#49616a')
    emit(pdf,fig)
    return k+4


def s_projection_pages(pdf,k):
    fig=start('从论文的变量替换推导 1/μ = √q',k)
    fig.text(.075,.846,'第一步：从论文式（6）下面的角变量替换开始。',fontsize=13,color='#0b6470')
    fig.text(.09,.778,r'$u=\frac{\eta}{\mu},\quad v=\frac{\xi}{\mu}\quad(\mu>0)\qquad'
             r'\Longrightarrow\qquad \eta=\mu u,\quad \xi=\mu v\,.$',fontsize=17)
    fig.text(.09,.719,
        '论文的空间坐标是 (x, y, z)，推进轴是 x。Ω = (μ, η, ξ) 是单位方向向量：μ 沿 x，η 沿 y，ξ 沿 z。\n'
        '以前说的 ξ_z 若指沿推进轴的方向余弦，在论文记号下就是 μ。以下始终使用论文的记号。',
        fontsize=11,va='top',linespacing=1.6)
    fig.text(.075,.604,'第二步：代入单位方向向量的归一化条件。',fontsize=13,color='#0b6470')
    fig.text(.09,.541,r'$1=|\Omega|^2=\mu^2+\eta^2+\xi^2=\mu^2+(\mu u)^2+(\mu v)^2=\mu^2(1+u^2+v^2)\,.$',fontsize=16)
    fig.text(.09,.462,r'$q:=1+u^2+v^2\qquad\Longrightarrow\qquad \mu^2q=1\qquad'
             r'\Longrightarrow\qquad \frac{1}{\mu^2}=q\,.$',fontsize=17)
    fig.text(.09,.403,'开平方先得到 1/|μ| = √q。这里是前向输运，μ > 0，所以 |μ| = μ，取正根。',fontsize=11)
    fig.text(.09,.327,r'$\frac{1}{\mu}=\sqrt{q}=\sqrt{1+u^2+v^2},\qquad'
             r'\Omega=\mu(1,u,v)=\frac{(1,u,v)}{\sqrt{q}}\,.$',fontsize=17)
    fig.text(.09,.250,
        '沿深度轴入射时 u = v = 0，故 q = 1、μ = 1。斜入射时 u、v 至少有一个不为零，故 q > 1、μ < 1。\n'
        '这是方向坐标变换的精确恒等式。到这里还没有引入路径长度 s，也没有使用小角度近似。',
        fontsize=11,va='top',linespacing=1.6)
    fig.text(.075,.072,'依据：2504.00340v1 式（1）、式（6）下方的变量替换及附录 A.4。',fontsize=9,color='#49616a')
    emit(pdf,fig)

    fig=start('s 是质子走过的实际路程，x 是沿深度轴的坐标',k+1)
    fig.text(.075,.848,
        '从所选起点沿质子轨迹量弧长，记为 s，单位 cm。走过一小段实际路程 ds，质子沿当地方向 Ω 移动。\n'
        'dx 只是这段位移在 x 轴上的投影。方向随散射改变时，下面的关系逐段成立。',
        fontsize=11,va='top',linespacing=1.6)
    fig.text(.09,.721,r'$ds=\sqrt{dx^2+dy^2+dz^2},\qquad d\mathbf{r}=(dx,dy,dz)=\Omega\,ds'
             r'=\frac{(1,u,v)}{\sqrt{q}}\,ds\,.$',fontsize=16)
    fig.text(.09,.632,r'$dx=\mu\,ds,\quad dy=\eta\,ds,\quad dz=\xi\,ds\qquad\Longrightarrow\qquad'
             r'\frac{ds}{dx}=\frac{1}{\mu}=\sqrt{q}\,.$',fontsize=16)
    fig.text(.09,.560,'例如粒子斜着走，方向与 x 轴夹角为 60°：μ = 0.5，深度增加 1 cm 时，实际走了 2 cm。',fontsize=11)
    fig.text(.075,.487,'代入论文式（6）：用 x 作推进变量，要把输运方程两边同除以 μ。',fontsize=13,color='#0b6470')
    fig.text(.09,.411,r'$\frac{1}{\mu}\left(\mu\partial_x+\eta\partial_y+\xi\partial_z\right)\psi'
             r'=\left(\partial_x+\frac{\eta}{\mu}\partial_y+\frac{\xi}{\mu}\partial_z\right)\psi'
             r'=\left(\partial_x+u\partial_y+v\partial_z\right)\psi\,.$',fontsize=15)
    fig.text(.09,.308,r'$\frac{1}{\mu}\left[\rho(\mathbf{r})\frac{\partial}{\partial E}(S(\mathbf{r},E)\psi)'
             r'+\frac{\rho(\mathbf{r})}{2}\frac{\partial^2}{\partial E^2}(T(\mathbf{r},E)\psi)\right]'
             r'=\rho(\mathbf{r})\sqrt{q}\,\frac{\partial}{\partial E}(S(\mathbf{r},E)\psi)'
             r'+\frac{\rho(\mathbf{r})\sqrt{q}}{2}\,\frac{\partial^2}{\partial E^2}(T(\mathbf{r},E)\psi)\,.$',fontsize=12)
    fig.text(.09,.232,
        '式（2）的 S 和 T 原先按每单位实际路程计。改成每单位纵深时，两项同乘一次 ds/dx。\n'
        '对能量 E 求偏导时方向固定，所以 √q 在导数外。这个因子只换算路程与纵深，并未修改材料系数。',
        fontsize=11,va='top',linespacing=1.6)
    fig.text(.075,.072,'依据：2504.00340v1 式（2）及式（6）的空间输运项。',fontsize=9,color='#49616a')
    emit(pdf,fig)

    components=(('primary_continuous','初级连续 IDD'),('total_eq108_109','PCG 总 IDD'))
    status=json.loads((S_TEST/'status.json').read_text())
    assert status['complete'] and status['valid'] and tuple(status['angles'])==ANG
    with (S_TEST/'metrics.csv').open(newline='') as f:
        values={(int(r['angle']),r['component'],r['variant']):r for r in csv.DictReader(f)}
    rows=[]
    for key,label in components:
        for n in ANG:
            base,test=(values[n,key,v] for v in ('baseline','extra_S_inv_mu'))
            transition=lambda field: f'{float(base[field]):.3f} → {float(test[field]):.3f}'
            rows.append([label,f'{n} × {n}',*(transition(field) for field in
                        ('raw_peak_MeV_per_cm','mae_pp','rmse_pp','raw_mae_MeV_per_cm'))])
    fig=start('独立试验：仅给 S 推进项再乘一次 1/μ',k+2)
    fig.text(.075,.842,
        'Water230，0–40 cm，2000 深度步、500 能群、横向 14 × 14；保留初级、次级和横向输运。\n'
        '改动同时作用于初级和次级的严格能量推进；T、损失项、次级出生源及剂量计分都沿用基线。',
        fontsize=11,va='top',linespacing=1.6)
    fig.text(.085,.708,r'$\rho(\mathbf{r})\sqrt{q}\,\frac{\partial}{\partial E}(S(\mathbf{r},E)\psi)'
             r'\quad\longrightarrow\quad\rho(\mathbf{r})q\,\frac{\partial}{\partial E}(S(\mathbf{r},E)\psi)$',fontsize=15)
    table(fig.add_axes([.075,.403,.85,.253]),
          ['分量','角网格','原始峰高\n(MeV/cm)','峰归一 MAE\n(百分点)','峰归一 RMSE\n(百分点)','原始 MAE\n(MeV/cm)'],
          rows,[.17,.10,.18,.18,.18,.19],fs=9.5)
    fig.text(.075,.368,
        '表中为基线 → 试验；误差相对 FLUKA，在同一组 2000 个深度点计算，不作深度平移。\n'
        '峰归一误差先截除负值，各曲线按自己的原生峰归一，再将 FLUKA 插值到计算网格。',
        fontsize=10,va='top',linespacing=1.6)
    fig.text(.075,.259,
        '两档总峰均降低，初级连续 IDD 的归一误差均改善；总 IDD 的 11 × 11 归一 RMSE 反而增加。\n'
        '加因子后由 11 加密到 21，总 IDD 的峰归一 MAE / RMSE 仍从 0.672 / 1.080 增至 0.988 / 1.421。\n'
        '额外因子等价于让每单位实际路径的 S 依赖束轴方向，且未同步改计分。这是敏感性对照。',
        fontsize=10.5,va='top',linespacing=1.6)
    fig.text(.075,.08,'数据：verification/figure9/water230_S_inv_mu_test/metrics.csv；不用未进入实际推进的早期尝试。',
             fontsize=9,color='#49616a')
    emit(pdf,fig)

    curves=csvdata(S_TEST/'idd_curves.csv')
    np.testing.assert_allclose(curves['depth_cm'],X,atol=2e-11,rtol=0)
    fig=start('S 额外因子试验：绝对 IDD 全程和峰区',k+3)
    for i,n in enumerate(ANG):
        for j,(key,label) in enumerate(components):
            ax=fig.add_axes([.087+j*.46,.516-i*.394,.394,.300])
            inset=ax.inset_axes([.22,.21,.39,.43]); inset.tick_params(labelsize=6)
            for col,name,color,ls in [('FLUKA','FLUKA','black','--'),(f'baseline_{n}','基线','#767676',':'),
                                      (f'extra_S_inv_mu_{n}','S 再乘 1/μ',COL[n],'-')]:
                y=curves[f'{key}_{col}_raw']
                ax.plot(X,y,ls,color=color,lw=1.35,label=name)
                inset.plot(X,y,ls,color=color,lw=1)
            ax.set(xlim=(0,40),title=f'{n} × {n} · {label}',xlabel='深度 (cm)',ylabel='IDD (MeV/cm)')
            inset.set(xlim=(30.5,34.3),ylim=(0,23))
            ax.grid(alpha=.2); inset.grid(alpha=.15); ax.legend(loc='upper left',fontsize=8)
    emit(pdf,fig)
    return k+4


def curve_page(pdf,k,case,curves,fx,ref,relative):
    fig=start(LABELS[case]+'：'+('各自峰归一的 IDD' if relative else '绝对 IDD'),k)
    for i,n in enumerate(ANG):
        for j,f in enumerate(FIELDS):
            ax=fig.add_axes([.085+j*.46,.50-i*.38,.40,.29]); norm=lambda y:100*normalized(y) if relative else y
            y0=norm(curves[n,'historical'][f]); yf=norm(ref[f]); ax.plot(fx,yf,'k--',lw=1.05,label='FLUKA 局部沉积')
            ax.plot(X,y0,color='.55',lw=1.9,label=HIST)
            y1=None
            if (n,'baseline') in curves:
                y1=norm(curves[n,'baseline'][f]);ax.plot(X,y1,':',color='#526f9a',lw=.9,label=LABELS['baseline'])
            if (n,case) in curves:
                y=norm(curves[n,case][f]); ax.plot(X,y,color=COL[n],lw=1.4,label=LABELS[case])
            else:
                ax.text(.54,.27,'此算例待完成',color='#9a492e',transform=ax.transAxes,ha='center')
            ax.set(xlabel='深度 (cm)',ylabel='峰归一 IDD (%)' if relative else 'MeV/cm/入射质子',xlim=(0,40),
                   title=f'{n} × {n} · '+FIELDS[f]);ax.grid(alpha=.20);ax.legend(fontsize=7.5,loc='upper left')
            if not relative:
                ins=ax.inset_axes([.17,.24,.40,.36]);ins.plot(fx,yf,'k--',lw=.85);ins.plot(X,y0,color='.55',lw=1.)
                if (n,case) in curves: ins.plot(X,y,color=COL[n],lw=1.)
                ins.set(xlim=(30.7,34.3)); xlim=(fx>=30.7)&(fx<=34.3);ylim=max(np.max(yf[xlim]),np.max(y0[(X>=30.7)&(X<=34.3)]))
                if y1 is not None:
                    ins.plot(X,y1,':',color='#526f9a',lw=.85)
                    ylim=max(ylim,np.max(y1[(X>=30.7)&(X<=34.3)]))
                if (n,case) in curves:ylim=max(ylim,np.max(y[(X>=30.7)&(X<=34.3)]))
                ins.set_ylim(0,ylim*1.07);ins.tick_params(labelsize=6);ins.grid(alpha=.18)
    emit(pdf,fig)


def refinement_page(pdf,k,curves,fx,ref,relative):
    fig=start('11×11 与 21×21 叠图：'+('各自峰归一' if relative else '绝对 IDD'),k)
    convert=lambda y:100*normalized(y) if relative else y
    for i,case in enumerate(LABELS):
        for j,f in enumerate(FIELDS):
            a=fig.add_axes([.085+.46*j,.50-.38*i,.40,.29]);a.axvspan(0,6,color='#e3eff2',alpha=.45)
            a.plot(fx,convert(ref[f]),'k--',lw=1,label='FLUKA')
            for n in ANG:
                a.plot(X,convert(curves[n,case][f]),color=COL[n],lw=1.25,label=f'{n} × {n}')
            a.set(xlim=(0,40),title=LABELS[case]+' · '+FIELDS[f],xlabel='深度 (cm)',
                  ylabel='峰归一 (%)' if relative else 'MeV/cm/入射质子')
            a.grid(alpha=.17);a.legend(loc='upper left',fontsize=7.5,ncol=3)
    emit(pdf,fig)


def metric_pages(pdf,k,rows,peaks,windows):
    data={(v['component'],v['case'],v['angle'],v['comparison'],v['region'],v['unit']):v for v in rows}
    cases=[('historical',HIST),*LABELS.items()]
    for f,title in FIELDS.items():
        fig=start(title+'：全局与平台 MAE / RMSE',k);k+=1
        for j,(unit,label) in enumerate([('absolute','绝对剂量（MeV/cm/入射质子）'),('peak_normalized_pp','各自峰归一（百分点）')]):
            y=.80-j*.34
            fig.text(.075,y+.038,label,fontsize=13,color='#0b6470')
            def pair(case,n,kind,reg):
                r=data.get((f,case,n,kind,reg,unit));return f"{r['MAE']:.4f} / {r['RMSE']:.4f}" if r else '—'
            items=[]
            for case,name in cases:
                for n in ANG:
                    items.append([name,str(n)+' × '+str(n),*(pair(case,n,'vs FLUKA',r) for r in ('global','plateau')),
                    *(pair(case,'11 to 21','self',r) if n==21 else '—' for r in ('global','plateau'))])
            table(fig.add_axes([.075,y-.245,.85,.245]),['配置','角网格','对 FLUKA：全局','对 FLUKA：平台',
                                                        '11→21 自差：全局','11→21 自差：平台'],items,
                  [.18,.10,.18,.18,.18,.18],fs=8.5)
        a=windows[f];fig.text(.075,.155,
           f"全局使用 0–40 cm 的 {a['global']} 个 PCG 深度点；平台沿用项目口径：0 < x < {a['end_cm']:g} cm，"
           f"且 FLUKA > 其峰值的 10%（{a['plateau']} 点）。",fontsize=9.5)
        fig.text(.075,.110,
            'FLUKA 原始剂量由 GeV 转为 MeV，再插值到 PCG 网格；无深度平移。绝对误差保留带符号计分。\n'
            '峰归一按各曲线自身峰值（先截负再归一；FLUKA 先归一再插值）。自差是同一配置的两档网格互比。',
            fontsize=9.5,va='top',linespacing=1.55)
        emit(pdf,fig)
    fig=start('峰高与峰位：原 PCG、旧 T 与新 T',k)
    d={(r['case'],r['angle'],r['component']):r for r in peaks}
    items=[]
    for case,title in [('FLUKA','FLUKA'),('historical',HIST),*LABELS.items()]:
        for n in ((None,) if case=='FLUKA' else ANG):
            it=[title,f'{n} × {n}' if n else '—']
            for f in FIELDS:
                v=d.get((case,n,f));it.extend([f"{v['peak']:.5f}",f"{v['peak_depth_cm']:.3f}"] if v else ['—','—'])
            items.append(it)
    table(fig.add_axes([.075,.31,.85,.5]),['配置','网格','初级峰高','初级峰位 cm','总峰高','总峰位 cm'],items,
          [.24,.12,.16,.16,.16,.16],fs=10)
    def excess(case,n,f):
        return 100*(d[case,n,f]['peak']/d['FLUKA',None,f]['peak']-1)
    first,total=FIELDS
    for i,n in enumerate(ANG):
        if ('t_only',n,first) in d and ('baseline',n,first) in d:
            line=(f'{n} × {n} 换 T 后：初级连续峰相对 FLUKA 的偏差由 {excess("baseline",n,first):+.1f}% '
                  f'变为 {excess("t_only",n,first):+.1f}%；总峰由 {excess("baseline",n,total):+.1f}% '
                  f'变为 {excess("t_only",n,total):+.1f}%。')
        else:
            line=f'{n} × {n} 的新 T 峰高尚未验证；目前不能评估新 T 对两档网格峰高变化的影响。'
        fig.text(.075,.263-i*.038,line,fontsize=10.5,color='#0b6470')
    fig.text(.075,.161,
        '峰高单位：MeV/cm/入射质子。峰位取自各自计分网格，无深度平移；PCG 总计分与 FLUKA 局部沉积定义有差别。\n'
        'T 输入表与测量说明：verification/figure9/measured_T_repair/fine_water_T/。',
        fontsize=10,va='top',linespacing=1.6)
    emit(pdf,fig)


def collision_source_pages(pdf,k):
    footer='Water230 · 输运方程补充 · 初级非弹性移除与次级出生源'

    def sub(fig,y,text):
        fig.text(.075,y,text,fontsize=13,color='#0b6470')

    def eq(fig,y,text,size=15):
        fig.text(.09,y,f'${text}$',fontsize=size,va='center')

    def note(fig,y,text):
        fig.text(.09,y,text,fontsize=11,va='top',linespacing=1.55)

    fig=start('式（0.1）：原始次级出生源与 101 联合源',k,footer)
    sub(fig,.848,'1. 原式右端最后一个正的三重积分：把初级分布映射为次级源')
    eq(fig,.754,r'Q_s^{\mathrm{old}}(\mathbf{r},u,v,E)='
       r'\int_{-2}^{2}\!\int_{-2}^{2}\!\int_E^\infty'
       r'\sigma_{c,s}(\mathbf{r},u^\prime,v^\prime,E^\prime\to u,v,E)'
       r'\,\frac{\widetilde{\psi}_p(\mathbf{r},u^\prime,v^\prime,E^\prime)}{q^\prime}'
       r'\,dE^\prime\,dv^\prime\,du^\prime .',13)
    note(fig,.672,'原式用单一分布记号；项目拆成初级和次级后，三重积分读取初级分布，结果加入次级方程。\n'
         '带撇号的是入射方向与能量；不带撇号的是出生方向与能量。它是输运源，不是局部剂量。')
    sub(fig,.539,'2. 换成 FLUKA 101 联合出生核：保留积分结构与输入端几何权重')
    eq(fig,.449,r'Q_s^{101}(\mathbf{r},u,v,E)='
       r'\int_{\mathcal{U}_{\mathrm{GPU}}}\!\int_{E_{\min}}^{E_{\max}}'
       r'K_{101}^{\mathrm{keep}}(\mathbf{r},u^\prime,v^\prime,E^\prime\to u,v,E)'
       r'\,\frac{\widetilde{\psi}_p(\mathbf{r},u^\prime,v^\prime,E^\prime)}{q^\prime}'
       r'\,dE^\prime\,du^\prime\,dv^\prime .',13)
    note(fig,.364,'题图的输入角域为 [−2, 2]²；这批 GPU 对照使用 [−1, 1]²、1–260 MeV。新表遍历输入能群，\n'
         '实际哪些入射群向某个输出群供源由核表决定。保留初级 101 直接产生的质子；只注入出生动能至少\n'
         '1 MeV、向前且落在投影角域的部分。低能、反向或域外出生不注入，也不重新分配其份额。')
    eq(fig,.192,r'q^\prime=1+(u^\prime)^2+(v^\prime)^2,\qquad'
       r'f_p\,d\Omega^\prime=\sqrt{q^\prime}\,\widetilde{\psi}_p\,d\Omega^\prime'
       r'=\frac{\widetilde{\psi}_p}{q^\prime}\,du^\prime\,dv^\prime .',14)
    note(fig,.116,'依据：《algorithm_for_projected_boltzmann_full》式（0.1）、第 5.2 节与式（111a）–（111e）。')
    emit(pdf,fig)

    fig=start('为什么初级移除用 101：按原初级轨迹是否终止计数',k+1,footer)
    sub(fig,.848,'1. 核非弹性 101 和核弹性 100 在初级方程中的作用不同')
    note(fig,.797,'Water230 轨迹核查中，原初级质子在 ICODE 100 后仍可继续输运，未观察到原初级在 ICODE 101 后\n'
         '继续穿越。将 101 计作初级类的移除，与这里的初级定义一致。若把 100 也记作损失，就必须把散射后\n'
         '仍存活的初级作为增益加回。原方程的 σc,t 是灾变碰撞损失系数，并非按定义就等于 σ101。')
    sub(fig,.617,'2. 用真实路程作分母，再用原有的 √q 换算为每单位纵深的率')
    eq(fig,.533,r'\widehat{\sigma}_{101}(B)=\frac{N_{101}^{(w)}(B)}{L_p^{(w)}(B)}'
       r'=\frac{\sum_{j\in\mathcal{E}_{101}(B)}w_j}'
       r'{\sum_i w_i\int_{\mathrm{track}\,i}\mathbf{1}_{B}(E_i(s))\,ds}'
       r'\qquad [\mathrm{cm}^{-1}]',14)
    note(fig,.432,'B 是初级能箱，j 枚举碰撞前能量落入 B 的初级 101 事件，i 枚举原初级轨迹；w 为对应统计权重。\n'
         'L 是原初级在 B 内的累计加权实际路程，s 为路径弧长。可靠箱中心之间插值，覆盖区间外保留旧表。')
    eq(fig,.322,r'-\sqrt{q}\,\sigma_{c,t}(\mathbf{r},E)\,\widetilde{\psi}_p'
       r'\quad\longrightarrow\quad-\sqrt{q}\,\sigma_{101}(\mathbf{r},E)\,\widetilde{\psi}_p,'
       r'\qquad \frac{ds}{dx}=\sqrt{q}.',15)
    note(fig,.245,'只换初级损失的系数；投影因子 √q 和次级损失不变。σ101 已经是材料内每厘米的宏观率，\n'
         '不再乘材料密度。一次 101 即使没有产出任何符合筛选条件的质子，也会计为一次初级移除。\n'
         '初级被移除不意味着其全部动能沉积在碰撞位置；出生质子在各自后续轨迹上产生连续剂量。')
    note(fig,.112,'依据：original_equation_input_audit/README.md 与 Water230 初级移除率对照记录。')
    emit(pdf,fig)

    fig=start('101 联合出生核：如何从 FLUKA 样本写成 GPU 源',k+2,footer)
    sub(fig,.847,'1. 对每个输入能窗统计：一个反应可贡献零个、一个或多个直接出生质子')
    eq(fig,.760,r'K_{b,g,g^\prime}=\frac{\sum_{h\,\in\,\mathcal{B}(b,g;g^\prime)}w_h}{L_p^{(w)}(B_{g^\prime})},'
       r'\qquad E_{h,\mathrm{map}}=E_{g^\prime}\,\frac{E_{h,\mathrm{out}}}{E_{h,\mathrm{in}}}.',14)
    note(fig,.675,'g′ 是入射能群，B 是以它为中心的九群能窗（到边界截短）；g 是出生能群，b 是相对散射角环带。\n'
         'h 枚举该入射窗内由初级 101 直接产生的新质子。将子／母能量比乘以入射群中心后确定 g，\n'
         '低于 1 MeV 的样本不进入转移表。同一环带内按均匀立体角积分，再投影到输出角节点。')
    sub(fig,.510,'2. 实际离散源：出生表乘角转移矩阵，再对全部输入群和角点求和')
    eq(fig,.433,r'Q_{s,g,m}^{(1)}=\sum_b\sum_{g^\prime,m^\prime}K_{b,g,g^\prime}\,'
       r'A_{b,m^\prime,m}\,\overline{\widetilde{\psi}_{p,g^\prime,m^\prime}^{(1)}},'
       r'\qquad A_{b,m^\prime,m}=P_{b,m^\prime,m}\,\frac{\mu_{m^\prime}^2}{\mu_m^3},'
       r'\qquad\mu_m=q_m^{-1/2}.',13)
    note(fig,.356,'m′、m 分别是输入和输出角节点；P 是环带内落到 m 的份额，域外不回填。上划线表示半步两端的\n'
         '非负初级常数模态取均值；次级出生只注入常数模态。角矩阵已含入射路程权重和输出角测度，\n'
         'GPU 应用时不另乘 √q。K 已按实际初级路径归一，所以也不另乘 σ101。')
    note(fig,.189,'σ101 统计的是初级反应次数／实际路程；K 统计的是各出生箱内的新质子数／实际路程。\n'
         '原次级源改成联合源时，出生率、能谱和角分布同时更新；出生后的次级输运保持不变。')
    note(fig,.105,'实现：build_water230_joint_source.py（构表）与 joint_birth_source.cuh（GPU 乘法）。')
    emit(pdf,fig)


def material_case_source_integral_page(pdf,k):
    fig=start('Water100、Bone100、Bone230：101 源积分与构表公式',k,
              '当前材料算例 · 连续形式 · 初级 101 直接次级质子源')
    fig.text(.075,.849,'1. 替换式（0.1）中含 σc,s 的正源项，加入次级方程右端',fontsize=13,color='#0b6470')
    fig.text(.088,.779,r'$Q_s^{(M)}(\mathbf{r},u,v,E)='
             r'\int_{-1}^{1}\!\int_{-1}^{1}\!\int_{1\,\mathrm{MeV}}^{260\,\mathrm{MeV}}'
             r'K_{101}^{(M),\mathrm{keep}}(u_0,v_0,E_0\!\to\!u,v,E)'
             r'\,\frac{\widetilde{\psi}_p(\mathbf{r},u_0,v_0,E_0)}'
             r'{1+u_0^2+v_0^2}\,dE_0\,dv_0\,du_0\,.$',fontsize=16,va='center')
    fig.text(.09,.708,'带下标 0 的是初级入射变量，无下标的是次级出生变量。积分读取全部存活初级；入射能量积分范围是 1–260 MeV。\n'
             '分母的倒数是原式的输入端投影权重。Water100 用水核，Bone100 和 Bone230 共用骨核。',
             fontsize=10.5,va='top',linespacing=1.42)
    fig.text(.075,.623,'2. 从每单位转角余弦的产额密度，得到每单位立体角的出生核',fontsize=13,color='#0b6470')
    fig.text(.09,.565,
             r'$K_{101}^{(M),\mathrm{keep}}(u_0,v_0,E_0\!\to\!u,v,E)='
             r'\frac{\mathbf{1}_{\mathrm{keep}}(E,\Omega)}{2\pi}\,'
             r'k_{101}^{(M)}(E_0;E,c),\qquad c=\Omega_0\!\cdot\!\Omega\,.$',
             fontsize=14.5,va='center')
    fig.text(.09,.510,
             '绕入射方向的方位角取均匀分布，因此除以 2π。保留函数只在 1–260 MeV、向前且 |u|、|v| ≤ 1 时为 1。\n'
             '角域外出生不回填。表已含出生率，不再乘初级损失率 σ101。',
             fontsize=10.5,va='top',linespacing=1.42)
    fig.text(.075,.429,'3. 从 FLUKA 估计 k：加权出生数 ÷ 加权初级路程 ÷ 出生箱宽',fontsize=13,color='#0b6470')
    fig.text(.09,.360,
             r'$\widehat{k}_{101}^{(M)}(E_0;E,c)='
             r'\frac{\sum_{h\in\mathcal{D}_{101}^{(M)}}w_h\,'
             r'\mathbf{1}_{B_0}(E_{h,\mathrm{in}})\,\mathbf{1}_{B_E}(E_h^*)\,\mathbf{1}_{B_c}(c_h)}'
             r'{L_p^{(M,w)}(B_0)\,\Delta E\,\Delta c},\qquad (E,c)\in B_E\times B_c\,.$',
             fontsize=14,va='center')
    fig.text(.09,.271,
             r'$L_p^{(M,w)}(B_0)=\sum_i\int_{\mathrm{track}\,i}w_i(s)\,\mathbf{1}_{B_0}(E_i(s))\,ds,'
             r'\qquad E_h^*=\overline{E}_0\,\frac{E_{h,\mathrm{out}}}{E_{h,\mathrm{in}}},'
             r'\qquad c_h=\Omega_{h,\mathrm{in}}\!\cdot\!\Omega_{h,\mathrm{out}}\,.$',
             fontsize=13,va='center')
    fig.text(.09,.207,
             'h 枚举初级 101 直接产生的新质子，wₕ 为其权重。B₀ 是以 E₀ 所在能群为中心的九群窗（端点截短）；\n'
             '以群中心重映射出生能量。出生能箱 Bₑ 宽 ΔE = 0.518 MeV，转角余弦箱 Bc 宽 Δc = cos θ低 − cos θ高。\n'
             '分母计入所有原初级轨迹在 B₀ 内的加权实际路程，包括没有发生 101 的轨迹；无采样路程则令该核为 0。\n'
             '因此 k 是箱平均密度，单位为每厘米、每 MeV（c 无量纲），不归一到 1。表存的是对输出箱积分后的产额。',
             fontsize=10.5,va='top',linespacing=1.44)
    emit(pdf,fig)


def coefficient_provenance():
    base,_=checked_input(); command=base['command']; data=Path(command[command.index('--data')+1])
    old=np.loadtxt(data/'cross_total.txt'); new=np.loadtxt(RATE); e=1+(np.arange(500)+.5)*.518
    rate_path=RATE.parent.parent/'event_rates.csv'
    rate=csvdata(rate_path)
    valid=(rate['Elo']>=11)&(rate['events']>=200)
    knots=rate['energy_MeV'][valid]; overlap=(e>=knots[0])&(e<=knots[-1]); expected=old.copy()
    expected[overlap]=np.interp(e[overlap],knots,rate['rate'][valid]);np.testing.assert_allclose(new,expected,rtol=1e-14,atol=0)
    return dict(old_sigma_sha256=digest(data/'cross_total.txt'),new_sigma_sha256=digest(RATE),
                t_table_sha256=digest(TABLE),sigma_event_rate_sha256=digest(rate_path),
                t_nodes_sha256=digest(TABLE.parent/'T_energy_nodes.csv'))


def make_report():
    OUTDIR.mkdir(exist_ok=True);style()
    curves,p=read_runs(); x,ref,h=reference();rows,peaks,windows=numbers(curves,x,ref)
    coefficients_hash=coefficient_provenance()
    name=OUTDIR/'water230_sigma101_T_idd.pdf'; tmp=name.with_suffix('.tmp.pdf')
    pdf_curves={key:y for key,y in curves.items() if key[1] in PDF_CASES}
    pdf_rows=[r for r in rows if r['case'] in PDF_CASES]
    pdf_peaks=[r for r in peaks if r['case'] in (*PDF_CASES,'FLUKA')]
    with PdfPages(tmp,metadata={'Title':'Water230: Energy-loss straggling T, longitudinal projection, and IDD'}) as pdf:
        cover(pdf,pdf_curves)
        t_coefficients(pdf)
        t_estimation_page(pdf)
        k=eq2_derivation_pages(pdf,4)
        k=s_projection_pages(pdf,k)
        curve_page(pdf,k,'t_only',pdf_curves,x,ref,False)
        curve_page(pdf,k+1,'t_only',pdf_curves,x,ref,True)
        k+=2
        if all((n,c) in pdf_curves for n in ANG for c in LABELS):
            for relative in (False,True):
                refinement_page(pdf,k,pdf_curves,x,ref,relative)
                k+=1
        metric_pages(pdf,k,pdf_rows,pdf_peaks,windows)
        collision_source_pages(pdf,k+3)
        material_case_source_integral_page(pdf,k+6)
    tmp.replace(name)
    result=dict(complete=all((n,c) in curves for n in ANG for c,*_ in CASES),runs=p,
                fluka_sha256=h,coefficients=coefficients_hash,metrics=rows,peaks=peaks,windows=windows)
    for field,value in (('metrics',rows),('peaks',peaks)):
        with (OUTDIR/(field+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(value[0]));w.writeheader();w.writerows(value)
    (OUTDIR/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(name, 'complete='+str(result['complete']), 'verified_curves='+str(len(curves)),flush=True)
    return result['complete']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--watch',type=int,help='refresh when the specified run driver finishes another case')
    args=p.parse_args()
    previous=None
    while True:
        latest=tuple(sorted((str(p),p.stat().st_mtime_ns) for p in OUT.glob('angle*/**/status.json')))
        if latest!=previous:
            if make_report():return
            previous=latest
        if args.watch is None:return
        if not Path(f'/proc/{args.watch}').exists():
            raise SystemExit(0 if make_report() else 'Run driver exited before the full matrix was verified; see driver.log')
        time.sleep(20)


if __name__=='__main__':main()
