"""Full water230 primary/secondary run on a center-clustered angular mesh."""
import argparse,json,os,shutil,subprocess,time
import numpy as np
from run_angle_peak_nonuniform import OUT as PROTOTYPE
from run_low_energy_stopping_audit import ROOT,BASELINE,digest,write
OUT=ROOT/'water230_nonuniform_full_angle41'


def prepare():
    OUT.mkdir(exist_ok=True);source=OUT/'source'
    if not source.exists():
        shutil.copytree(PROTOTYPE/'source',source)
        p=source/'src/angle_diffusion.cu';s=p.read_text()
        a=s.index('__device__ double projectedQDevice(');b=s.index('\nvoid uploadProjectedAngularGeometry',a)
        s=s[:a]+'''__device__ double nonuniform_q_cache[4096];
__device__ double nonuniform_area_cache[4096];
__device__ double projectedQDevice(int a){return nonuniform_q_cache[a];}
__device__ double angleMeshAreaRatioDevice(int a){return nonuniform_area_cache[a];}
'''+s[b:]
        anchor='    const ProjectedAngularDeviceGeometry geometry{nom, nmu, du, dv, angleMeshAlpha()};'
        assert s.count(anchor)==1
        s=s.replace(anchor,anchor+'''
    std::vector<double> q(nom*nmu),area(nom*nmu);
    for(int a=0;a<nom*nmu;++a){
        double u=angleMeshNode(a%nom+1,nom,du),v=angleMeshNode(a/nom+1,nmu,dv);
        q[a]=1.+u*u+v*v;area[a]=angleMeshAreaRatio(a,nom,nmu,du,dv);
    }
    FM_CUDA_CHECK(cudaMemcpyToSymbol(nonuniform_q_cache,q.data(),q.size()*sizeof(double)));
    FM_CUDA_CHECK(cudaMemcpyToSymbol(nonuniform_area_cache,area.data(),area.size()*sizeof(double)));
''');p.write_text(s)
        p=source/'src/bfpm_solver.cu';s=p.read_text()
        # Primary-only moment captures are unnecessary in coupled path; disable explicitly.
        s=s.replace('    angleAuditCapture(F_state,','    if(std::getenv("BFPN_FULL_MODEL_CAPTURE"))angleAuditCapture(F_state,')
        s=s.replace('F == d_F.data() && phys.no_spatial_clipping','phys.no_spatial_clipping')
        # The source matrix stores conditional outgoing-cell probabilities. Construct
        # using physical outgoing areas, then convert probabilities to nodal densities.
        anchor='    std::vector<double> angles(n_angle * n_angle, 0.0);'
        assert s.count(anchor)==1
        s=s.replace(anchor,'''    std::vector<double> angle_area(n_angle);
    for(int a=0;a<n_angle;++a)angle_area[a]=angleMeshAreaRatio(a,grid.Nom,grid.Nmu,grid.du,grid.dv);
    if(!phys.secondary_angle_kernel_path.empty() || phys.legacy_secondary_angle_kernel)
        throw std::runtime_error("Nonuniform full model uses native forward conditional P2 only");
'''+anchor)
        a=s.index('        } else for (int in = 0; in < n_angle; ++in) {');b=s.index('\n        for (int out = 0; out < n_angle; ++out) {\n            h_ker_v_col_ptr',a)
        part=s[a:b]
        anchor='            double neighbour_m2_deg2 = 0.0;'
        part=part.replace(anchor,'''            std::array<double,4> neighbour_weights{};
            double weight_sum=0.;
            for(int k=0;k<neighbour_count;++k){
                const int out=neighbours[k];
                const double distance=std::abs(h_omega[2*out]-in_y)+std::abs(h_omega[2*out+1]-in_z);
                neighbour_weights[k]=angleMeshAlpha()==0.?1.:1./distance;
                weight_sum+=neighbour_weights[k];
            }
            for(int k=0;k<neighbour_count;++k)neighbour_weights[k]/=weight_sum;
'''+anchor)
        part=part.replace('neighbour_m2_deg2 += theta * theta;', 'neighbour_m2_deg2 += neighbour_weights[index] * theta * theta;')
        part=part.replace('                neighbour_m2_deg2 /= neighbour_count;', '                // weights already normalized')
        part=part.replace('neighbour_mass / neighbour_count','neighbour_mass * neighbour_weights[index]')
        part=part.replace('std::pow(1.0 + in_y * in_y + in_z * in_z, -1.5);','std::pow(1.0 + in_y * in_y + in_z * in_z, -1.5) * angle_area[out];')
        s=s[:a]+part+s[b:]
        anchor='                const double value = h_ker_v_matrix[static_cast<size_t>(in) * n_angle + out];'
        assert s.count(anchor)==1
        s=s.replace(anchor,'''                const double probability=h_ker_v_matrix[static_cast<size_t>(in) * n_angle + out];
                const double value=probability*angle_area[in]/angle_area[out];''')
        # Write independent host-auditable sparse geometry/source payload when requested.
        anchor='    d_ker_v_col_ptr.copyFromHost(h_ker_v_col_ptr.data(), h_ker_v_col_ptr.size());'
        s=s.replace(anchor,'''    if(std::getenv("BFPN_DUMP_NONUNIFORM_SOURCE")){
        auto dump=[](const char* name,const auto& v){std::ofstream f(name,std::ios::binary);f.write((const char*)v.data(),v.size()*sizeof(v[0]));};
        dump("angle_source_ptr.bin",h_ker_v_col_ptr);dump("angle_source_idx.bin",h_ker_v_in_idx);
        dump("angle_source_values.bin",h_ker_v_sparse_values);dump("angle_area_ratio.bin",angle_area);
        dump("angle_physical_nodes.bin",h_omega);
    }
'''+anchor)
        # UV outputs are unused here; update their coordinate labels nonetheless.
        s=s.replace('-0.5*grid.Lu+(i+1)*grid.du','angleMeshNode(i+1,grid.Nom,grid.du)').replace('-0.5*grid.Lv+(j+1)*grid.dv','angleMeshNode(j+1,grid.Nmu,grid.dv)')
        p.write_text(s)
        for name in ('angle_diffusion.cu','bfpm_solver.cu'):
            diff=subprocess.run(['diff','-u',str(PROTOTYPE/'source/src'/name),str(source/'src'/name)],capture_output=True,text=True)
            assert diff.returncode==1;(OUT/(name+'.patch')).write_text(diff.stdout)
    p=source/'src/bfpm_solver.cu';s=p.read_text()
    s=s.replace('            d_full_secondary_source.allocate(total_size);',
        '            if(phys.projected_source_weak_form) d_full_secondary_source=DeviceArray<double>(d_primary_stage_F.data(),total_size);\n            else d_full_secondary_source.allocate(total_size);')
    s=s.replace('size_t estimated = 9*one_phase_array;', 'size_t estimated = (phys.projected_source_weak_form?8:9)*one_phase_array;')
    s=s.replace('const size_t safety_margin = 512ULL*1024*1024;', 'const size_t safety_margin = 256ULL*1024*1024;')
    p.write_text(s)
    for name in ('angle_diffusion.cu','bfpm_solver.cu'):
        diff=subprocess.run(['diff','-u',str(PROTOTYPE/'source/src'/name),str(source/'src'/name)],capture_output=True,text=True)
        assert diff.returncode==1;(OUT/(name+'.patch')).write_text(diff.stdout)
    build=OUT/'build'
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}','-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


def run(binary,n=41,alpha=3.,steps=2000):
    folder=OUT/(f'n{n}_alpha{alpha:g}'+('_smoke' if steps!=2000 else ''))
    folder.mkdir(exist_ok=True)
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        old=json.loads((folder/'run_manifest.json').read_text())
        if old['binary_sha256']==digest(binary):return folder
        folder.rename(folder.with_name(folder.name+f'_previous_{int(time.time())}'))
        folder.mkdir()
    m=json.loads((BASELINE/'run_manifest.json').read_text())
    for path,sha in m['inputs_sha256'].items():assert digest(path)==sha
    assert digest(m['stopping_table'])==m['stopping_table_sha256']
    command=m['command'].copy();command[0]=str(binary);command[1]=str(steps)
    for flag in ('--save-energy-moments','--primary-only','--no-transport'):
        if flag in command:command.remove(flag)
    for flag,value in (('--nmu',n),('--nom',n),('--time',steps*.02),('--lx',steps*.02),('--output-dir',folder)):
        command[command.index(flag)+1]=str(value)
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    for key in list(env):
        if key.startswith('BFPN_'):env.pop(key)
    env.update(BFPN_ANGLE_MESH_ALPHA=str(alpha),BFPN_DUMP_NONUNIFORM_SOURCE='1')
    write(folder/'run_manifest.json',{**m,'command':command,'grid':{**m['grid'],'nx':steps,'nmu':n,'nom':n},
        'binary_sha256':digest(binary),'environment':{k:v for k,v in env.items() if k.startswith('BFPN_')},
        'source_files_sha256':{str(p.relative_to(OUT/'source')):digest(p) for p in (OUT/'source/src').glob('*') if p.is_file()},
        'angle_mesh':{'kind':'sinh','alpha':alpha,'range':[-1,1]},
        'changes':['Physical outgoing-cell areas in P2 probability; incoming/outgoing area ratio in source density',
            'Unequal-neighbor weights preserve zero projected-coordinate drift for interior subcell P2',
            'Cached physical q/area; existing no-spatial-clipping flag applies to secondary too']})
    started=time.time();write(folder/'status.json',{'complete':False,'started_unix':started})
    print(f'Start full model {folder.name}',flush=True)
    with (folder/'run.log').open('w') as log:
        p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'process.json',{'pid':p.pid});code=p.wait()
    assert code==0,(code,str(folder/'run.log'))
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    assert len(d)==steps and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    np.testing.assert_allclose(d['primary_material']+d['secondary_material'],np.loadtxt(folder/'idd_total_output.txt')[:,1],atol=1e-10,rtol=0)
    audits=[dict(t.split('=',1) for t in line.split() if '=' in t) for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for a in audits:
        assert int(a['over_1e-9'])==int(a['significant_breakdown'])==int(a['significant_maxiter'])==0
        assert float(a['max_true_rel'])<1e-9
    write(folder/'status.json',{'complete':True,'seconds':time.time()-started,'rows':steps,'pcg_audits':audits})
    print(f'Finish {folder.name}: {time.time()-started:.1f}s',flush=True)
    return folder


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--build-only',action='store_true');args=p.parse_args()
    binary=prepare()
    if not args.build_only:
        run(binary,11,0.,10)
        run(binary,41,3.,10)
        run(binary)
