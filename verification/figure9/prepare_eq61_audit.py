"""Clone the archived instrumented solver and apply only the Eq61 source fix."""
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
dest=ROOT/'eq61-source'
if dest.exists():
    raise SystemExit(f'Refusing to overwrite {dest}')
shutil.copytree(ROOT/'paper-source',dest)
native=ROOT.parents[1]/'docs/projected_boltzmann/solver/cuda'
shutil.copy2(native/'projected_source.cuh', dest/'src/projected_source.cuh')
p=dest/'src/bfpm_solver.cu'
s=p.read_text()
s=s.replace('#include "projected_weights.cuh"','#include "projected_weights.cuh"\n#include "projected_source.cuh"',1)
old='''                streamingSecondarySourceTiledEnergyCenteredQ1Kernel<source_out_tile><<<
                    source_grid, block_size, 0, stream_secondary>>>(
                    d_F.data(), d_primary_stage_F.data(), d_full_secondary_source.data(),
                    d_ker_e1.data(), d_ker_v_col_ptr.data(), d_ker_v_in_idx.data(),'''
new='''                projectedSecondarySourceCenteredQ1Kernel<source_out_tile><<<
                    source_grid, block_size, 0, stream_secondary>>>(
                    d_F.data(), d_primary_stage_F.data(),
                    d_f_F.data(), d_primary_stage_f_F.data(), d_full_secondary_source.data(),
                    d_ker_e1.data(), d_ker_e2.data(), d_ker_v_col_ptr.data(), d_ker_v_in_idx.data(),'''
assert s.count(old)==1
s=s.replace(old,new)
s=s.replace('''            d_primary_stage_F.allocate(total_size);
            d_full_secondary_source.allocate(total_size);
            if (!centered_q1_source) {
                d_primary_stage_f_F.allocate(total_size);''','''            d_primary_stage_F.allocate(total_size);
            d_primary_stage_f_F.allocate(total_size);
            d_full_secondary_source.allocate(total_size);
            if (!centered_q1_source) {''')
s=s.replace('''        if (!centered_q1_source) {
            CUDA_CHECK(cudaMemcpyAsync(d_primary_stage_f_F.data(), d_f_F.data(),
                                       total * sizeof(double), cudaMemcpyDeviceToDevice,
                                       stream_primary[0]));
        }''','''        CUDA_CHECK(cudaMemcpyAsync(d_primary_stage_f_F.data(), d_f_F.data(),
                                   total * sizeof(double), cudaMemcpyDeviceToDevice,
                                   stream_primary[0]));''')
p.write_text(s)
print(dest)
