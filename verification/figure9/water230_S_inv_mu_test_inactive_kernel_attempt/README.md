# 无效系数试验：改到了未使用的备用内核

energy_solver.cu的改动未进入--paper-strict的实际能量推进；本目录结果不可用于推断额外S因子的效果。11×11出现PCG共享内存竞争相关的breakdown及巨大有限数，21×21已完成。修正试验位于../water230_S_inv_mu_test/。
