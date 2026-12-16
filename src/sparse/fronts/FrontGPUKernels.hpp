/*
 * STRUMPACK -- STRUctured Matrices PACKage, Copyright (c) 2014, The
 * Regents of the University of California, through Lawrence Berkeley
 * National Laboratory (subject to receipt of any required approvals
 * from the U.S. Dept. of Energy).  All rights reserved.
 *
 * If you have questions about your rights to use or distribute this
 * software, please contact Berkeley Lab's Technology Transfer
 * Department at TTD@lbl.gov.
 *
 * NOTICE. This software is owned by the U.S. Department of Energy. As
 * such, the U.S. Government has been granted for itself and others
 * acting on its behalf a paid-up, nonexclusive, irrevocable,
 * worldwide license in the Software to reproduce, prepare derivative
 * works, and perform publicly and display publicly.  Beginning five
 * (5) years after the date permission to assert copyright is obtained
 * from the U.S. Department of Energy, and subject to any subsequent
 * five (5) year renewals, the U.S. Government is granted for itself
 * and others acting on its behalf a paid-up, nonexclusive,
 * irrevocable, worldwide license in the Software to reproduce,
 * prepare derivative works, distribute copies to the public, perform
 * publicly and display publicly, and to permit others to do so.
 *
 * Developers: Pieter Ghysels, Francois-Henry Rouet, Xiaoye S. Li.
 *             (Lawrence Berkeley National Lab, Computational Research
 *             Division).
 *
 */
#ifndef FRONTAL_MATRIX_GPU_KERNELS_HPP
#define FRONTAL_MATRIX_GPU_KERNELS_HPP

#include "FrontGPUStructs.hpp"
#include "misc/Triplet.hpp"
#include "dense/GPUWrapper.hpp"

namespace strumpack {
  namespace gpu {

    template<typename T> void
    assemble(unsigned int, AssembleData<T>*, AssembleData<T>*);

    template<typename T> void
    assemble_symmetric(unsigned int, AssembleData<T>*, AssembleData<T>*);

    template<typename T, int NT=32,
             typename real_t = typename RealType<T>::value_type>
    void factor_block_batch(unsigned int, FrontData<T>*, bool, real_t, int*);

    template<typename T, int NT=32,
             typename real_t = typename RealType<T>::value_type>
    void factor_symmetric_block_batch(unsigned int count, FrontData<T>* dat,
                                      bool replace, real_t thresh, int* dinfo);

    template<typename T,
             typename real_t = typename RealType<T>::value_type>
    void replace_pivots(int, T*, real_t, gpu::Stream* = nullptr);

    template<typename T,
             typename real_t = typename RealType<T>::value_type>
    void replace_pivots_vbatched(Handle& handle, int* dn, int max_n,
                                 T** dA, int* lddA, real_t thresh,
                                 unsigned int batchCount);

    template<typename T> void
    extend_add_rhs(int, int, unsigned int, AssembleData<T>*, AssembleData<T>*);

    template<typename T> void
    extract_rhs(int, int, unsigned int, AssembleData<T>*, AssembleData<T>*);

    /** Solve with the factors of nf small fronts (dim_sep <= 32), one
     * thread block per front. dfd holds the factor pointers and pivots,
     * dad has the right hand side (F11) and update (F21) pointers.
     * Forward: pivots, L, U, then F21 -= F21 * x. Backward: x -= F12 * F21. */
    template<typename T> void
    solve_small_fwd(int N, int nrhs, unsigned int nf,
                    FrontData<T>* dfd, AssembleData<T>* dad);

    template<typename T> void
    solve_small_bwd(int N, int nrhs, unsigned int nf,
                    FrontData<T>* dfd, AssembleData<T>* dad);

    /** Row interchanges of the pivots dfd[i].piv (1 based) on the right
     * hand side dad[i].F11 of nf fronts, one thread block per front. */
    template<typename T> void
    swap_rhs(int N, int nrhs, unsigned int nf,
             FrontData<T>* dfd, AssembleData<T>* dad);

    /** out(i,j) = lo(i,j) for i > j and up(i,j) otherwise, d by d, leading
     * dimension d. Packs inv(L11) (strict lower) and inv(U11) (upper) into
     * one array, for STRUMPACK_GPU_SOLVE_INV=2. */
    template<typename T> void
    tri_merge(int d, const T* lo, const T* up, T* out);

  } // end namespace gpu
} // end namespace strumpack

#endif // FRONTAL_MATRIX_GPU_KERNELS_HPP
