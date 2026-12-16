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
#include <array>
#include <limits>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <chrono>
#include <cstdio>

#include "FrontGPU.hpp"
#include "FrontGPUKernels.hpp"

#if defined(STRUMPACK_USE_MPI)
#include "ExtendAdd.hpp"
#include "FrontMPI.hpp"
#include "FrontBLRMPI.hpp"
#endif


namespace strumpack {

  template<typename scalar_t, typename integer_t> class LevelInfo {
    using F_t = Front<scalar_t,integer_t>;
    using FG_t = FrontGPU<scalar_t,integer_t>;
    using DenseMW_t = DenseMatrixWrapper<scalar_t>;
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;

  public:
    LevelInfo() {}

    LevelInfo(const std::vector<F_t*>& fronts, gpu::Handle& handle,
              int max_streams, const SpMat_t* A=nullptr) {
      f.reserve(fronts.size());
      for (auto& F : fronts)
        f.push_back(dynamic_cast<FG_t*>(F));
      // This pragma causes "internal error: null pointer" on the
      // intel compiler.  It seems to be because the variables are
      // class members.
      // #pragma omp parallel for reduction(+:L_size,U_size,Schur_size,piv_size,total_upd_size,N8,N16,N24,N32,factors_small) reduction(max:max_dsep)
      for (std::size_t i=0; i<f.size(); i++) {
        auto F = f[i];
        const std::size_t dsep = F->dim_sep();
        const std::size_t dupd = F->dim_upd();
        L_size += dsep*(dsep + dupd);
        U_size += dsep*dupd;
        Schur_size += dupd*dupd;
        piv_size += dsep;
        total_upd_size += dupd;
        if (dsep <= 32) {
          factors_small += dsep*(dsep + 2*dupd);
          if (dsep <= 8)       N8++;
          else if (dsep <= 16) N16++;
          else if (dsep <= 24) N24++;
          else N32++;
        } else
          getrf_work_size = std::max
            (getrf_work_size, std::max
             (gpu::getrf_buffersize<scalar_t>(handle, dsep),
              gpu::getrs_buffersize<scalar_t>
              (handle, Trans::N, dsep, dupd, dsep, dsep)));
      }
      small_fronts = N8 + N16 + N24 + N32;
      if (small_fronts && small_fronts != f.size())
        std::partition
          (f.begin(), f.end(), [](const FG_t* const& a) -> bool {
            return a->dim_sep() <= 32; });
      if (A) {
        auto N = f.size();
        elems11.resize(N+1);
        elems12.resize(N+1);
        elems21.resize(N+1);
        Isize.resize(N+1);
#pragma omp parallel for
        for (std::size_t i=0; i<N; i++) {
          auto& F = *(f[i]);
          A->count_front_elements
            (F.sep_begin(), F.sep_end(), F.upd(),
             elems11[i+1], elems12[i+1], elems21[i+1]);
          if (F.lchild_) Isize[i+1] += F.lchild_->dim_upd();
          if (F.rchild_) Isize[i+1] += F.rchild_->dim_upd();
        }
        for (std::size_t i=0; i<N; i++) {
          elems11[i+1] += elems11[i];
          elems12[i+1] += elems12[i];
          elems21[i+1] += elems21[i];
          Isize[i+1] += Isize[i];
        }
      }
      factor_size = L_size + U_size;

      factor_bytes = sizeof(scalar_t) * factor_size;
      factor_bytes = gpu::round_up(factor_bytes);

      work_bytes = sizeof(scalar_t) * (Schur_size + getrf_work_size * max_streams);
      work_bytes = gpu::round_up(work_bytes);
      work_bytes += sizeof(int) * (piv_size + f.size());
      work_bytes = gpu::round_up(work_bytes);
      work_bytes += sizeof(gpu::FrontData<scalar_t>) * (N8 + N16 + N24 + N32);
      work_bytes = gpu::round_up(work_bytes);

      ea_bytes = sizeof(gpu::AssembleData<scalar_t>) * f.size();
      ea_bytes = gpu::round_up(ea_bytes);
      ea_bytes += sizeof(std::size_t) * Isize.back();
      ea_bytes = gpu::round_up(ea_bytes);
      ea_bytes += sizeof(Triplet<scalar_t>) * (elems11.back() + elems12.back() + elems21.back());
      ea_bytes = gpu::round_up(ea_bytes);
    }

    void print_info(int l, int lvls) {
      std::cout << "#  level " << l << " of " << lvls
                << " has " << f.size() << " nodes and "
                << N8 << " <=8, " << N16 << " <=16, "
                << N24 << " <=24, " << N32 << " <=32, needs "
                << factor_bytes / 1.e6
                << " MB for factors, "
                << Schur_size * sizeof(scalar_t) / 1.e6
                << " MB for Schur complements" << std::endl;
    }

    void flops(long long& level_flops, long long& small_flops) {
      level_flops = small_flops = 0;
      auto N = f.size();
#pragma omp parallel for reduction(+: level_flops, small_flops)
      for (std::size_t i=0; i<N; i++) {
        auto F = f[i];
        auto flops = LU_flops(F->F11_) +
          gemm_flops(Trans::N, Trans::N, scalar_t(-1.),
                     F->F21_, F->F12_, scalar_t(1.)) +
          trsm_flops(Side::L, scalar_t(1.), F->F11_, F->F12_) +
          trsm_flops(Side::R, scalar_t(1.), F->F11_, F->F21_);
        level_flops += flops;
        if (F->dim_sep() <= 32)
          small_flops += flops;
      }
    }

    /*
     * first store L factors, then U factors,
     *  F11, F21, F11, F21, ..., F12, F12, ...
     */
    void set_factor_pointers(scalar_t* factors) {
      for (auto F : f) {
        const std::size_t dsep = F->dim_sep();
        const std::size_t dupd = F->dim_upd();
        F->F11_ = DenseMW_t(dsep, dsep, factors, dsep); factors += dsep*dsep;
        F->F12_ = DenseMW_t(dsep, dupd, factors, dsep); factors += dsep*dupd;
        F->F21_ = DenseMW_t(dupd, dsep, factors, dupd); factors += dupd*dsep;
      }
    }

    // factors and pivots kept on the device for the device solve
    void set_device_pointers(scalar_t* factors, int* pmem) {
      for (auto F : f) {
        const std::size_t dsep = F->dim_sep();
        const std::size_t dupd = F->dim_upd();
        F->dfac_ = factors;  factors += dsep*(dsep + 2*dupd);
        F->dpiv_ = pmem;     if (pmem) pmem += dsep;
      }
    }

    void set_pivot_pointers(int* pmem) {
      for (auto F : f) {
        F->piv_ = pmem;
        pmem += F->dim_sep();
      }
    }

    void set_work_pointers(void* wmem, int max_streams) {
      auto schur = gpu::aligned_ptr<scalar_t>(wmem);
      for (auto F : f) {
        const int dupd = F->dim_upd();
        if (dupd) {
          F->F22_ = DenseMW_t(dupd, dupd, schur, dupd);
          schur += dupd*dupd;
        }
      }
      dev_getrf_work = schur;
      schur += max_streams * getrf_work_size;
      auto imem = gpu::aligned_ptr<int>(schur);
      for (auto F : f) {
        F->piv_ = imem;
        imem += F->dim_sep();
      }
      dev_getrf_err = imem;   imem += f.size();
      auto fdat = gpu::aligned_ptr<gpu::FrontData<scalar_t>>(imem);
      f8  = fdat;  fdat += N8;
      f16 = fdat;  fdat += N16;
      f24 = fdat;  fdat += N24;
      f32 = fdat;  fdat += N32;
    }

    int align = 0;
    std::vector<FG_t*> f;
    std::size_t L_size = 0, U_size = 0, factor_size = 0,
      factors_small = 0, Schur_size = 0, piv_size = 0,
      total_upd_size = 0;
    std::size_t N8 = 0, N16 = 0, N24 = 0, N32 = 0, small_fronts = 0;
    std::size_t work_bytes = 0, ea_bytes = 0, factor_bytes = 0;
    std::vector<std::size_t> elems11, elems12, elems21, Isize;
    scalar_t* dev_getrf_work = nullptr;
    int* dev_getrf_err = nullptr;
    std::int64_t getrf_work_size = 0;
    gpu::FrontData<scalar_t> *f8 = nullptr, *f16 = nullptr,
      *f24 = nullptr, *f32 = nullptr;
  };


  // Fronts with dim_sep up to this are small for the device solve (batched kernels). Larger ones go through the vendor calls and, with STRUMPACK_GPU_SOLVE_INV, hold the inverse of F11.
  static constexpr std::size_t solve_nsmall = 32;   // [.] largest dim_sep of a small front

  /**
   * Device-synchronised phase timer of the device solve
   * (STRUMPACK_GPU_SOLVE_TIMING). Every phase is split in the host time
   * to issue it (launch) and the time the host then waits for the device
   * (wait). Nothing is done when off.
   */
  struct SolveTimer {
    enum Dir { FWD, BWD };
    enum Ph { ZERO, EA, SMALL, LARGE, EXTR, NPH };
    using clk = std::chrono::steady_clock;
    struct Row { double t[2][NPH][2] = {}; };   // [s] direction, phase, launch or wait
    bool on = gpu::solve_timing();
    std::vector<Row> row;
    clk::time_point t0, tstart;
    double h2d[2] = {0, 0}, d2h[2] = {0, 0}, setup = 0, total = 0;   // [s]

    static double sec(clk::duration d) { return std::chrono::duration<double>(d).count(); }
    void start(std::size_t lvls) {
      if (!on) return;
      row.assign(lvls, Row());
      gpu::synchronize_default_stream();
      t0 = tstart = clk::now();
    }
    void lap(double* acc) {
      if (!on) return;
      auto a = clk::now();
      gpu::synchronize_default_stream();
      auto b = clk::now();
      acc[0] += sec(a - t0);  acc[1] += sec(b - a);
      t0 = clk::now();
    }
    void lap(int l, Dir d, Ph p) { if (on) lap(row[l].t[d][p]); }

    // One line per level, times in ms of launch plus wait. Then totals, with the sum of launch and of wait over all phases.
    void print(const std::vector<std::array<std::size_t,3>>& info, int nrhs,
               bool batch, bool np, int inv, const std::size_t* calls) const {
      std::size_t nf = 0, ns = 0, nl = 0;
      for (auto& a : info) { nf += a[0]; ns += a[1]; nl += a[2]; }
      double ph[2][NPH][2] = {}, lt[2] = {0, 0};
      std::fprintf(stderr, "GPU_SOLVE_TIMING nrhs=%d levels=%zu fronts=%zu small=%zu large=%zu batch=%d nopiv=%d inv=%d vendor_calls fwd=%zu bwd=%zu\n",
                   nrhs, info.size(), nf, ns, nl, int(batch), int(np), int(inv), calls[0], calls[1]);
      std::fprintf(stderr, "[ms]  lvl   nf small large |  fwd zero     ea  small  large |  bwd small  large   extr\n");
      for (std::size_t l=0; l<info.size(); l++) {
        double v[2][NPH];
        for (int d=0; d<2; d++)
          for (int p=0; p<NPH; p++) {
            v[d][p] = 1e3 * (row[l].t[d][p][0] + row[l].t[d][p][1]);
            for (int w=0; w<2; w++) ph[d][p][w] += 1e3 * row[l].t[d][p][w];
          }
        std::fprintf(stderr, "%9zu %5zu %5zu %5zu | %8.3f %6.3f %6.3f %6.3f | %9.3f %6.3f %6.3f\n",
                     l, info[l][0], info[l][1], info[l][2], v[0][ZERO], v[0][EA],
                     v[0][SMALL], v[0][LARGE], v[1][SMALL], v[1][LARGE], v[1][EXTR]);
      }
      std::fprintf(stderr, "[ms] launch     |  fwd zero     ea  small  large |  bwd small  large   extr\n");
      std::fprintf(stderr, "                %9.3f %6.3f %6.3f %6.3f | %9.3f %6.3f %6.3f\n",
                   ph[0][ZERO][0], ph[0][EA][0], ph[0][SMALL][0], ph[0][LARGE][0],
                   ph[1][SMALL][0], ph[1][LARGE][0], ph[1][EXTR][0]);
      std::fprintf(stderr, "[ms] wait       |  fwd zero     ea  small  large |  bwd small  large   extr\n");
      std::fprintf(stderr, "                %9.3f %6.3f %6.3f %6.3f | %9.3f %6.3f %6.3f\n",
                   ph[0][ZERO][1], ph[0][EA][1], ph[0][SMALL][1], ph[0][LARGE][1],
                   ph[1][SMALL][1], ph[1][LARGE][1], ph[1][EXTR][1]);
      for (int d=0; d<2; d++)
        for (int p=0; p<NPH; p++)
          for (int w=0; w<2; w++) lt[w] += ph[d][p][w];
      std::fprintf(stderr, "[ms] total %.3f (timed run, phases serialised)  sweeps launch %.3f wait %.3f  h2d %.3f d2h %.3f  rhs setup (first call per width) %.3f\n",
                   1e3*total, lt[0], lt[1], 1e3*(h2d[0]+h2d[1]), 1e3*(d2h[0]+d2h[1]), 1e3*setup);
    }
  };

  /**
   * Data for the device solve (STRUMPACK_GPU_SOLVE), the same scheme as
   * FrontMAGMA::gpu_solve. Tree part: fronts per level (small ones
   * first), index arrays child to parent. Right hand side part, for
   * one number of columns: AssembleData with the pointers of the
   * right hand side (F11) and of the update (F21) of every front.
   */
  template<typename scalar_t,typename integer_t>
  struct FrontGPU<scalar_t,integer_t>::SolveData {
    struct Lvl {
      std::vector<const FG_t*> f;     // fronts of this level, small first
      std::size_t ns = 0;             // [.] number of small fronts
      std::size_t upd = 0;            // [.] sum of dim_upd of the level
      std::size_t pos = 0;            // [.] index of the first front in the list of all fronts
      std::size_t lo = 0, hi = 0;     // [.] rows of the rhs spanned by the large fronts, empty if lo == hi
    };
    static constexpr std::size_t nsmall = solve_nsmall;

    std::vector<Lvl> lv;
    std::unordered_map<const F_t*, std::size_t> pos;  // front to index in the list of all fronts
    std::size_t Ntot = 0;
    std::vector<std::size_t> Ioff;                // [.] offset of the index array of every front in d_I
    gpu::Handle h;
    gpu::DeviceMemory<std::size_t> d_I;
    gpu::DeviceMemory<gpu::FrontData<scalar_t>> d_fd;
    gpu::DeviceMemory<int> d_info;
    int nrhs = 0;                                 // [.] columns of the current right hand side set up
    std::vector<scalar_t*> bu;                    // update pointer of every front
    std::vector<gpu::AssembleData<scalar_t>> h_ad;
    gpu::DeviceMemory<gpu::AssembleData<scalar_t>> d_ad;
    gpu::DeviceMemory<scalar_t> d_b, d_bu[2], d_work;
    gpu::DeviceMemory<scalar_t> d_t;              // copy of the rhs rows of the large fronts of a level, input of the inverse gemm (STRUMPACK_GPU_SOLVE_INV)
    std::int64_t lwork = 0;                       // [.] scalars of getrs scratch

    // grouped batched calls for the large fronts of a level (STRUMPACK_GPU_SOLVE_BATCH)
    struct Bat {
      std::vector<gpu::BatchGrp> tr, gf, gb, gi;  // trsm groups, forward gemm groups, backward gemm groups, inverse gemm groups
      scalar_t **trA = nullptr, **trB = nullptr;  // pointer arrays of the trsm: factor, rhs
      scalar_t **trT = nullptr;                   // pointer array of the inverse gemm: copy of the rhs
      scalar_t **f21 = nullptr, **f12 = nullptr;  // pointer arrays of the gemm: F21 and F12
      scalar_t **rhs = nullptr, **upd = nullptr;  // pointer arrays of the gemm: rhs and update
    };
    std::vector<Bat> bat;
    gpu::PtrArray<scalar_t*> d_pa;
    std::size_t ncalls[2] = {0, 0};               // [.] vendor calls of the large fronts, forward and backward

    SolveData(const FG_t* root) : d_info(1) {
      const int lvls = root->levels();
      std::vector<std::vector<const F_t*>> fp(lvls);
      root->get_level_fronts_gpu(fp);
      lv.resize(lvls);
      std::size_t Isz = 0;
      for (int l=0; l<lvls; l++) {
        auto& L = lv[l];
        for (auto F : fp[l]) L.f.push_back(dynamic_cast<const FG_t*>(F));
        L.ns = std::stable_partition
          (L.f.begin(), L.f.end(), [](const FG_t* a) {
            return a->dim_sep() <= nsmall; }) - L.f.begin();
        L.pos = Ntot;
        for (auto F : L.f) {
          pos[F] = Ntot++;
          L.upd += F->dim_upd();
          if (F->dim_sep() > nsmall) {
            const std::size_t a = F->sep_begin_, b = a + F->dim_sep();
            L.lo = (L.lo == L.hi) ? a : std::min(L.lo, a);
            L.hi = std::max(L.hi, b);
          }
          Ioff.push_back(Isz);
          if (F->lchild_) Isz += F->lchild_->dim_upd();
          if (F->rchild_) Isz += F->rchild_->dim_upd();
        }
      }
      std::vector<std::size_t> hI(Isz);
      std::vector<gpu::FrontData<scalar_t>> fd(Ntot);
      for (auto& L : lv)
        for (std::size_t i=0; i<L.f.size(); i++) {
          auto F = L.f[i];
          auto I = hI.data() + Ioff[L.pos+i];
          if (F->lchild_) {
            F->lchild_->upd_to_parent(F, I);
            I += F->lchild_->dim_upd();
          }
          if (F->rchild_) F->rchild_->upd_to_parent(F, I);
          const std::size_t d1 = F->dim_sep(), d2 = F->dim_upd();
          fd[L.pos+i] = gpu::FrontData<scalar_t>
            (d1, d2, F->dfac_, F->dfac_ + d1*d1, F->dfac_ + d1*d1 + d1*d2,
             nullptr, F->dpiv_);
        }
      d_I = gpu::DeviceMemory<std::size_t>(Isz);
      gpu::copy_host_to_device(static_cast<std::size_t*>(d_I), hI.data(), Isz);
      d_fd = gpu::DeviceMemory<gpu::FrontData<scalar_t>>(Ntot);
      gpu::copy_host_to_device
        (static_cast<gpu::FrontData<scalar_t>*>(d_fd), fd.data(), Ntot);
    }

    void set_rhs(std::size_t n, int nc) {
      nrhs = nc;
      std::size_t bu_size[2] = {0, 0};
      lwork = 0;
      for (std::size_t l=0; l<lv.size(); l++) {
        bu_size[l%2] = std::max(bu_size[l%2], lv[l].upd * nrhs);
        for (std::size_t i=lv[l].ns; i<lv[l].f.size(); i++) {
          const int d1 = lv[l].f[i]->dim_sep();
          lwork = std::max(lwork, gpu::getrs_buffersize<scalar_t>
                           (h, Trans::N, d1, nrhs, d1, n));
        }
      }
      d_b = gpu::DeviceMemory<scalar_t>(n * nrhs);
      d_bu[0] = gpu::DeviceMemory<scalar_t>(bu_size[0]);
      d_bu[1] = gpu::DeviceMemory<scalar_t>(bu_size[1]);
      d_work = gpu::DeviceMemory<scalar_t>(lwork);
      if (gpu::solve_inv()) d_t = gpu::DeviceMemory<scalar_t>(n * nrhs);
      bu.assign(Ntot, nullptr);
      h_ad.clear();
      h_ad.reserve(Ntot);
      for (std::size_t l=0; l<lv.size(); l++) {
        scalar_t* p = d_bu[l%2];
        for (auto F : lv[l].f) {
          bu[h_ad.size()] = p;
          h_ad.emplace_back(F->dim_sep(), F->dim_upd(),
                            static_cast<scalar_t*>(d_b) + F->sep_begin_, p);
          p += std::size_t(F->dim_upd()) * nrhs;
        }
      }
      for (auto& L : lv)
        for (std::size_t i=0; i<L.f.size(); i++) {
          auto F = L.f[i];
          auto dI = static_cast<std::size_t*>(d_I) + Ioff[L.pos+i];
          if (F->lchild_) {
            h_ad[L.pos+i].set_ext_add_left
              (F->lchild_->dim_upd(), bu[pos.at(F->lchild_.get())], dI);
            dI += F->lchild_->dim_upd();
          }
          if (F->rchild_)
            h_ad[L.pos+i].set_ext_add_right
              (F->rchild_->dim_upd(), bu[pos.at(F->rchild_.get())], dI);
        }
      d_ad = gpu::DeviceMemory<gpu::AssembleData<scalar_t>>(Ntot);
      gpu::copy_host_to_device
        (static_cast<gpu::AssembleData<scalar_t>*>(d_ad), h_ad.data(), Ntot);
      set_batch(n);
    }

    // Large fronts of a level grouped by equal shape: trsm by dim_sep, gemm by dim_sep and dim_upd. Pointers of all levels go to one array, copied once.
    void set_batch(std::size_t n) {
      bat.clear();
      d_pa.release();
      for (int c=0; c<2; c++) ncalls[c] = 0;
      const std::int64_t nr = nrhs;
      bat.resize(lv.size());
      if (!gpu::solve_batch()) {
        for (auto& L : lv)
          for (std::size_t i=L.ns; i<L.f.size(); i++) {
            if (!L.f[i]->dim_sep()) continue;
            ncalls[0] += (gpu::solve_inv() == 1 ? 1 : gpu::solve_inv() == 2 ? 2 : gpu::nopiv() ? 2 : 1) + (L.f[i]->dim_upd() ? 1 : 0);
            ncalls[1] += (L.f[i]->dim_upd() ? 1 : 0);
          }
        if (gpu::solve_inv())
          for (auto& L : lv) if (L.hi != L.lo) ncalls[0]++;
        return;
      }
      std::vector<scalar_t*> hp;
      std::vector<std::size_t> off(lv.size()*2);
      std::vector<std::size_t> cnt(lv.size()*2);
      auto db = static_cast<scalar_t*>(d_b);
      for (std::size_t l=0; l<lv.size(); l++) {
        auto& L = lv[l];
        std::vector<std::size_t> id;
        for (std::size_t i=L.ns; i<L.f.size(); i++)
          if (L.f[i]->dim_sep()) id.push_back(i);
        auto D1 = [&](std::size_t i) { return std::int64_t(L.f[i]->dim_sep()); };
        auto D2 = [&](std::size_t i) { return std::int64_t(L.f[i]->dim_upd()); };
        std::stable_sort(id.begin(), id.end(), [&](std::size_t a, std::size_t b) {
          return D1(a) < D1(b) || (D1(a) == D1(b) && D2(a) < D2(b)); });
        auto& B = bat[l];
        off[2*l] = hp.size();
        for (auto i : id) hp.push_back(L.f[i]->dfac_);
        for (auto i : id) hp.push_back(db + L.f[i]->sep_begin_);
        if (gpu::solve_inv() == 1)
          for (auto i : id) hp.push_back(static_cast<scalar_t*>(d_t) + L.f[i]->sep_begin_);
        for (auto i : id)
          if (!B.tr.empty() && B.tr.back().m == D1(i)) B.tr.back().cnt++;
          else B.tr.push_back({D1(i), nr, 0, D1(i), std::int64_t(n), 0, 1});
        if (gpu::solve_inv() == 1)
          for (auto i : id)
            if (!B.gi.empty() && B.gi.back().m == D1(i)) B.gi.back().cnt++;
            else B.gi.push_back({D1(i), nr, D1(i), D1(i), std::int64_t(n), std::int64_t(n), 1});
        std::vector<std::size_t> g2;
        for (auto i : id) if (D2(i)) g2.push_back(i);
        off[2*l+1] = hp.size();
        for (auto i : g2) hp.push_back(L.f[i]->dfac_ + D1(i)*D1(i) + D1(i)*D2(i));
        for (auto i : g2) hp.push_back(L.f[i]->dfac_ + D1(i)*D1(i));
        for (auto i : g2) hp.push_back(db + L.f[i]->sep_begin_);
        for (auto i : g2) hp.push_back(bu[L.pos+i]);
        cnt[2*l] = id.size();  cnt[2*l+1] = g2.size();
        for (auto i : g2)
          if (!B.gf.empty() && B.gf.back().m == D2(i) && B.gf.back().k == D1(i)) {
            B.gf.back().cnt++;  B.gb.back().cnt++;
          } else {
            B.gf.push_back({D2(i), nr, D1(i), D2(i), std::int64_t(n), D2(i), 1});
            B.gb.push_back({D1(i), nr, D2(i), D1(i), D2(i), std::int64_t(n), 1});
          }
        if (gpu::solve_inv() == 1) ncalls[0] += B.gi.size() + B.gf.size() + (L.hi != L.lo ? 1 : 0);
        else if (gpu::solve_inv() == 2) {
          for (auto i : id) ncalls[0] += 2 + (D2(i) ? 1 : 0);
          if (L.hi != L.lo) ncalls[0]++;
        } else ncalls[0] += 2 * B.tr.size() + B.gf.size();
        ncalls[1] += B.gb.size();
      }
      d_pa = gpu::PtrArray<scalar_t*>(hp.size());
      gpu::copy(static_cast<scalar_t**>(d_pa), hp.data(), hp.size());
      auto P = static_cast<scalar_t**>(d_pa);
      for (std::size_t l=0; l<lv.size(); l++) {
        auto& B = bat[l];
        const std::size_t a = off[2*l], b = off[2*l+1], k = cnt[2*l], m = cnt[2*l+1];
        B.trA = P + a;  B.trB = P + a + k;  B.trT = P + a + 2*k;
        B.f21 = P + b;  B.f12 = P + b + m;  B.rhs = P + b + 2*m;  B.upd = P + b + 3*m;
      }
    }
  };


  template<typename scalar_t,typename integer_t>
  FrontGPU<scalar_t,integer_t>::FrontGPU
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd)
    : F_t(nullptr, nullptr, sep, sep_begin, sep_end, upd) {}

  template<typename scalar_t,typename integer_t>
  FrontGPU<scalar_t,integer_t>::~FrontGPU() {
#if defined(STRUMPACK_COUNT_FLOPS)
    const std::size_t dupd = dim_upd();
    const std::size_t dsep = dim_sep();
    STRUMPACK_SUB_MEMORY(dsep*(dsep+2*dupd)*sizeof(scalar_t));
#endif
  }

  template<typename scalar_t,typename integer_t> scalar_t*
  FrontGPU<scalar_t,integer_t>::get_device_F22(scalar_t* dF22) {
    gpu::copy_host_to_device(dF22, F22_);
    return dF22;
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::release_work_memory() {
    F22_.clear();
    host_Schur_.reset(nullptr);
  }

#if defined(STRUMPACK_USE_MPI)
  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extend_add_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontMPI<scalar_t,integer_t>* pa) const {
    ExtendAdd<scalar_t,integer_t>::extend_add_seq_copy_to_buffers
      (F22_, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extadd_blr_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontBLRMPI<scalar_t,integer_t>* pa) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::
      seq_copy_to_buffers(F22_, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extadd_blr_copy_to_buffers_col
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontBLRMPI<scalar_t,integer_t>* pa,
   integer_t begin_col, integer_t end_col, const Opts_t& opts) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::
      seq_copy_to_buffers_col(F22_, sbuf, pa, this, begin_col, end_col);
  }
#endif

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extend_add_to_dense
  (DenseM_t& paF11, DenseM_t& paF12, DenseM_t& paF21, DenseM_t& paF22,
   const F_t* p, int task_depth) {
    this->extend_add(paF11, paF12, paF21, paF22, F22_, p);
    release_work_memory();
  }

  template<typename scalar_t,typename integer_t>
  std::size_t peak_device_memory
  (const std::vector<LevelInfo<scalar_t,integer_t>>& ldata) {
    std::size_t peak_dmem = 0;
    for (std::size_t l=0; l<ldata.size(); l++) {
      auto& L = ldata[l];
      // memory needed on this level: factors,
      // schur updates, pivot vectors, cuSOLVER work space,
      // assembly data (indices, sparse elements)
      std::size_t level_mem = L.factor_bytes + L.work_bytes + L.ea_bytes;
      // the contribution blocks of the previous level are still
      // needed for the extend-add
      if (l+1 < ldata.size())
        level_mem += ldata[l+1].work_bytes;
      peak_dmem = std::max(peak_dmem, level_mem);
    }
    return peak_dmem;
  }

  template<typename scalar_t, typename integer_t> void
  FrontGPU<scalar_t,integer_t>::front_assembly
  (const SpMat_t& A, LInfo_t& L, char* hea_mem, char* dea_mem) {
    using Trip_t = Triplet<scalar_t>;
    auto N = L.f.size();
    auto hasmbl = gpu::aligned_ptr<gpu::AssembleData<scalar_t>>(hea_mem);
    auto Iptr   = gpu::aligned_ptr<std::size_t>(hasmbl + N);
    auto e11    = gpu::aligned_ptr<Trip_t>(Iptr + L.Isize.back());
    auto e12    = e11 + L.elems11.back();
    auto e21    = e12 + L.elems12.back();
    auto dasmbl = gpu::aligned_ptr<gpu::AssembleData<scalar_t>>(dea_mem);
    auto dIptr  = gpu::aligned_ptr<std::size_t>(dasmbl + N);
    auto de11   = gpu::aligned_ptr<Trip_t>(dIptr + L.Isize.back());
    auto de12   = de11 + L.elems11.back();
    auto de21   = de12 + L.elems12.back();

#pragma omp parallel for
    for (std::size_t n=0; n<N; n++) {
      auto& f = *(L.f[n]);
      A.set_front_elements
        (f.sep_begin_, f.sep_end_, f.upd_,
         e11+L.elems11[n], e12+L.elems12[n], e21+L.elems21[n]);
      hasmbl[n] = gpu::AssembleData<scalar_t>
        (f.dim_sep(), f.dim_upd(), f.F11_.data(), f.F12_.data(),
         f.F21_.data(), f.F22_.data(),
         L.elems11[n+1]-L.elems11[n], L.elems12[n+1]-L.elems12[n],
         L.elems21[n+1]-L.elems21[n],
         de11+L.elems11[n], de12+L.elems12[n], de21+L.elems21[n]);
      auto fIptr = Iptr + L.Isize[n];
      auto fdIptr = dIptr + L.Isize[n];
      if (f.lchild_) {
        auto c = dynamic_cast<FG_t*>(f.lchild_.get());
        hasmbl[n].set_ext_add_left(c->dim_upd(), c->F22_.data(), fdIptr);
        c->upd_to_parent(&f, fIptr);
        fIptr += c->dim_upd();
        fdIptr += c->dim_upd();
      }
      if (f.rchild_) {
        auto c = dynamic_cast<FG_t*>(f.rchild_.get());
        hasmbl[n].set_ext_add_right(c->dim_upd(), c->F22_.data(), fdIptr);
        c->upd_to_parent(&f, fIptr);
      }
    }
    gpu::copy_host_to_device<char>(dea_mem, hea_mem, L.ea_bytes);
    gpu::assemble(N, hasmbl, dasmbl);
  }

  // A12 = inv(A11) A12 from the factors of A11. Without pivoting (null piv) this is two triangular solves, since the vendor getrs is not documented to accept a null pivot array.
  template<typename scalar_t> static void
  getrs_np(gpu::Handle& h, DenseMatrix<scalar_t>& F11, const int* piv,
           DenseMatrix<scalar_t>& F12, int* dinfo,
           scalar_t* work=nullptr, std::int64_t lwork=0) {
    if (!gpu::nopiv()) {
      gpu::getrs(h, Trans::N, F11, piv, F12, dinfo, work, lwork);
      return;
    }
    gpu::trsm(h, Side::L, UpLo::L, Trans::N, Diag::U, scalar_t(1.), F11, F12);
    gpu::trsm(h, Side::L, UpLo::U, Trans::N, Diag::N, scalar_t(1.), F11, F12);
  }

  // A front for the inversion: dimension, device F11 (LU factors, overwritten by its inverse) and device pivots (null without pivoting).
  template<typename scalar_t> struct InvFront {
    std::size_t d;
    scalar_t* a;
    int* p;
  };

  // STRUMPACK_GPU_SOLVE_INV. Mode 1 overwrites the device F11 of every front in fr (all with dim_sep above solve_nsmall) by inv(A11) = inv(U) inv(L) P, computed as the columns x_j of A11 x_j = e_j with the factors (Method A of Du Croz and Higham, IMA J. Numer. Anal. 12, 1992). The pivot swap is part of the inverse, so the solve needs no swap. The diagonal of U of each front is returned in dg, as node_inertia needs it when only the device holds the factors. Scratch: one n by n inverse, an identity source and the getrs work.
  // Mode 2 instead keeps the triangular factors apart, inv(L11) (unit lower, so only its strict lower part is stored) and inv(U11) in the strict lower and the upper triangle of the same array, each solved against the identity (Method 1 of Du Croz and Higham, residual bound (2.1)) and merged by a kernel. Scratch then holds two n by n matrices.
  template<typename scalar_t> static void
  invert_fronts(const std::vector<InvFront<scalar_t>>& fr,
                std::vector<std::vector<scalar_t>>& dg, int mode) {
    std::size_t nmax = 0;
    std::int64_t lw = 0;
    gpu::Handle h;
    for (auto& F : fr) {
      nmax = std::max(nmax, F.d);
      lw = std::max(lw, gpu::getrs_buffersize<scalar_t>(h, Trans::N, F.d, F.d, F.d, F.d));
    }
    dg.assign(fr.size(), {});
    if (!nmax) return;
    gpu::DeviceMemory<scalar_t> X(nmax*nmax), Y(mode == 2 ? nmax*nmax : 0), ones(nmax), work(lw);
    gpu::DeviceMemory<int> info(1);
    std::vector<scalar_t> hones(nmax, scalar_t(1.));
    gpu::copy_host_to_device(static_cast<scalar_t*>(ones), hones.data(), nmax);
    for (std::size_t i=0; i<fr.size(); i++) {
      const std::size_t d = fr[i].d;
      std::vector<scalar_t> hf(d*d);
      gpu::copy_device_to_host(hf.data(), fr[i].a, d*d);
      dg[i].resize(d);
      for (std::size_t j=0; j<d; j++) dg[i][j] = hf[j+j*d];
      // identity: zeros, then ones copied onto the diagonal by a pitched copy
      gpu::memset<scalar_t>(X, 0, d*d);
      gpu::device_copy_2D(static_cast<scalar_t*>(X), (d+1)*sizeof(scalar_t),
                          static_cast<scalar_t*>(ones), sizeof(scalar_t),
                          sizeof(scalar_t), d, gpu::CopyDir::D2D);
      DenseMatrixWrapper<scalar_t> A11(d, d, fr[i].a, d), Xm(d, d, X, d);
      if (mode == 1) {
        getrs_np<scalar_t>(h, A11, fr[i].p, Xm, info, work, lw);
        gpu::copy_device_to_device(fr[i].a, static_cast<scalar_t*>(X), d*d);
        continue;
      }
      DenseMatrixWrapper<scalar_t> Ym(d, d, Y, d);
      gpu::copy_device_to_device(static_cast<scalar_t*>(Y), static_cast<scalar_t*>(X), d*d);
      gpu::trsm(h, Side::L, UpLo::L, Trans::N, Diag::U, scalar_t(1.), A11, Xm);
      gpu::trsm(h, Side::L, UpLo::U, Trans::N, Diag::N, scalar_t(1.), A11, Ym);
      gpu::tri_merge<scalar_t>(d, X, Y, fr[i].a);
    }
    gpu::synchronize_default_stream();
  }

  // No pivoting mode, on the host copy of a factored front. Sets identity pivots so every solve and node_inertia read a consistent array. Returns false and warns if a pivot is not finite or smaller than eps times the largest pivot of the front.
  template<typename scalar_t> static bool
  nopiv_check(const DenseMatrix<scalar_t>& F11, int* piv, std::size_t id) {
    using real_t = typename RealType<scalar_t>::value_type;
    const std::size_t n = F11.rows();
    for (std::size_t i=0; i<n; i++) piv[i] = int(i+1);
    real_t dmax = 0;
    for (std::size_t i=0; i<n; i++)
      dmax = std::max(dmax, std::abs(F11(i,i)));
    const real_t tiny = std::numeric_limits<real_t>::epsilon() * dmax;
    bool ok = true;
    for (std::size_t i=0; i<n; i++) {
      const real_t d = std::abs(F11(i,i));
      if (!(d > tiny)) {
        std::cerr << "STRUMPACK_NOPIV: front sep_begin "
                  << id << " pivot " << i << " of " << n
                  << " has |U_ii| = " << d << ", largest in front " << dmax
                  << std::endl;
        ok = false;
      }
    }
    return ok;
  }

  template<typename scalar_t, typename integer_t> void
  FrontGPU<scalar_t,integer_t>::factor_small_fronts
  (LInfo_t& L, gpu::FrontData<scalar_t>* fdata, int* dinfo,
   const SPOptions<scalar_t>& opts) {
    if (!L.small_fronts) return;
    for (std::size_t n=0, n8=0, n16=L.N8, n24=n16+L.N16, n32=n24+L.N24;
         n<L.small_fronts; n++) {
      auto& f = *(L.f[n]);
      const auto dsep = f.dim_sep();
      gpu::FrontData<scalar_t>
        t(dsep, f.dim_upd(), f.F11_.data(), f.F12_.data(),
          f.F21_.data(), f.F22_.data(),
          gpu::nopiv() ? nullptr : f.piv_);
      if (dsep <= 8)       fdata[n8++] = t;
      else if (dsep <= 16) fdata[n16++] = t;
      else if (dsep <= 24) fdata[n24++] = t;
      else                 fdata[n32++] = t;
    }
    gpu::copy_host_to_device(L.f8, fdata, L.small_fronts);
    auto replace = opts.replace_tiny_pivots();
    auto thresh = opts.pivot_threshold();
    gpu::factor_block_batch<scalar_t,8>(L.N8, L.f8, replace, thresh, dinfo);
    gpu::factor_block_batch<scalar_t,16>(L.N16, L.f16, replace, thresh, dinfo+L.N8);
    gpu::factor_block_batch<scalar_t,24>(L.N24, L.f24, replace, thresh, dinfo+L.N8+L.N16);
    gpu::factor_block_batch<scalar_t,32>(L.N32, L.f32, replace, thresh, dinfo+L.N8+L.N16+L.N24);
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontGPU<scalar_t,integer_t>::split_smaller
  (const SpMat_t& A, const SPOptions<scalar_t>& opts,
   int etree_level, int task_depth) {
    const std::size_t dupd = dim_upd(), dsep = dim_sep();
    ReturnCode err_code = ReturnCode::SUCCESS;
    if (lchild_) {
      auto el = lchild_->multifrontal_factorization
        (A, opts, etree_level+1, task_depth);
      if (el != ReturnCode::SUCCESS) err_code = el;
    }
    if (rchild_) {
      auto er = rchild_->multifrontal_factorization
        (A, opts, etree_level+1, task_depth);
      if (er != ReturnCode::SUCCESS) err_code = er;
    }
    STRUMPACK_ADD_MEMORY(dsep*(dsep+2*dupd)*sizeof(scalar_t));
    STRUMPACK_ADD_MEMORY(dupd*dupd*sizeof(scalar_t));
    host_factors_.reset(new scalar_t[dsep*(dsep+2*dupd)]);
    host_Schur_.reset(new scalar_t[dupd*dupd]);
    {
      auto fmem = host_factors_.get();
      F11_ = DenseMW_t(dsep, dsep, fmem, dsep); fmem += dsep*dsep;
      F12_ = DenseMW_t(dsep, dupd, fmem, dsep); fmem += dsep*dupd;
      F21_ = DenseMW_t(dupd, dsep, fmem, dupd);
    }
    F22_ = DenseMW_t(dupd, dupd, host_Schur_.get(), dupd);
    F11_.zero(); F12_.zero();
    F21_.zero(); F22_.zero();
    A.extract_front
      (F11_, F12_, F21_, this->sep_begin_, this->sep_end_,
       this->upd_, task_depth);
    if (lchild_) {
#pragma omp parallel
#pragma omp single
      lchild_->extend_add_to_dense(F11_, F12_, F21_, F22_, this, 0);
    }
    if (rchild_) {
#pragma omp parallel
#pragma omp single
      rchild_->extend_add_to_dense(F11_, F12_, F21_, F22_, this, 0);
    }
    // TaskTimer tl("");
    // tl.start();
    if (dsep) {
      gpu::Handle h;
      auto lwork = gpu::getrf_buffersize<scalar_t>(h, dsep);
      gpu::DeviceMemory<scalar_t> dm11(dsep*dsep + lwork);
      gpu::DeviceMemory<int> dpiv(dsep+1); // and ierr
      DenseMW_t dF11(dsep, dsep, dm11, dsep);
      gpu::copy_host_to_device(dF11, F11_);
      gpu::getrf(h, dF11, dm11 + dsep*dsep, lwork,
                 gpu::nopiv() ? nullptr : dpiv.as<int>(), dpiv+dsep);
      if (opts.replace_tiny_pivots())
        gpu::replace_pivots
          (F11_.rows(), dF11.data(), opts.pivot_threshold());
      int info;
      gpu::copy_device_to_host(&info, dpiv+dsep, 1);
      if (info) err_code = ReturnCode::ZERO_PIVOT;
      pivot_mem_.resize(dsep);
      piv_ = pivot_mem_.data();
      gpu::copy_device_to_host(piv_, dpiv.as<int>(), dsep);
      gpu::copy_device_to_host(F11_, dF11);
      if (gpu::nopiv() && !nopiv_check(F11_, piv_, this->sep_begin_))
        err_code = ReturnCode::ZERO_PIVOT;
      if (dupd) {
        gpu::DeviceMemory<scalar_t> dm12(dsep*dupd);
        DenseMW_t dF12(dsep, dupd, dm12, dsep);
        gpu::copy_host_to_device(dF12, F12_);
        getrs_np(h, dF11, dpiv, dF12, dpiv+dsep);
        gpu::copy_device_to_host(F12_, dF12);
        dm11.release();
        gpu::DeviceMemory<scalar_t> dm2122((dsep+dupd)*dupd);
        DenseMW_t dF21(dupd, dsep, dm2122, dupd);
        DenseMW_t dF22(dupd, dupd, dm2122+(dsep*dupd), dupd);
        gpu::copy_host_to_device(dF21, F21_);
        gpu::copy_host_to_device(dF22, host_Schur_.get());
        gpu::gemm(h, Trans::N, Trans::N, scalar_t(-1.),
                  dF21, dF12, scalar_t(1.), dF22);
        gpu::copy_device_to_host(host_Schur_.get(), dF22);
      }
    }
    // count flops
    auto level_flops = LU_flops(F11_) +
      gemm_flops(Trans::N, Trans::N, scalar_t(-1.), F21_, F12_, scalar_t(1.)) +
      trsm_flops(Side::L, scalar_t(1.), F11_, F12_) +
      trsm_flops(Side::R, scalar_t(1.), F11_, F21_);
    (void)level_flops;
    STRUMPACK_FULL_RANK_FLOPS(level_flops);
    // if (opts.verbose()) {
    //   auto level_time = tl.elapsed();
    //   std::cout << "#   GPU Factorization complete, took: "
    //             << level_time << " seconds, "
    //             << level_flops / 1.e9 << " GFLOPS, "
    //             << (float(level_flops) / level_time) / 1.e9
    //             << " GFLOP/s" << std::endl;
    // }
    return err_code;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontGPU<scalar_t,integer_t>::multifrontal_factorization
  (const SpMat_t& A, const SPOptions<scalar_t>& opts,
   int etree_level, int task_depth) {
    ReturnCode err_code = ReturnCode::SUCCESS;
    const int max_streams = opts.gpu_streams();
    std::vector<gpu::Handle> handles(max_streams);
    const int lvls = this->levels();
    std::vector<LInfo_t> ldata(lvls);
    {
      std::vector<std::vector<F_t*>> fp(lvls);
      try {
        this->get_level_fronts_gpu(fp);
      } catch (...) {
        return split_smaller(A, opts, etree_level, task_depth);
      }
      for (int l=lvls-1; l>=0; l--)
        ldata[l] = LInfo_t(fp[l], handles[0], max_streams, &A);
    }

    // device solve, only for the whole tree (serial solver)
    const int gmode = (etree_level == 0) ? gpu::solve_mode() : 0;
    const bool host_copy = (gmode != 2);
    dev_fac_.release();
    dev_piv_.release();
    sd_.reset();
    std::size_t kept_fac = 0, kept_piv = 0;   // [.] scalars and pivots kept on the device
    if (gmode)
      for (auto& L : ldata) {
        kept_fac += L.factor_size;
        kept_piv += L.piv_size;
      }
    auto peak_dmem = peak_device_memory(ldata);
    if (peak_dmem + sizeof(scalar_t)*kept_fac + sizeof(int)*kept_piv
        >= 0.9 * gpu::available_memory()) {
      if (gmode)
        std::cerr << "STRUMPACK_GPU_SOLVE: factors do not fit in GPU memory,"
          " the solve runs on the host" << std::endl;
      if (opts.verbose())
        std::cout << "# Factorization does not fit in GPU memory, "
          "splitting in smaller traversals." << std::endl;
      return split_smaller(A, opts, etree_level, task_depth);
    }

    std::vector<gpu::Stream> streams(max_streams);
    gpu::Stream copy_stream;
    for (int i=0; i<max_streams; i++)
      handles[i].set_stream(streams[i]);
    std::size_t max_small_fronts = 0, max_pinned = 0;
    for (int l=lvls-1; l>=0; l--) {
      auto& L = ldata[l];
      max_small_fronts = std::max(max_small_fronts, L.N8+L.N16+L.N24+L.N32);
      for (auto& f : L.f) {
        const std::size_t dsep = f->dim_sep();
        const std::size_t dupd = f->dim_upd();
        std::size_t fs = dsep*(dsep + 2*dupd);
        max_pinned = std::max(max_pinned, fs);
      }
      max_pinned = std::max(max_pinned, L.factors_small);
    }
    gpu::HostMemory<scalar_t> pinned(2*max_pinned);
    gpu::HostMemory<gpu::FrontData<scalar_t>> fdata(max_small_fronts);
    std::size_t peak_hea_mem = 0;
    for (int l=lvls-1; l>=0; l--)
      peak_hea_mem = std::max(peak_hea_mem, ldata[l].ea_bytes);
    gpu::HostMemory<char> hea_mem(peak_hea_mem);
    gpu::DeviceMemory<char> all_dmem(peak_dmem);
    if (gmode) {
      dev_fac_ = gpu::DeviceMemory<scalar_t>(kept_fac);
      dev_piv_ = gpu::DeviceMemory<int>(gpu::nopiv() ? 0 : kept_piv);
    }
    std::size_t fac_off = 0, piv_off = 0;   // [.] position of this level in dev_fac_ and dev_piv_
    char* old_work = nullptr;
    for (int l=lvls-1; l>=0; l--) {
      // TaskTimer tl("");
      // tl.start();
      auto& L = ldata[l];
      // if (opts.verbose()) L.print_info(l, lvls);
      try {
        char *work_mem = nullptr, *dea_mem = nullptr;
        scalar_t* dev_factors = nullptr;
        if (l % 2) {
          work_mem = all_dmem;
          dea_mem = work_mem + L.work_bytes;
          dev_factors = gpu::aligned_ptr<scalar_t>(dea_mem + L.ea_bytes);
        } else {
          work_mem = all_dmem + peak_dmem - L.work_bytes;
          dea_mem = work_mem - L.ea_bytes;
          dev_factors = gpu::aligned_ptr<scalar_t>(dea_mem - L.factor_bytes);
        }
        gpu::memset<scalar_t>(work_mem, 0, L.Schur_size);
        gpu::memset<scalar_t>(dev_factors, 0, L.factor_size);
        L.set_factor_pointers(dev_factors);
        L.set_work_pointers(work_mem, max_streams);
        old_work = work_mem;

        // default stream
        front_assembly(A, L, hea_mem, dea_mem);
        gpu::Event e_assemble;
        e_assemble.record();

        // default stream
        factor_small_fronts(L, fdata, L.dev_getrf_err, opts);
        gpu::Event e_small;
        e_small.record();

        for (auto& s : streams)
          e_assemble.wait(s);

        // larger fronts in multiple streams.  Copy back in nchunks
        // chunks, but a single chunk cannot be larger than the pinned
        // buffer
        const int nchunks = 16;
        std::size_t Bf = (L.f.size()-L.small_fronts + nchunks - 1) / nchunks;
        std::vector<std::size_t> chunks, factors_chunk;
        for (std::size_t n=L.small_fronts, fc=0, c=0; n<L.f.size(); n++) {
          auto& f = *(L.f[n]);
          const std::size_t dsep = f.dim_sep();
          const std::size_t dupd = f.dim_upd();
          std::size_t size_front = dsep * (dsep + 2*dupd);
          if (c == Bf || fc + size_front > max_pinned) {
            chunks.push_back(c);
            factors_chunk.push_back(fc);
            c = fc = 0;
          }
          c++;
          fc += size_front;
          if (n == L.f.size()-1) { // final chunk
            chunks.push_back(c);
            factors_chunk.push_back(fc);
          }
        }

        e_small.wait(copy_stream);
        scalar_t* host_factors = nullptr;
        if (host_copy) {
          gpu::copy_device_to_host_async<scalar_t>
            (pinned, dev_factors, L.factors_small, copy_stream);
          STRUMPACK_ADD_MEMORY(L.factor_bytes);
          L.f[0]->host_factors_.reset(new scalar_t[L.factor_size]);
          host_factors = L.f[0]->host_factors_.get();
        }
        copy_stream.synchronize();
        if (host_copy) {
#pragma omp parallel for
          for (std::size_t i=0; i<L.factors_small; i++)
            host_factors[i] = pinned[i];
          host_factors += L.factors_small;
        }

        if (!chunks.empty()) {
          scalar_t* pin[2] = {pinned.template as<scalar_t>(),
            pinned.template as<scalar_t>() + max_pinned};
          std::vector<gpu::Event> events(chunks.size());

          for (std::size_t c=0, n=L.small_fronts; c<chunks.size(); c++) {
            int s = c % streams.size(), n0 = n;
#pragma omp parallel
#pragma omp single
            {
              if (c && host_copy) {
#pragma omp task
                {
                  copy_stream.synchronize();
                  auto fc = factors_chunk[c-1];
#if defined(STRUMPACK_USE_OPENMP_TASKLOOP)
#pragma omp taskloop //num_tasks(omp_get_num_threads()-1)
#endif
                  for (std::size_t i=0; i<fc; i++)
                    host_factors[i] = pin[(c-1) % 2][i];
                  host_factors += fc;
                }
              }
#pragma omp task
              {
                for (std::size_t ci=0; ci<chunks[c]; ci++, n++) {
                  auto& f = *(L.f[n]);
                  gpu::getrf
                    (handles[s], f.F11_, L.dev_getrf_work + s * L.getrf_work_size,
                     L.getrf_work_size, gpu::nopiv() ? nullptr : f.piv_,
                     L.dev_getrf_err + n);
                  if (opts.replace_tiny_pivots())
                    gpu::replace_pivots
                      (f.dim_sep(), f.F11_.data(),
                       opts.pivot_threshold(), &streams[s]);
                  if (f.dim_upd()) {
                    getrs_np
                      (handles[s], f.F11_, f.piv_,
                       f.F12_, L.dev_getrf_err + n,
                       L.dev_getrf_work + s * L.getrf_work_size,
                       L.getrf_work_size);
                    gpu::gemm
                      (handles[s], Trans::N, Trans::N,
                       scalar_t(-1.), f.F21_, f.F12_, scalar_t(1.), f.F22_);
                  }
                }
                events[c].record(streams[s]);
                events[c].wait(copy_stream);
                if (host_copy) {
                  auto& f = *(L.f[n0]);
                  gpu::copy_device_to_host_async<scalar_t>
                    (pin[c % 2], f.F11_.data(), factors_chunk[c], copy_stream);
                }
              }
            }
          }
          copy_stream.synchronize();
          if (host_copy) {
            auto fc = factors_chunk.back();
#pragma omp parallel for
            for (std::size_t i=0; i<fc; i++)
              host_factors[i] = pin[(chunks.size()-1) % 2][i];
          }
        }

        copy_stream.synchronize();
        // all work of this level is done, keep its factors and pivots
        if (gmode) {
          scalar_t* kf = dev_fac_.template as<scalar_t>() + fac_off;
          int* kp = gpu::nopiv() ? nullptr : dev_piv_.template as<int>() + piv_off;
          gpu::copy_device_to_device(kf, dev_factors, L.factor_size);
          if (kp) gpu::copy_device_to_device(kp, L.f[0]->piv_, L.piv_size);
          L.set_device_pointers(kf, kp);
          fac_off += L.factor_size;
          piv_off += L.piv_size;
        }
        if (host_copy) {
          L.f[0]->pivot_mem_.resize(L.piv_size);
          gpu::copy_device_to_host
            (L.f[0]->pivot_mem_.data(), L.f[0]->piv_, L.piv_size);
          L.set_factor_pointers(L.f[0]->host_factors_.get());
          L.set_pivot_pointers(L.f[0]->pivot_mem_.data());
        } else {
          L.set_factor_pointers(L.f[0]->dfac_);
          for (auto F : L.f) {
            F->piv_ = F->dpiv_;
            F->host_ok_ = false;
          }
        }
        if (gpu::nopiv())
          for (auto F : L.f) {
            const std::size_t dsep = F->dim_sep();
            if (F->host_ok_) {
              if (!nopiv_check(F->F11_, F->piv_, F->sep_begin_))
                err_code = ReturnCode::ZERO_PIVOT;
            } else {
              DenseM_t Fh(dsep, dsep);
              std::vector<int> ph(dsep);
              gpu::copy_device_to_host(Fh, F->dfac_);
              if (!nopiv_check(Fh, ph.data(), F->sep_begin_))
                err_code = ReturnCode::ZERO_PIVOT;
            }
          }

        std::vector<int> getrf_infos(L.f.size());
        gpu::copy_device_to_host
          (getrf_infos.data(), L.dev_getrf_err, L.f.size());
        for (auto ierr : getrf_infos)
          if (ierr) {
            err_code = ReturnCode::ZERO_PIVOT;
            break;
          }
        // the host copy and the inertia keep the LU factors, the device copy of F11 of the large fronts becomes the inverse
        if (gmode && gpu::solve_inv()) {
          std::vector<InvFront<scalar_t>> fr;
          std::vector<FrontGPU*> fp;
          for (auto F : L.f)
            if (F->dim_sep() > solve_nsmall) {
              fr.push_back({std::size_t(F->dim_sep()), F->dfac_, F->dpiv_});
              fp.push_back(F);
            }
          std::vector<std::vector<scalar_t>> dg;
          invert_fronts<scalar_t>(fr, dg, gpu::solve_inv());
          if (!host_copy)
            for (std::size_t i=0; i<fp.size(); i++) fp[i]->diag_ = std::move(dg[i]);
        }
      } catch (const std::bad_alloc& e) {
        std::cerr << "Out of memory" << std::endl;
        abort();
      }
      long long level_flops, small_flops;
      L.flops(level_flops, small_flops);
      STRUMPACK_FULL_RANK_FLOPS(level_flops);
      STRUMPACK_FLOPS(small_flops);
      // if (opts.verbose()) {
      //   auto level_time = tl.elapsed();
      //   std::cout << "#   GPU Factorization complete, took: "
      //             << level_time << " seconds, "
      //             << level_flops / 1.e9 << " GFLOPS, "
      //             << (float(level_flops) / level_time) / 1.e9
      //             << " GFLOP/s" << std::endl;
      // }
    }
    const std::size_t dupd = dim_upd();
    if (dupd) { // get the contribution block from the device
      host_Schur_.reset(new scalar_t[dupd*dupd]);
      gpu::copy_device_to_host
        (host_Schur_.get(), reinterpret_cast<scalar_t*>(old_work), dupd*dupd);
      F22_ = DenseMW_t(dupd, dupd, host_Schur_.get(), dupd);
    }
    return err_code;
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::fwd_solve_phase2
  (DenseM_t& b, DenseM_t& bupd, int etree_level, int task_depth) const {
    check_host_factors();
    if (dim_sep()) {
      DenseMW_t bloc(dim_sep(), b.cols(), b, this->sep_begin_, 0);
      F11_.solve_LU_in_place(bloc, piv_, task_depth);
      if (dim_upd()) {
        if (b.cols() == 1)
          gemv(Trans::N, scalar_t(-1.), F21_, bloc,
               scalar_t(1.), bupd, task_depth);
        else
          gemm(Trans::N, Trans::N, scalar_t(-1.), F21_, bloc,
               scalar_t(1.), bupd, task_depth);
      }
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::bwd_solve_phase1
  (DenseM_t& y, DenseM_t& yupd, int etree_level, int task_depth) const {
    check_host_factors();
    if (dim_sep()) {
      DenseMW_t yloc(dim_sep(), y.cols(), y, this->sep_begin_, 0);
      if (y.cols() == 1) {
        if (dim_upd())
          gemv(Trans::N, scalar_t(-1.), F12_, yupd,
               scalar_t(1.), yloc, task_depth);
      } else {
        if (dim_upd())
          gemm(Trans::N, Trans::N, scalar_t(-1.), F12_, yupd,
               scalar_t(1.), yloc, task_depth);
      }
    }
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontGPU<scalar_t,integer_t>::node_inertia
  (integer_t& neg, integer_t& zero, integer_t& pos) const {
    using real_t = typename RealType<scalar_t>::value_type;
    const std::size_t n = dim_sep();
    std::vector<scalar_t> Fh;
    std::vector<int> ph;
    const scalar_t* D = F11_.data();
    const int* P = piv_;
    if (!host_ok_) {
      // only the device holds the factor, fetch F11 (the diagonal saved before its inversion, if inverted) and the pivots
      Fh.resize(n*n);
      ph.resize(n);
      if (diag_.size())
        for (std::size_t i=0; i<n; i++) Fh[i+i*n] = diag_[i];
      else gpu::copy_device_to_host(Fh.data(), dfac_, n*n);
      if (dpiv_) gpu::copy_device_to_host(ph.data(), dpiv_, n);
      else std::iota(ph.begin(), ph.end(), 1);
      D = Fh.data();
      P = ph.data();
    }
    for (std::size_t i=0; i<n; i++) {
      if (P[i] != int(i+1)) return ReturnCode::INACCURATE_INERTIA;
      auto absFii = std::real(D[i+i*n]);
      if (absFii > real_t(0.)) pos++;
      else if (absFii < real_t(0.)) neg++;
      else if (absFii == real_t(0.)) zero++;
      else std::cerr << "F(" << i << "," << i << ")=" << D[i+i*n] << std::endl;
    }
    return ReturnCode::SUCCESS;
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::check_host_factors() const {
    if (host_ok_) return;
    std::cerr << "STRUMPACK_GPU_SOLVE=2 skipped the host copy of the factors, "
      "the host solve is not available" << std::endl;
    abort();
  }

  // Solve on the device when this front holds the device factors (STRUMPACK_GPU_SOLVE), else on the host.
  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::multifrontal_solve(DenseM_t& b) const {
    if (dev_fac_.size() && b.ld() == b.rows()) gpu_solve(b);
    else {
      check_host_factors();
      F_t::multifrontal_solve(b);
    }
  }

  // Forward sweep bottom up and backward sweep top down over the levels, as FrontMAGMA::gpu_solve. The rhs goes to the device once and comes back once. Small fronts of a level go through one batched kernel. Large fronts go through the vendor getrs (two trsm without pivoting) and gemm one front at a time, or with STRUMPACK_GPU_SOLVE_BATCH through the pivot kernel and grouped batched trsm and gemm. All work is on the default stream of the handle, so it is ordered and the only host waits are the two copies of the rhs (with BATCH the per level zeroing is asynchronous as well).
  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::gpu_solve(DenseM_t& b) const {
#if defined(STRUMPACK_USE_HIP)
    std::cerr << "STRUMPACK_GPU_SOLVE is not available with HIP" << std::endl;
    abort();
#else
    using TM = SolveTimer;
    TM tm;
    if (!sd_) sd_.reset(new SolveData(this));
    auto& S = *sd_;
    const int nrhs = b.cols(), lvls = S.lv.size();
    const std::size_t n = b.rows();
    const bool batch = gpu::solve_batch(), np = gpu::nopiv();
    const int inv = gpu::solve_inv();
    if (tm.on) gpu::synchronize_default_stream();
    auto ts = TM::clk::now();
    if (S.nrhs != nrhs) S.set_rhs(n, nrhs);
    if (tm.on) {
      gpu::synchronize_default_stream();
      tm.setup = TM::sec(TM::clk::now() - ts);
    }
    tm.start(lvls);
    scalar_t *db = S.d_b, *dwork = S.d_work, *dt = inv ? static_cast<scalar_t*>(S.d_t) : nullptr;
    int* dinfo = S.d_info;
    auto dad = static_cast<gpu::AssembleData<scalar_t>*>(S.d_ad);
    auto dfd = static_cast<gpu::FrontData<scalar_t>*>(S.d_fd);
    gpu::copy_host_to_device<scalar_t>(db, b);
    tm.lap(tm.h2d);
    for (int l=lvls-1; l>=0; l--) {
      auto& L = S.lv[l];
      auto& B = S.bat[l];
      const unsigned int nf = L.f.size();
      if (L.upd) {
        if (batch) gpu::memset_async<scalar_t>(S.d_bu[l%2], 0, L.upd*nrhs);
        else gpu::memset<scalar_t>(S.d_bu[l%2], 0, L.upd*nrhs);
      }
      tm.lap(l, TM::FWD, TM::ZERO);
      if (l != lvls-1)
        gpu::extend_add_rhs(n, nrhs, nf, &S.h_ad[L.pos], dad + L.pos);
      tm.lap(l, TM::FWD, TM::EA);
      gpu::solve_small_fwd(n, nrhs, L.ns, dfd + L.pos, dad + L.pos);
      tm.lap(l, TM::FWD, TM::SMALL);
      if (inv == 2 && !np)
        gpu::swap_rhs(n, nrhs, nf - L.ns, dfd + L.pos + L.ns, dad + L.pos + L.ns);
      if (inv && L.hi != L.lo)
        gpu::device_copy_2D(dt + L.lo, n*sizeof(scalar_t), db + L.lo, n*sizeof(scalar_t),
                            (L.hi-L.lo)*sizeof(scalar_t), nrhs, gpu::CopyDir::D2D);
      const bool grp = batch && inv != 2;
      if (grp && inv) {
        gpu::gemm_grouped(S.h, Trans::N, Trans::N, scalar_t(1.), scalar_t(0.),
                          B.gi.data(), B.gi.size(), B.trA, B.trT, B.trB);
        gpu::gemm_grouped(S.h, Trans::N, Trans::N, scalar_t(-1.), scalar_t(1.),
                          B.gf.data(), B.gf.size(), B.f21, B.rhs, B.upd);
      } else if (grp) {
        if (!np) gpu::swap_rhs(n, nrhs, nf - L.ns, dfd + L.pos + L.ns,
                               dad + L.pos + L.ns);
        const scalar_t* const* tA = B.trA;
        gpu::trsm_grouped(S.h, Side::L, UpLo::L, Trans::N, Diag::U,
                          scalar_t(1.), B.tr.data(), B.tr.size(), tA, B.trB);
        gpu::trsm_grouped(S.h, Side::L, UpLo::U, Trans::N, Diag::N,
                          scalar_t(1.), B.tr.data(), B.tr.size(), tA, B.trB);
        gpu::gemm_grouped(S.h, Trans::N, Trans::N, scalar_t(-1.), scalar_t(1.),
                          B.gf.data(), B.gf.size(), B.f21, B.rhs, B.upd);
      } else
        for (std::size_t i=L.ns; i<nf; i++) {
          const std::size_t d1 = L.f[i]->dim_sep(), d2 = L.f[i]->dim_upd();
          if (!d1) continue;
          scalar_t* A = L.f[i]->dfac_;
          DenseMW_t F11(d1, d1, A, d1), fb(d1, nrhs, db + L.f[i]->sep_begin_, n);
          if (inv == 2) {
            DenseMW_t ft(d1, nrhs, dt + L.f[i]->sep_begin_, n);
            gpu::trmm(S.h, Side::L, UpLo::L, Trans::N, Diag::U, scalar_t(1.), F11, ft, ft);
            gpu::trmm(S.h, Side::L, UpLo::U, Trans::N, Diag::N, scalar_t(1.), F11, ft, fb);
          } else if (inv) {
            DenseMW_t ft(d1, nrhs, dt + L.f[i]->sep_begin_, n);
            gpu::gemm(S.h, Trans::N, Trans::N, scalar_t(1.), F11, ft, scalar_t(0.), fb);
          } else
            getrs_np(S.h, F11, L.f[i]->dpiv_, fb, dinfo, dwork, S.lwork);
          if (d2) {
            DenseMW_t F21(d2, d1, A + d1*d1 + d1*d2, d2),
              fbu(d2, nrhs, S.bu[L.pos+i], d2);
            gpu::gemm(S.h, Trans::N, Trans::N, scalar_t(-1.), F21, fb,
                      scalar_t(1.), fbu);
          }
        }
      tm.lap(l, TM::FWD, TM::LARGE);
    }
    for (int l=0; l<lvls; l++) {
      auto& L = S.lv[l];
      auto& B = S.bat[l];
      const unsigned int nf = L.f.size();
      if (l != 0) {
        gpu::solve_small_bwd(n, nrhs, L.ns, dfd + L.pos, dad + L.pos);
        tm.lap(l, TM::BWD, TM::SMALL);
        if (batch)
          gpu::gemm_grouped(S.h, Trans::N, Trans::N, scalar_t(-1.), scalar_t(1.),
                            B.gb.data(), B.gb.size(), B.f12, B.upd, B.rhs);
        else
          for (std::size_t i=L.ns; i<nf; i++) {
            const std::size_t d1 = L.f[i]->dim_sep(), d2 = L.f[i]->dim_upd();
            if (!d1 || !d2) continue;
            DenseMW_t F12(d1, d2, L.f[i]->dfac_ + d1*d1, d1),
              fb(d1, nrhs, db + L.f[i]->sep_begin_, n),
              fbu(d2, nrhs, S.bu[L.pos+i], d2);
            gpu::gemm(S.h, Trans::N, Trans::N, scalar_t(-1.), F12, fbu,
                      scalar_t(1.), fb);
          }
        tm.lap(l, TM::BWD, TM::LARGE);
      }
      if (l != lvls-1)
        gpu::extract_rhs(n, nrhs, nf, &S.h_ad[L.pos], dad + L.pos);
      tm.lap(l, TM::BWD, TM::EXTR);
    }
    gpu::copy_device_to_host<scalar_t>(b, db);
    tm.lap(tm.d2h);
    if (tm.on) tm.total = TM::sec(TM::clk::now() - tm.tstart);
    if (tm.on) {
      std::vector<std::array<std::size_t,3>> info;
      for (auto& L : S.lv) info.push_back({L.f.size(), L.ns, L.f.size() - L.ns});
      tm.print(info, nrhs, batch, np, inv, S.ncalls);
    }
#endif
  }

  // explicit template instantiations
  template class FrontGPU<float,int>;
  template class FrontGPU<double,int>;
  template class FrontGPU<std::complex<float>,int>;
  template class FrontGPU<std::complex<double>,int>;

  template class FrontGPU<float,long int>;
  template class FrontGPU<double,long int>;
  template class FrontGPU<std::complex<float>,long int>;
  template class FrontGPU<std::complex<double>,long int>;

  template class FrontGPU<float,long long int>;
  template class FrontGPU<double,long long int>;
  template class FrontGPU<std::complex<float>,long long int>;
  template class FrontGPU<std::complex<double>,long long int>;

} // end namespace strumpack
