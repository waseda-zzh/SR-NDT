#include "ndt_cpu/NormalDistributionsTransform.h"
#include "ndt_cpu/ThreadPool.h"
#include "ndt_cpu/debug.h"
#include <cmath>
#include <iostream>
#include <pcl/common/transforms.h>
#include <Eigen/Core>
#include <numeric>

#include <algorithm>
#include <thread>
#include <chrono>
#include <unordered_map>
#include <array>


namespace cpu {

template <typename PointSourceType, typename PointTargetType>
NormalDistributionsTransform<PointSourceType, PointTargetType>::NormalDistributionsTransform()
{
  gauss_d1_ = gauss_d2_ = 0;
  outlier_ratio_ = 0.55;
  step_size_ = 0.1;
  resolution_ = 1.0f;
  trans_probability_ = 0;

  frame = 0;
  dyn_filter_ms_ = 0.0;
  double gauss_c1, gauss_c2, gauss_d3;

  gauss_c1 = 10.0 * (1 - outlier_ratio_);
  gauss_c2 = outlier_ratio_ / pow (resolution_, 3);
  gauss_d3 = -log (gauss_c2);
  gauss_d1_ = -log ( gauss_c1 + gauss_c2 ) - gauss_d3;
  gauss_d2_ = -2 * log ((-log ( gauss_c1 * exp ( -0.5 ) + gauss_c2 ) - gauss_d3) / gauss_d1_);

  transformation_epsilon_ = 0.1;
  max_iterations_ = 35;
  real_iterations_ = 0;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::setStepSize(double step_size)
{
  step_size_ = step_size;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::updateWeight(double semanticWeight, double geometricWeight){
  weight_geometry = geometricWeight;
  weight_semantic = semanticWeight;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::setWeight(double geometry_weight, double semantic_weight, int thread_num_)
{
  weight_geometry = geometry_weight;
  semantic_dose_ = semantic_weight;
  weight_semantic = 0.0;
  weight_calibrated_ = false;
  calib_gnorm_.clear();
  calib_snorm_.clear();
  thread_num = thread_num_;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::setSemantic(bool useSemantic)
{
  useSemantic_ = useSemantic;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::setResolution(float resolution)
{
  resolution_ = resolution;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::setCircularResolution(double r, double t, double z)
{
  resolution_radical = r;
  resolution_theta = t;
  resolution_height = z;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::setOutlierRatio(double olr)
{
  outlier_ratio_ = olr;
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::getStepSize() const
{
  return step_size_;
}

template <typename PointSourceType, typename PointTargetType>
float NormalDistributionsTransform<PointSourceType, PointTargetType>::getResolution() const
{
  return resolution_;
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::getOutlierRatio() const
{
  return outlier_ratio_;
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::getTransformationProbability() const
{
  return trans_probability_;
}

template <typename PointSourceType, typename PointTargetType>
int NormalDistributionsTransform<PointSourceType, PointTargetType>::getRealIterations()
{
   return real_iterations_;
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::auxilaryFunction_PsiMT(double a, double f_a, double f_0, double g_0, double mu)
{
  return (f_a - f_0 - mu * g_0 * a);
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::auxilaryFunction_dPsiMT(double g_a, double g_0, double mu)
{
  return (g_a - mu * g_0);
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::setInputTarget(typename pcl::PointCloud<PointTargetType>::Ptr input)
{
  Registration<PointSourceType, PointTargetType>::setInputTarget(input);

  if (input->points.size() > 0) {
#ifdef SNDT_CUBIC
    voxel_grid_.setLeafSize(resolution_radical, resolution_radical, resolution_height);
#else
    voxel_grid_.setLeafSize(resolution_radical, resolution_theta, resolution_height);
#endif
    voxel_grid_.setInput(input);
  }
}

static double kl_divergence(const std::vector<double>& P,
                            const std::vector<double>& Q) {
    double sum = 0.0;
    const double eps = 1e-12;
    for (size_t i = 0; i < P.size(); ++i) {
        double p = P[i];
        double q = Q[i] + eps;
        if (p > 0.0) {
            sum += p * std::log(p / q);
        }
    }
    return sum;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::computeTransformation(const Eigen::Matrix<float, 4, 4> &guess)
{
  nr_iterations_ = 0;
  converged_ = false;

  double gauss_c1, gauss_c2, gauss_d3;

  gauss_c1 = 10 * ( 1 - outlier_ratio_);
  gauss_c2 = outlier_ratio_ / (resolution_radical * resolution_theta * resolution_height);
  gauss_d3 = - log(gauss_c2);
  gauss_d1_ = -log(gauss_c1 + gauss_c2) - gauss_d3;
  gauss_d2_ = -2 * log((-log(gauss_c1 * exp(-0.5) + gauss_c2) - gauss_d3) / gauss_d1_);

  double t0 = omp_get_wtime();

  if(useSemantic_ && dyn_filter_mode_ != 0){
    typename pcl::PointCloud<PointSourceType>::Ptr source_in_target(new pcl::PointCloud<PointSourceType>);
    pcl::transformPointCloud(*source_cloud_, *source_in_target, guess);

    std::vector<int> all_del;

    if (dyn_filter_mode_ == 2) {
      const int N = static_cast<int>(source_cloud_->points.size());
      for (int idx = 0; idx < N; ++idx) {
        const int lbl = static_cast<int>(source_cloud_->points[idx].intensity * 20.0 / 65535.0);
        if (lbl < 1 || lbl > 8) continue;
        const int vid = voxel_grid_.voxelId(source_in_target->points[idx]);
        if (vid < 0 || vid >= voxel_grid_.getVoxelNum()) continue;
        if (voxel_grid_.getPointsNumInVoxel(vid) < 6) continue;
        const std::vector<double> &sem = voxel_grid_.getSemanticPercentage(vid);
        if (sem.empty()) continue;
        double veh_mass = 0.0;
        for (int c = 1; c <= 8; ++c) veh_mass += sem[c];
        if (veh_mass < dyn_point_tau_) all_del.push_back(idx);
      }
    } else {
#ifdef SNDT_CUBIC
    trans_voxel_grid.setLeafSize(resolution_radical, resolution_radical, resolution_height);
#else
    trans_voxel_grid.setLeafSize(resolution_radical, resolution_theta, resolution_height);
#endif
    trans_voxel_grid.setInput(source_in_target);

    const int voxelsInSource = voxel_grid_.getVoxelNum();
    const int V = trans_voxel_grid.getVoxelNum();

    unsigned hc = std::thread::hardware_concurrency();
    int nthreads = hc ? static_cast<int>(hc) : 4;
    if (nthreads < 2)
      nthreads = 2;
    if (nthreads > 32)
      nthreads = 32;

    auto worker = [&](int beg, int end, std::vector<int>& out_local) {
      out_local.clear();
      out_local.reserve(1024);

      std::vector<double> semanticInSource, semanticInTrans, middle;
      semanticInSource.reserve(20);
      semanticInTrans.reserve(20);
      middle.resize(20);

      for (int id = beg; id < end; ++id) {
        const int pointsInVoxel = trans_voxel_grid.getPointsNumInVoxel(id);
        if (pointsInVoxel < 3) continue;

        const Eigen::Vector3d center = trans_voxel_grid.getCentroid(id);
        PointSourceType centerPoint; centerPoint.x=center(0);centerPoint.y=center(1);centerPoint.z=center(2);

        const int idInSource = voxel_grid_.voxelId(centerPoint);

        if (idInSource >= voxelsInSource || idInSource < 0) {
          semanticInSource.assign(20, 0.0);
        } else {
          semanticInSource = voxel_grid_.getSemanticPercentage(idInSource);
        }
        if (semanticInSource.empty()) semanticInSource.assign(20, 0.0);

        semanticInTrans = trans_voxel_grid.getSemanticPercentage(id);
        for (int mi = 0; mi < 20; ++mi)
          middle[mi] = 0.5 * (semanticInSource[mi] + semanticInTrans[mi]);

        const double D1 = kl_divergence(semanticInSource, middle);
        const double D2 = kl_divergence(semanticInTrans, middle);
        const double JS = 0.5 * (D1 + D2);

        if (JS > 0.25) {
          bool dyn_labels[20] = {false};
          constexpr double DELTA_MIN = 0.1;
          for (int i = 0; i < 20; ++i) {
            double delta = semanticInTrans[i] - semanticInSource[i];
            if (std::fabs(delta) > DELTA_MIN &&
                (i==0 || i==1 || i==2 || i==3 || i==4 || i==5 || i==6 || i==7 || i==8)) {
              dyn_labels[i] = true;
            }
          }

          const auto& pointsInGrid = trans_voxel_grid.getPointsInVoxel(id);
          for (int k = 0; k < (int)pointsInGrid.size(); ++k) {
            const int pid = pointsInGrid[k];
            const int label = static_cast<int>(source_cloud_->points[pid].intensity * 20 / 65535);
            if (label >= 0 && label < 20 && dyn_labels[label]) {
              out_local.push_back(pid);
            }
          }
        }
      }
    };

    std::vector<std::vector<int>> locals(nthreads);
    auto chunk = [&](int t){
      const int chunk_size = (V + nthreads - 1) / nthreads;
      const int beg = t * chunk_size;
      const int end = std::min(V, beg + chunk_size);
      return std::pair<int,int>(beg, end);
    };

    ThreadPool::instance().run(nthreads, [&](int t) {
      auto [beg, end] = chunk(t);
      if (beg < end) worker(beg, end, locals[t]);
    });

    size_t total = 0; for (auto& v: locals) total += v.size();
    all_del.reserve(total);
    for (auto& v : locals) all_del.insert(all_del.end(), v.begin(), v.end());
    }

    std::sort(all_del.begin(), all_del.end());
    all_del.erase(std::unique(all_del.begin(), all_del.end()), all_del.end());

    if (dyn_filter_mode_ == 2 && dyn_cluster_min_ > 1 && !all_del.empty()) {
      auto ckey = [](double x, double y, double z) {
        const int64_t kx = static_cast<int64_t>(std::floor(x / 1.0));
        const int64_t ky = static_cast<int64_t>(std::floor(y / 1.0));
        const int64_t kz = static_cast<int64_t>(std::floor(z / 1.0));
        return (kx * 73856093LL) ^ (ky * 19349663LL) ^ (kz * 83492791LL);
      };
      std::unordered_map<int64_t, std::vector<int>> cgrid;
      std::vector<std::array<int64_t, 3>> cell_of(all_del.size());
      for (size_t i = 0; i < all_del.size(); ++i) {
        const auto &p = source_cloud_->points[all_del[i]];
        cell_of[i] = {static_cast<int64_t>(std::floor(p.x / 1.0)),
                      static_cast<int64_t>(std::floor(p.y / 1.0)),
                      static_cast<int64_t>(std::floor(p.z / 1.0))};
        cgrid[ckey(p.x, p.y, p.z)].push_back(static_cast<int>(i));
      }
      std::vector<char> visited(all_del.size(), 0);
      std::vector<int> keep;
      keep.reserve(all_del.size());
      std::vector<int> stack, comp;
      for (size_t s = 0; s < all_del.size(); ++s) {
        if (visited[s]) continue;
        stack.assign(1, static_cast<int>(s));
        visited[s] = 1;
        comp.clear();
        while (!stack.empty()) {
          const int i = stack.back(); stack.pop_back();
          comp.push_back(i);
          const auto &c = cell_of[i];
          for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
              for (int dz = -1; dz <= 1; ++dz) {
                const int64_t k = ((c[0] + dx) * 73856093LL) ^
                                  ((c[1] + dy) * 19349663LL) ^
                                  ((c[2] + dz) * 83492791LL);
                const auto it = cgrid.find(k);
                if (it == cgrid.end()) continue;
                for (int j : it->second)
                  if (!visited[j]) { visited[j] = 1; stack.push_back(j); }
              }
        }
        if (static_cast<int>(comp.size()) >= dyn_cluster_min_)
          for (int i : comp) keep.push_back(all_del[i]);
      }
      std::sort(keep.begin(), keep.end());
      all_del.swap(keep);
    }

    if (!dyn_log_path_.empty() && !all_del.empty()) {
      if (!dyn_log_.is_open()) dyn_log_.open(dyn_log_path_, std::ios::out);
      for (int pid : all_del) {
        const auto &p = source_cloud_->points[pid];
        const int lbl = static_cast<int>(p.intensity * 20.0 / 65535.0);
        dyn_log_ << frame << " " << p.x << " " << p.y << " " << p.z << " " << lbl << "\n";
      }
      dyn_log_.flush();
    }

    {
      const size_t N = source_cloud_->points.size();
      std::vector<char> keep(N, 1);
      for (int pid : all_del) if (pid >= 0 && (size_t)pid < N) keep[pid] = 0;

      decltype(source_cloud_->points) new_points;
      new_points.reserve(N - all_del.size());

      for (size_t i = 0; i < N; ++i) {
          if (keep[i]) new_points.push_back(source_cloud_->points[i]);
      }
      source_cloud_->points.swap(new_points);
    }
  }

  double t1 = omp_get_wtime();
  dyn_filter_ms_ +=  (t1 - t0)*1000.0;
  frame++;
  std::cout << "-----------------------------------------------------------------" << std::endl;
  std::cout << "Average dynamic filter (ms): " << dyn_filter_ms_ / frame << std::endl;

  if (guess != Eigen::Matrix4f::Identity()) {
    final_transformation_ = guess;
    pcl::transformPointCloud(*source_cloud_, trans_cloud_, guess);
  }

  Eigen::Transform<float, 3, Eigen::Affine, Eigen::ColMajor> eig_transformation;
  eig_transformation.matrix() = final_transformation_;

  Eigen::Matrix<double, 6, 1> p, delta_p, score_gradient;
  Eigen::Vector3f init_translation = eig_transformation.translation();
  Eigen::Vector3f init_rotation = eig_transformation.rotation().eulerAngles(0, 1, 2);

  p << init_translation(0), init_translation(1), init_translation(2), init_rotation(0), init_rotation(1), init_rotation(2);

  Eigen::Matrix<double, 6, 6> hessian;

  double score = 0;
  double delta_p_norm;
  score = computeDerivatives(score_gradient, hessian, trans_cloud_, p);

  int points_number = static_cast<int>(source_cloud_->points.size());

  while (!converged_) {
    previous_transformation_ = transformation_;

    Eigen::JacobiSVD<Eigen::Matrix<double, 6, 6> > sv(hessian, Eigen::ComputeFullU | Eigen::ComputeFullV);
    delta_p = sv.solve(-score_gradient);

    delta_p_norm = delta_p.norm();
    if (delta_p_norm == 0 || delta_p_norm != delta_p_norm) {
      trans_probability_ = score / static_cast<double>(points_number);
      converged_ = delta_p_norm == delta_p_norm;
      return;
    }

    delta_p.normalize();

    delta_p_norm = computeStepLengthMT(p, delta_p, delta_p_norm, step_size_, transformation_epsilon_ / 2, score, score_gradient, hessian, trans_cloud_);

    delta_p *= delta_p_norm;

    transformation_ = (Eigen::Translation<float, 3>(static_cast<float>(delta_p(0)), static_cast<float>(delta_p(1)), static_cast<float>(delta_p(2))) *
              Eigen::AngleAxis<float>(static_cast<float>(delta_p(3)), Eigen::Vector3f::UnitX()) *
              Eigen::AngleAxis<float>(static_cast<float>(delta_p(4)), Eigen::Vector3f::UnitY()) *
              Eigen::AngleAxis<float>(static_cast<float>(delta_p(5)), Eigen::Vector3f::UnitZ())).matrix();

    p = p + delta_p;

    if (nr_iterations_ > max_iterations_ || (nr_iterations_ && (std::fabs(delta_p_norm) < transformation_epsilon_))) {
      converged_ = true;
    }

    nr_iterations_++;
  }

  if (!source_cloud_->points.empty()) {
    trans_probability_ = score / static_cast<double>(source_cloud_->points.size());
  }
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::computeDerivatives(
    Eigen::Matrix<double, 6, 1> &score_gradient,
    Eigen::Matrix<double, 6, 6> &hessian,
    typename pcl::PointCloud<PointSourceType> &trans_cloud,
    Eigen::Matrix<double, 6, 1> pose,
    bool compute_hessian)
{
  using Row6d = Eigen::Matrix<double, 1, 6>;

  score_gradient.setZero();
  hessian.setZero();

  computeAngleDerivatives(pose);

  Eigen::Matrix<double, 3, 6>  point_gradient;
  Eigen::Matrix<double, 18, 6> point_hessian;
  point_gradient.setZero();
  point_gradient.block<3,3>(0,0).setIdentity();
  point_hessian.setZero();

  const int n_points = static_cast<int>(source_cloud_->points.size());

#ifdef SNDT_CUBIC
  const double tau_x = voxel_grid_.getVoxelX() / 8.0;
  const double tau_y = voxel_grid_.getVoxelY() / 8.0;
  const double tau_z = voxel_grid_.getVoxelZ() / 8.0;
#else
  const double cvg_vr = voxel_grid_.getVoxelR();
  const double cvg_vz = voxel_grid_.getVoxelZ();
  const double tau_r = cvg_vr / 8.0;
  const double tau_z = cvg_vz / 8.0;
#endif

  struct VoxelAccum {
    double S_i = 0.0;
    std::array<double, 20> C_ic{};
    std::array<Row6d, 20> C_ic__T;
    Row6d S_i__T = Row6d::Zero();
    VoxelAccum() {
      C_ic.fill(0.0);
      for (auto &r : C_ic__T) r.setZero();
    }
  };
  using VoxelMap = std::unordered_map<int, VoxelAccum>;

  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int n_threads = static_cast<int>(hw);

  std::vector<Eigen::Matrix<double,6,1>, Eigen::aligned_allocator<Eigen::Matrix<double,6,1>>> grad_loc(n_threads);
  std::vector<Eigen::Matrix<double,6,6>, Eigen::aligned_allocator<Eigen::Matrix<double,6,6>>> hess_loc(n_threads);
  std::vector<double> geom_loc(n_threads, 0.0);
  std::vector<int>    cnt_loc(n_threads, 0);
  std::vector<VoxelMap> voxel_maps(n_threads);

  auto worker = [&](int tid){
    auto &g = grad_loc[tid];            g.setZero();
    auto &H = hess_loc[tid];            H.setZero();
    double &geoScore = geom_loc[tid];   geoScore = 0.0;
    int &pcnt = cnt_loc[tid];           pcnt = 0;
    VoxelMap &vm = voxel_maps[tid];

    Eigen::Matrix<double, 3, 6>  pg = point_gradient;
    Eigen::Matrix<double, 18, 6> ph = point_hessian;

    const int begin = (n_points * tid) / n_threads;
    const int end   = (n_points * (tid+1)) / n_threads;

    for (int idx = begin; idx < end; ++idx) {
      const PointSourceType &x_pt = source_cloud_->points[idx];
      const PointSourceType &x_trans_pt = trans_cloud.points[idx];
      Eigen::Vector3d x(x_pt.x, x_pt.y, x_pt.z);

      std::vector<int> neighbor_ids;
      neighbor_ids.clear();
#ifdef SNDT_CUBIC
      voxel_grid_.radiusSearch(x_trans_pt, resolution_, neighbor_ids);
#else
      voxel_grid_.radiusSearch(x_trans_pt, resolution_radical, resolution_theta, resolution_height, resolution_, neighbor_ids);
#endif

      int lbl = static_cast<int>(x_pt.intensity * 20.0 / 65535.0);
      if (lbl < 0) lbl = 0;
      if (lbl >= 20) lbl = 19;
      if (!neighbor_ids.empty()) ++pcnt;

      for (int k = 0; k < static_cast<int>(neighbor_ids.size()); ++k) {
        const int vid = neighbor_ids[k];
        Eigen::Vector3d x_trans(x_trans_pt.x, x_trans_pt.y, x_trans_pt.z);

        x_trans -= voxel_grid_.getCentroid(vid);

        Eigen::Matrix3d c_inv = voxel_grid_.getInverseCovariance(vid);

        computePointDerivatives(x, pg, ph, compute_hessian);

        if (useSemantic_) {
          auto soft_interval = [](double u, double u0, double u1, double tau, double &d) {
            const double a = 1.0 / (1.0 + std::exp(-(u - u0) / tau));
            const double b = 1.0 / (1.0 + std::exp(-(u1 - u) / tau));
            d = (a * (1.0 - a) * b - a * b * (1.0 - b)) / tau;
            return a * b;
          };

#ifdef SNDT_CUBIC
          double x0, x1, y0, y1, z0, z1;
          const bool has_bounds = voxel_grid_.voxelBounds(vid, x0, x1, y0, y1, z0, z1);
          if (has_bounds) {
            const double px = x_trans_pt.x, py = x_trans_pt.y, pz = x_trans_pt.z;
            double dsx, dsy, dsz;
            const double sx = soft_interval(px, x0, x1, tau_x, dsx);
            const double sy = soft_interval(py, y0, y1, tau_y, dsy);
            const double sz = soft_interval(pz, z0, z1, tau_z, dsz);
            const double m = sx * sy * sz;
            if (m > 1e-9) {
              Eigen::Matrix<double, 1, 3> dm_xyz;
              dm_xyz << dsx * sy * sz, sx * dsy * sz, sx * sy * dsz;
              const Row6d dm_dp = dm_xyz * pg;

              auto &acc = vm[vid];
              acc.C_ic[lbl] += m;
              acc.C_ic__T[lbl] += dm_dp;
              acc.S_i__T += dm_dp;
              acc.S_i += m;
            }
          }
#else
          double r0, r1, t0, t1, z0, z1;
          const bool has_bounds = voxel_grid_.voxelBounds(vid, r0, r1, t0, t1, z0, z1);
          const double tau_t = has_bounds ? (t1 - t0) / 8.0 : 1.0;

          const double px = x_trans_pt.x, py = x_trans_pt.y, pz = x_trans_pt.z;
          const double pr = std::sqrt(px * px + py * py);
          if (has_bounds && pr > 1e-6) {
            double pth = std::atan2(py, px);
            if (pth < 0) pth += 2.0 * M_PI;
            const double tc = 0.5 * (t0 + t1);
            const double th = tc + std::atan2(std::sin(pth - tc), std::cos(pth - tc));

            double dsr, dst, dsz;
            const double sr = soft_interval(pr, r0, r1, tau_r, dsr);
            const double st = soft_interval(th, t0, t1, tau_t, dst);
            const double sz = soft_interval(pz, z0, z1, tau_z, dsz);
            const double m = sr * st * sz;

            if (m > 1e-9) {
              const double dm_dr = dsr * st * sz;
              const double dm_dt = sr * dst * sz;
              const double dm_dz = sr * st * dsz;
              Eigen::Matrix<double, 1, 3> dm_xyz;
              dm_xyz << dm_dr * (px / pr) - dm_dt * (py / (pr * pr)),
                        dm_dr * (py / pr) + dm_dt * (px / (pr * pr)),
                        dm_dz;
              const Row6d dm_dp = dm_xyz * pg;

              auto &acc = vm[vid];
              acc.C_ic[lbl] += m;
              acc.C_ic__T[lbl] += dm_dp;
              acc.S_i__T += dm_dp;
              acc.S_i += m;
            }
          }
#endif
        }

        geoScore += updateDerivatives(g, H, pg, ph, x_trans, c_inv, compute_hessian);
      }
    }
  };

  ThreadPool::instance().run(n_threads, [&](int t) { worker(t); });

  double geometryScore = 0.0;
  int cnt = 0;
  for (int t = 0; t < n_threads; ++t) {
    score_gradient += grad_loc[t];
    hessian        += hess_loc[t];
    geometryScore  += geom_loc[t];
    cnt            += cnt_loc[t];
  }

    if (useSemantic_) {
    size_t touched_total = 0;
    for (int t = 0; t < n_threads; ++t) touched_total += voxel_maps[t].size();

    VoxelMap merged;
    merged.reserve(touched_total);
    for (int t = 0; t < n_threads; ++t) {
      for (auto &kv : voxel_maps[t]) {
        VoxelAccum &dst = merged[kv.first];
        const VoxelAccum &acc = kv.second;

        dst.S_i    += acc.S_i;
        dst.S_i__T += acc.S_i__T;

        for (int c = 0; c < 20; ++c) {
          dst.C_ic[c]    += acc.C_ic[c];
          dst.C_ic__T[c] += acc.C_ic__T[c];
        }
      }
    }

    std::vector<std::pair<int, const VoxelAccum*>> entries;
    entries.reserve(merged.size());
    for (auto &kv : merged) entries.emplace_back(kv.first, &kv.second);
    const int n_entries = static_cast<int>(entries.size());

    const int n_threads_vox = std::max(1, static_cast<int>(hw));

    std::vector<double> kl_loc(n_threads_vox, 0.0);
    std::vector<Row6d, Eigen::aligned_allocator<Row6d>> LT_loc(n_threads_vox, Row6d::Zero());
    std::vector<Eigen::Matrix<double,6,6>, Eigen::aligned_allocator<Eigen::Matrix<double,6,6>>> JTJ_loc(n_threads_vox);
    for (auto &M : JTJ_loc) M.setZero();

    auto worker_vox = [&](int tid){
      const int begin = (n_entries * tid) / n_threads_vox;
      const int end   = (n_entries * (tid+1)) / n_threads_vox;

      Row6d L_T_local = Row6d::Zero();
      double kl_local = 0.0;
      Eigen::Matrix<double,6,6> JTJ_local; JTJ_local.setZero();

      for (int e = begin; e < end; ++e) {
        const int vid = entries[e].first;
        const VoxelAccum &acc = *entries[e].second;

        if (boundary_sem_only_ && !voxel_grid_.isBoundary(vid)) continue;

        const double S_i_ = acc.S_i;
        if (std::fabs(S_i_) <= 1e-6) continue;

        const std::vector<double> q_i = voxel_grid_.getSemanticPercentage(vid);
        Row6d L_i__T = Row6d::Zero();

        for (int c = 0; c < 20; ++c) {
          const double C_ic = acc.C_ic[c];
          if (std::fabs(C_ic) <= 1e-6) continue;

          const double P = C_ic / S_i_;
          kl_local += P * std::log((P + 1e-6) / (q_i[c] + 1e-6));

          const Row6d &C_ic__T_ = acc.C_ic__T[c];
          const Row6d &S_i__T_  = acc.S_i__T;
          const Row6d  p_i__T   = (S_i_ * C_ic__T_ - C_ic * S_i__T_) / (S_i_ * S_i_);

          L_i__T += ( std::log(P + 1e-6) - std::log(q_i[c] + 1e-6) + 1.0 ) * p_i__T;

          if (compute_hessian && P > 0.0) {
            Row6d Jrow = p_i__T / std::sqrt(P + 1e-6);
            JTJ_local.noalias() += Jrow.transpose() * Jrow;
          }
        }
        L_T_local += L_i__T;
      }

      LT_loc[tid] = L_T_local;
      kl_loc[tid] = kl_local;
      JTJ_loc[tid] = JTJ_local;
    };

    ThreadPool::instance().run(n_threads_vox, [&](int t) { worker_vox(t); });

    double kl_divergence = std::accumulate(kl_loc.begin(), kl_loc.end(), 0.0);
    Row6d L_T_total = Row6d::Zero();
    for (int t = 0; t < n_threads_vox; ++t) L_T_total += LT_loc[t];

    Eigen::Matrix<double,6,6> JTJ_total; JTJ_total.setZero();
    for (int t = 0; t < n_threads_vox; ++t) JTJ_total += JTJ_loc[t];

    Eigen::Matrix<double,6,1> semantic_derivatives = L_T_total.transpose();

    constexpr int kCalibFrames = 20;
    const double applied_ws = weight_calibrated_ ? weight_semantic : 0.0;

    if (!weight_calibrated_) {
      const double n_g = score_gradient.norm();
      const double n_s = semantic_derivatives.segment<2>(3).norm();
      if (n_g > 1e-12 && n_s > 1e-12) {
        calib_gnorm_.push_back(n_g);
        calib_snorm_.push_back(n_s);
      }
      if (static_cast<int>(calib_gnorm_.size()) >= kCalibFrames) {
        auto median_of = [](std::vector<double> v) {
          std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
          return v[v.size() / 2];
        };
        const double ratio = median_of(calib_gnorm_) / median_of(calib_snorm_);
        updateWeight(semantic_dose_ * weight_geometry * ratio,
                     weight_geometry);
        weight_calibrated_ = true;
      }
    }

    Eigen::Matrix<double, 6, 1> sem_g = Eigen::Matrix<double, 6, 1>::Zero();
    sem_g(3) = semantic_derivatives(3);
    sem_g(4) = semantic_derivatives(4);
    score_gradient *= weight_geometry;
    score_gradient -= applied_ws * sem_g;

    if (compute_hessian) {
      Eigen::Matrix<double, 6, 6> sem_H = Eigen::Matrix<double, 6, 6>::Zero();
      sem_H.block<2,2>(3,3) = JTJ_total.block<2,2>(3,3);
      hessian -= applied_ws * sem_H;
    }

    return weight_geometry * geometryScore - applied_ws * kl_divergence;
  }

  return geometryScore;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::computePointDerivatives(Eigen::Vector3d &x, Eigen::Matrix<double, 3, 6> &point_gradient, Eigen::Matrix<double, 18, 6> &point_hessian, bool compute_hessian)
{
  point_gradient(1, 3) = x.dot(j_ang_a_);
  point_gradient(2, 3) = x.dot(j_ang_b_);
  point_gradient(0, 4) = x.dot(j_ang_c_);
  point_gradient(1, 4) = x.dot(j_ang_d_);
  point_gradient(2, 4) = x.dot(j_ang_e_);
  point_gradient(0, 5) = x.dot(j_ang_f_);
  point_gradient(1, 5) = x.dot(j_ang_g_);
  point_gradient(2, 5) = x.dot(j_ang_h_);

  if (compute_hessian) {
    Eigen::Vector3d a, b, c, d, e, f;

    a << 0, x.dot(h_ang_a2_), x.dot(h_ang_a3_);
    b << 0, x.dot(h_ang_b2_), x.dot(h_ang_b3_);
    c << 0, x.dot(h_ang_c2_), x.dot(h_ang_c3_);
    d << x.dot(h_ang_d1_), x.dot(h_ang_d2_), x.dot(h_ang_d3_);
    e << x.dot(h_ang_e1_), x.dot(h_ang_e2_), x.dot(h_ang_e3_);
    f << x.dot(h_ang_f1_), x.dot(h_ang_f2_), x.dot(h_ang_f3_);

    point_hessian.block<3, 1>(9, 3) = a;
    point_hessian.block<3, 1>(12, 3) = b;
    point_hessian.block<3, 1>(15, 3) = c;
    point_hessian.block<3, 1>(9, 4) = b;
    point_hessian.block<3, 1>(12, 4) = d;
    point_hessian.block<3, 1>(15, 4) = e;
    point_hessian.block<3, 1>(9, 5) = c;
    point_hessian.block<3, 1>(12, 5) = e;
    point_hessian.block<3, 1>(15, 5) = f;
  }
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::updateDerivatives(Eigen::Matrix<double, 6, 1> &score_gradient, Eigen::Matrix<double, 6, 6> &hessian,
                                              Eigen::Matrix<double, 3, 6> point_gradient, Eigen::Matrix<double, 18, 6> point_hessian,
                                              Eigen::Vector3d &x_trans, Eigen::Matrix3d &c_inv, bool compute_hessian)
{
  Eigen::Vector3d cov_dxd_pi;
  double e_x_cov_x = exp(-gauss_d2_ * x_trans.dot(c_inv * x_trans) / 2);
  double score_inc = -gauss_d1_ * e_x_cov_x;

  e_x_cov_x = gauss_d2_ * e_x_cov_x;

  if (e_x_cov_x > 1 || e_x_cov_x < 0 || e_x_cov_x != e_x_cov_x) {
    return 0.0;
  }

  e_x_cov_x *= gauss_d1_;

  for (int i = 0; i < 6; i++) {
    cov_dxd_pi = c_inv * point_gradient.col(i);

    score_gradient(i) += x_trans.dot(cov_dxd_pi) * e_x_cov_x;

    if (compute_hessian) {
      for (int j = 0; j < hessian.cols(); j++) {
        hessian(i, j) += e_x_cov_x * (-gauss_d2_ * x_trans.dot(cov_dxd_pi) * x_trans.dot(c_inv * point_gradient.col(j)) +
                  x_trans.dot(c_inv * point_hessian.block<3, 1>(3 * i, j)) +
                  point_gradient.col(j).dot(cov_dxd_pi));
      }
    }
  }

  return score_inc;
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::computeAngleDerivatives(Eigen::Matrix<double, 6, 1> pose, bool compute_hessian)
{
  double cx, cy, cz, sx, sy, sz;

  if (fabs(pose(3)) < 10e-5) {
    cx = 1.0;
    sx = 0.0;
  } else {
    cx = cos(pose(3));
    sx = sin(pose(3));
  }

  if (fabs(pose(4)) < 10e-5) {
    cy = 1.0;
    sy = 0.0;
  } else {
    cy = cos(pose(4));
    sy = sin(pose(4));
  }

  if (fabs(pose(5)) < 10e-5) {
    cz = 1.0;
    sz = 0.0;
  } else {
    cz = cos(pose(5));
    sz = sin(pose(5));
  }

  j_ang_a_(0) = -sx * sz + cx * sy * cz;
  j_ang_a_(1) = -sx * cz - cx * sy * sz;
  j_ang_a_(2) = -cx * cy;

  j_ang_b_(0) = cx * sz + sx * sy * cz;
  j_ang_b_(1) = cx * cz - sx * sy * sz;
  j_ang_b_(2) = -sx * cy;

  j_ang_c_(0) = -sy * cz;
  j_ang_c_(1) = sy * sz;
  j_ang_c_(2) = cy;

  j_ang_d_(0) = sx * cy * cz;
  j_ang_d_(1) = -sx * cy * sz;
  j_ang_d_(2) = sx * sy;

  j_ang_e_(0) = -cx * cy * cz;
  j_ang_e_(1) = cx * cy * sz;
  j_ang_e_(2) = -cx * sy;

  j_ang_f_(0) = -cy * sz;
  j_ang_f_(1) = -cy * cz;
  j_ang_f_(2) = 0;

  j_ang_g_(0) = cx * cz - sx * sy * sz;
  j_ang_g_(1) = -cx * sz - sx * sy * cz;
  j_ang_g_(2) = 0;

  j_ang_h_(0) = sx * cz + cx * sy * sz;
  j_ang_h_(1) = cx * sy * cz - sx * sz;
  j_ang_h_(2) = 0;

  if (compute_hessian) {
    h_ang_a2_(0) = -cx * sz - sx * sy * cz;
    h_ang_a2_(1) = -cx * cz + sx * sy * sz;
    h_ang_a2_(2) = sx * cy;

    h_ang_a3_(0) = -sx * sz + cx * sy * cz;
    h_ang_a3_(1) = -cx * sy * sz - sx * cz;
    h_ang_a3_(2) = -cx * cy;

    h_ang_b2_(0) = cx * cy * cz;
    h_ang_b2_(1) = -cx * cy * sz;
    h_ang_b2_(2) = cx * sy;

    h_ang_b3_(0) = sx * cy * cz;
    h_ang_b3_(1) = -sx * cy * sz;
    h_ang_b3_(2) = sx * sy;

    h_ang_c2_(0) = -sx * cz - cx * sy * sz;
    h_ang_c2_(1) = sx * sz - cx * sy * cz;
    h_ang_c2_(2) = 0;

    h_ang_c3_(0) = cx * cz - sx * sy * sz;
    h_ang_c3_(1) = -sx * sy * cz - cx * sz;
    h_ang_c3_(2) = 0;

    h_ang_d1_(0) = -cy * cz;
    h_ang_d1_(1) = cy * sz;
    h_ang_d1_(2) = sy;

    h_ang_d2_(0) = -sx * sy * cz;
    h_ang_d2_(1) = sx * sy * sz;
    h_ang_d2_(2) = sx * cy;

    h_ang_d3_(0) = cx * sy * cz;
    h_ang_d3_(1) = -cx * sy * sz;
    h_ang_d3_(2) = -cx * cy;

    h_ang_e1_(0) = sy * sz;
    h_ang_e1_(1) = sy * cz;
    h_ang_e1_(2) = 0;

    h_ang_e2_(0) = -sx * cy * sz;
    h_ang_e2_(1) = -sx * cy * cz;
    h_ang_e2_(2) = 0;

    h_ang_e3_(0) = cx * cy * sz;
    h_ang_e3_(1) = cx * cy * cz;
    h_ang_e3_(2) = 0;

    h_ang_f1_(0) = -cy * cz;
    h_ang_f1_(1) = cy * sz;
    h_ang_f1_(2) = 0;

    h_ang_f2_(0) = -cx * sz - sx * sy * cz;
    h_ang_f2_(1) = -cx * cz + sx * sy * sz;
    h_ang_f2_(2) = 0;

    h_ang_f3_(0) = -sx * sz + cx * sy * cz;
    h_ang_f3_(1) = -cx * sy * sz - sx * cz;
    h_ang_f3_(2) = 0;
  }

}


template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::computeStepLengthMT(const Eigen::Matrix<double, 6, 1> &x, Eigen::Matrix<double, 6, 1> &step_dir,
                                              double step_init, double step_max, double step_min, double &score,
                                              Eigen::Matrix<double, 6, 1> &score_gradient, Eigen::Matrix<double, 6, 6> &hessian,
                                              typename pcl::PointCloud<PointSourceType> &trans_cloud)
{
  double phi_0 = -score;
  double d_phi_0 = -(score_gradient.dot(step_dir));

  Eigen::Matrix<double, 6, 1> x_t;

  if (d_phi_0 >= 0) {
    if (d_phi_0 == 0) {
      return 0;
    } else {
      d_phi_0 *= -1;
      step_dir *= -1;
    }
  }

  int max_step_iterations = 10;
  int step_iterations = 0;

  double mu = 1.e-4;
  double nu = 0.9;
  double a_l = 0, a_u = 0;

  double f_l = auxilaryFunction_PsiMT(a_l, phi_0, phi_0, d_phi_0, mu);
  double g_l = auxilaryFunction_dPsiMT(d_phi_0, d_phi_0, mu);

  double f_u = auxilaryFunction_PsiMT(a_u, phi_0, phi_0, d_phi_0, mu);
  double g_u = auxilaryFunction_dPsiMT(d_phi_0, d_phi_0, mu);

  bool interval_converged = (step_max - step_min) > 0, open_interval = true;

  double a_t = step_init;
  a_t = std::min(a_t, step_max);
  a_t = std::max(a_t, step_min);

  x_t = x + step_dir * a_t;

  final_transformation_ = (Eigen::Translation<float, 3>(static_cast<float>(x_t(0)), static_cast<float>(x_t(1)), static_cast<float>(x_t(2))) *
                Eigen::AngleAxis<float>(static_cast<float>(x_t(3)), Eigen::Vector3f::UnitX()) *
                Eigen::AngleAxis<float>(static_cast<float>(x_t(4)), Eigen::Vector3f::UnitY()) *
                Eigen::AngleAxis<float>(static_cast<float>(x_t(5)), Eigen::Vector3f::UnitZ())).matrix();

  transformPointCloud(*source_cloud_, trans_cloud, final_transformation_);

  score = computeDerivatives(score_gradient, hessian, trans_cloud, x_t, true);

  double phi_t = -score;
  double d_phi_t = -(score_gradient.dot(step_dir));
  double psi_t = auxilaryFunction_PsiMT(a_t, phi_t, phi_0, d_phi_0, mu);
  double d_psi_t = auxilaryFunction_dPsiMT(d_phi_t, d_phi_0, mu);

  while (!interval_converged && step_iterations < max_step_iterations && !(psi_t <= 0 && d_phi_t <= -nu * d_phi_0)) {
    if (open_interval) {
      a_t = trialValueSelectionMT(a_l, f_l, g_l, a_u, f_u, g_u, a_t, psi_t, d_psi_t);
    } else {
      a_t = trialValueSelectionMT(a_l, f_l, g_l, a_u, f_u, g_u, a_t, phi_t, d_phi_t);
    }

    a_t = (a_t < step_max) ? a_t : step_max;
    a_t = (a_t > step_min) ? a_t : step_min;

    x_t = x + step_dir * a_t;

    final_transformation_ = (Eigen::Translation<float, 3>(static_cast<float>(x_t(0)), static_cast<float>(x_t(1)), static_cast<float>(x_t(2))) *
                 Eigen::AngleAxis<float>(static_cast<float>(x_t(3)), Eigen::Vector3f::UnitX()) *
                 Eigen::AngleAxis<float>(static_cast<float>(x_t(4)), Eigen::Vector3f::UnitY()) *
                 Eigen::AngleAxis<float>(static_cast<float>(x_t(5)), Eigen::Vector3f::UnitZ())).matrix();

    transformPointCloud(*source_cloud_, trans_cloud, final_transformation_);

    score = computeDerivatives(score_gradient, hessian, trans_cloud, x_t, false);

    phi_t -= score;
    d_phi_t -= (score_gradient.dot(step_dir));
    psi_t = auxilaryFunction_PsiMT(a_t, phi_t, phi_0, d_phi_0, mu);
    d_psi_t = auxilaryFunction_dPsiMT(d_phi_t, d_phi_0, mu);

    if (open_interval && (psi_t <= 0 && d_psi_t >= 0)) {
      open_interval = false;

      f_l += phi_0 - mu * d_phi_0 * a_l;
      g_l += mu * d_phi_0;

      f_u += phi_0 - mu * d_phi_0 * a_u;
      g_u += mu * d_phi_0;
    }

    if (open_interval) {
      interval_converged = updateIntervalMT(a_l, f_l, g_l, a_u, f_u, g_u, a_t, psi_t, d_psi_t);
    } else {
      interval_converged = updateIntervalMT(a_l, f_l, g_l, a_u, f_u, g_u, a_t, phi_t, d_phi_t);
    }
    step_iterations++;
  }

  if (step_iterations) {
    computeHessian(hessian, trans_cloud, x_t);
  }

  real_iterations_ += step_iterations;

  return a_t;
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::trialValueSelectionMT (double a_l, double f_l, double g_l,
                                                double a_u, double f_u, double g_u,
                                                double a_t, double f_t, double g_t)
{
  if (f_t > f_l) {
    double z = 3 * (f_t - f_l) / (a_t - a_l) - g_t - g_l;
    double w = std::sqrt (z * z - g_t * g_l);
    double a_c = a_l + (a_t - a_l) * (w - g_l - z) / (g_t - g_l + 2 * w);

    double a_q = a_l - 0.5 * (a_l - a_t) * g_l / (g_l - (f_l - f_t) / (a_l - a_t));

    if (std::fabs (a_c - a_l) < std::fabs (a_q - a_l)) {
      return (a_c);
    } else {
      return (0.5 * (a_q + a_c));
    }
  }
  else if (g_t * g_l < 0) {
    double z = 3 * (f_t - f_l) / (a_t - a_l) - g_t - g_l;
    double w = std::sqrt (z * z - g_t * g_l);
    double a_c = a_l + (a_t - a_l) * (w - g_l - z) / (g_t - g_l + 2 * w);

    double a_s = a_l - (a_l - a_t) / (g_l - g_t) * g_l;

    if (std::fabs (a_c - a_t) >= std::fabs (a_s - a_t)) {
      return (a_c);
    } else {
      return (a_s);
    }
  }
  else if (std::fabs (g_t) <= std::fabs (g_l)) {
    double z = 3 * (f_t - f_l) / (a_t - a_l) - g_t - g_l;
    double w = std::sqrt (z * z - g_t * g_l);
    double a_c = a_l + (a_t - a_l) * (w - g_l - z) / (g_t - g_l + 2 * w);

    double a_s = a_l - (a_l - a_t) / (g_l - g_t) * g_l;

    double a_t_next;

    if (std::fabs (a_c - a_t) < std::fabs (a_s - a_t)) {
      a_t_next = a_c;
    } else {
      a_t_next = a_s;
    }

    if (a_t > a_l) {
      return (std::min (a_t + 0.66 * (a_u - a_t), a_t_next));
    } else {
      return (std::max (a_t + 0.66 * (a_u - a_t), a_t_next));
    }
  }
  else {
    double z = 3 * (f_t - f_u) / (a_t - a_u) - g_t - g_u;
    double w = std::sqrt (z * z - g_t * g_u);
    return (a_u + (a_t - a_u) * (w - g_u - z) / (g_t - g_u + 2 * w));
  }
}

template <typename PointSourceType, typename PointTargetType>
double NormalDistributionsTransform<PointSourceType, PointTargetType>::updateIntervalMT (double &a_l, double &f_l, double &g_l,
                                              double &a_u, double &f_u, double &g_u,
                                              double a_t, double f_t, double g_t)
{
  if (f_t > f_l) {
    a_u = a_t;
    f_u = f_t;
    g_u = g_t;
    return (false);
  }
  else if (g_t * (a_l - a_t) > 0) {
    a_l = a_t;
    f_l = f_t;
    g_l = g_t;
    return (false);
  }
  else if (g_t * (a_l - a_t) < 0) {
    a_u = a_l;
    f_u = f_l;
    g_u = g_l;

    a_l = a_t;
    f_l = f_t;
    g_l = g_t;
    return (false);
  }
  else {
    return (true);
  }
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::updateHessian(Eigen::Matrix<double, 6, 6> &hessian,
                                          Eigen::Matrix<double, 3, 6> point_gradient, Eigen::Matrix<double, 18, 6> point_hessian,
                                          Eigen::Vector3d &x_trans, Eigen::Matrix3d &c_inv)
{
  Eigen::Vector3d cov_dxd_pi;
  double e_x_cov_x = gauss_d2_ * exp(-gauss_d2_ * x_trans.dot(c_inv * x_trans) / 2);

  if (e_x_cov_x > 1 || e_x_cov_x < 0 || e_x_cov_x != e_x_cov_x) {
    return;
  }

  e_x_cov_x *= gauss_d1_;

  for (int i = 0; i < 6; i++) {
    cov_dxd_pi = c_inv * point_gradient.col(i);

    for (int j = 0; j < hessian.cols(); j++) {
      hessian(i, j) += e_x_cov_x * (-gauss_d2_ * x_trans.dot(cov_dxd_pi) * x_trans.dot(c_inv * point_gradient.col(j)) +
                x_trans.dot(c_inv * point_hessian.block<3, 1>(3 * i, j)) +
                point_gradient.col(j).dot(cov_dxd_pi));
    }
  }
}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::computeHessian(Eigen::Matrix<double, 6, 6> &hessian, typename pcl::PointCloud<PointSourceType> &trans_cloud, Eigen::Matrix<double, 6, 1> &p)
{
  PointSourceType x_pt, x_trans_pt;
  Eigen::Vector3d x, x_trans;
  Eigen::Matrix3d c_inv;

  hessian.setZero();

  Eigen::Matrix<double, 3, 6> point_gradient;
  Eigen::Matrix<double, 18, 6> point_hessian;


  for (int idx = 0; idx < source_cloud_->points.size(); idx++) {
    x_trans_pt = trans_cloud.points[idx];

    std::vector<int> neighbor_ids;

#ifdef SNDT_CUBIC
    voxel_grid_.radiusSearch(x_trans_pt, resolution_, neighbor_ids);
#else
    voxel_grid_.radiusSearch(x_trans_pt, resolution_radical, resolution_theta, resolution_height, resolution_, neighbor_ids);
#endif

    for (int i = 0; i < neighbor_ids.size(); i++) {
      int vid = neighbor_ids[i];

      x_pt = source_cloud_->points[idx];
      x = Eigen::Vector3d(x_pt.x, x_pt.y, x_pt.z);
      x_trans = Eigen::Vector3d(x_trans_pt.x, x_trans_pt.y, x_trans_pt.z);
      x_trans -= voxel_grid_.getCentroid(vid);
      c_inv = voxel_grid_.getInverseCovariance(vid);

      computePointDerivatives(x, point_gradient, point_hessian);

      updateHessian(hessian, point_gradient, point_hessian, x_trans, c_inv);
    }
  }


}

template <typename PointSourceType, typename PointTargetType>
void NormalDistributionsTransform<PointSourceType, PointTargetType>::updateVoxelGrid(typename pcl::PointCloud<PointTargetType>::Ptr new_cloud)
{
  voxel_grid_.update(new_cloud);
}

template class NormalDistributionsTransform<pcl::PointXYZI, pcl::PointXYZI>;

}
