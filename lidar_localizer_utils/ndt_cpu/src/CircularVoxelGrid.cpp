#include "ndt_cpu/CircularVoxelGrid.h"
#include "ndt_cpu/debug.h"
#include <math.h>
#include <limits>
#include <inttypes.h>
#include <cassert>
#include <vector>
#include <cmath>
#include <stdio.h>
#include <sys/time.h>
#include <thread>
#include <mutex>
#include <unordered_map>
#include <array>
#include <atomic>
#include <algorithm>

#include <cfloat>
#include <pcl/point_cloud.h>
#include <pcl/common/point_tests.h>

#include "ndt_cpu/SymmetricEigenSolver.h"
#include "ndt_cpu/ThreadPool.h"

namespace cpu {

template <typename PointSourceType>
CircularVoxelGrid<PointSourceType>::CircularVoxelGrid():
  voxel_num_(0),
  max_r_(FLT_MIN),
  max_t_(FLT_MIN),
  max_z_(FLT_MIN),
  min_r_(FLT_MAX),
  min_t_(FLT_MAX),
  min_z_(FLT_MAX),
  voxel_r_(0),
  voxel_t_(0),
  voxel_z_(0),
  max_b_r_(0),
  max_b_t_(0),
  max_b_z_(0),
  min_b_r_(0),
  min_b_t_(0),
  min_b_z_(0),
  vgrid_r_(0),
  vgrid_t_(0),
  vgrid_z_(0),
  min_points_per_voxel_(6),
  real_max_br_(INT_MIN),
  real_max_bt_(INT_MIN),
  real_max_bz_(INT_MIN),
  real_min_br_(INT_MAX),
  real_min_bt_(INT_MAX),
  real_min_bz_(INT_MAX)
{
  centroid_.reset();
  icovariance_.reset();
  semantic_percentage_.reset();
  points_id_.reset();
  points_per_voxel_.reset();
  tmp_centroid_.reset();
  tmp_cov_.reset();
  tmp_semantic_percentage_.reset();
};

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::roundUp(int input, int factor)
{
  return (input < 0) ? -((-input) / factor) * factor : ((input + factor - 1) / factor) * factor;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::roundDown(int input, int factor)
{
  return (input < 0) ? -((-input + factor - 1) / factor) * factor : (input / factor) * factor;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::div(int input, int divisor)
{
  return (input < 0) ? -((-input + divisor - 1) / divisor) : input / divisor;
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::initialize()
{
  centroid_.reset();
  centroid_ = boost::make_shared<std::vector<Eigen::Vector3d> >(voxel_num_);

  icovariance_.reset();
  icovariance_ = boost::make_shared<std::vector<Eigen::Matrix3d> >(voxel_num_);

  semantic_percentage_.reset();
  semantic_percentage_ = boost::make_shared<std::vector<std::vector<double> > >(voxel_num_);

  points_id_.reset();
  points_id_ = boost::make_shared<std::vector<std::vector<int> > >(voxel_num_);

  points_per_voxel_.reset();
  points_per_voxel_ = boost::make_shared<std::vector<int> >(voxel_num_, 0);

  tmp_centroid_.reset();
  tmp_centroid_ = boost::make_shared<std::vector<Eigen::Vector3d> >(voxel_num_);

  tmp_cov_.reset();
  tmp_cov_ = boost::make_shared<std::vector<Eigen::Matrix3d> >(voxel_num_);

  tmp_semantic_percentage_.reset();
  tmp_semantic_percentage_ = boost::make_shared<std::vector<std::vector<double> > >(voxel_num_);
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getVoxelNum() const
{
  return voxel_num_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getPointsNumInVoxel(int vid) const
{
  return (*points_per_voxel_)[vid];
}

template <typename PointSourceType>
std::vector<int>& CircularVoxelGrid<PointSourceType>::getPointsInVoxel(int vid)
{
  return points_id_->at(vid);
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getMaxR() const
{
  return max_r_;
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getMaxT() const
{
  return max_t_;
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getMaxZ() const
{
  return max_z_;
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getMinR() const
{
  return min_r_;
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getMinT() const
{
  return min_t_;
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getMinZ() const
{
  return min_z_;
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getVoxelR() const
{
  return voxel_r_;
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getVoxelT() const
{
  return voxel_t_;
}

template <typename PointSourceType>
float CircularVoxelGrid<PointSourceType>::getVoxelZ() const
{
  return voxel_z_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getMaxBR() const
{
  return max_b_r_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getMaxBT() const
{
  return max_b_t_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getMaxBZ() const
{
  return max_b_z_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getMinBR() const
{
  return min_b_r_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getMinBT() const
{
  return min_b_t_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getMinBZ() const
{
  return min_b_z_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getVgridR() const
{
  return vgrid_r_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getVgridT() const
{
  return vgrid_t_;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::getVgridZ() const
{
  return vgrid_z_;
}

template <typename PointSourceType>
Eigen::Vector3d CircularVoxelGrid<PointSourceType>::getCentroid(int voxel_id) const
{
  return (*centroid_)[voxel_id];
}

template <typename PointSourceType>
Eigen::Matrix3d CircularVoxelGrid<PointSourceType>::getInverseCovariance(int voxel_id) const
{
  return (*icovariance_)[voxel_id];
}

template <typename PointSourceType>
std::vector<double> CircularVoxelGrid<PointSourceType>::getSemanticPercentage(int voxel_id) const
{
  return (*semantic_percentage_)[voxel_id];
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::setLeafSize(float voxel_r, float voxel_t, float voxel_z)
{
  voxel_r_ = voxel_r;
  voxel_t_ = voxel_t;
  voxel_z_ = voxel_z;
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::voxelId(PointSourceType p)
{
  double r = sqrt(p.x * p.x + p.y * p.y);
  double t = atan2(p.y, p.x);
  if(t<0)
    t += 2 * M_PI;

  const int idr = static_cast<int>(floor(r / voxel_r_));
  const int idz = static_cast<int>(floor(p.z / voxel_z_));
  const int nt = ringThetaCount(idr);
  int idt = static_cast<int>(floor(t / (2.0 * M_PI) * nt));
  if (idt >= nt) idt = nt - 1;
  if (idt < 0) idt = 0;

  return voxelIdRing(idr, idt, idz);
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::voxelId(PointSourceType p,
                      float voxel_r, float voxel_t, float voxel_z,
                      int min_b_r, int min_b_t, int min_b_z,
                      int vgrid_r, int vgrid_t, int vgrid_z)
{
  double r = sqrt(p.x * p.x + p.y * p.y);
  double t = atan2(p.y, p.x);
  if(t<0)
    t += 2 * M_PI;

  int idr = static_cast<int>(floor(r / voxel_r)) - min_b_r;
  int idt = static_cast<int>(floor(t / voxel_t)) - min_b_t;
  int idz = static_cast<int>(floor(p.z / voxel_z)) - min_b_z;

  return (idr + idt * vgrid_r + idz * vgrid_r * vgrid_t);
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::voxelId(int idr, int idt, int idz,
                    int min_b_r, int min_b_t, int min_b_z,
                    int size_r, int size_t, int size_z)
{
  return (idr - min_b_r) + (idt - min_b_t) * size_r + (idz - min_b_z) * size_r * size_t;
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::buildRingLayout()
{
  const int n_rings_abs = max_b_r_ + 1;
  theta_mult_.assign(std::max(1, n_rings_abs), 1);
  for (int ir = 0; ir < n_rings_abs; ++ir) {
    const double r_outer = (ir + 1) * static_cast<double>(voxel_r_);
    const int m = (r_outer > theta_subdiv_radius_) ? theta_subdiv_mult_ : 1;
    theta_mult_[ir] = std::min(m, std::max(1, max_theta_mult_));
  }
  ring_offset_.assign(vgrid_r_ + 1, 0);
  for (int rel = 0; rel < vgrid_r_; ++rel) {
    const int ir_abs = min_b_r_ + rel;
    const int nt = (ir_abs >= 0 && ir_abs < n_rings_abs)
        ? static_cast<int>(std::round(2.0 * M_PI / (voxel_t_ / theta_mult_[ir_abs])))
        : static_cast<int>(std::round(2.0 * M_PI / voxel_t_));
    ring_offset_[rel + 1] = ring_offset_[rel] + std::max(1, nt);
  }
  layer_size_ = ring_offset_[vgrid_r_];
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::ringThetaCount(int idr_abs) const
{
  const int m = (idr_abs >= 0 && idr_abs < static_cast<int>(theta_mult_.size()))
      ? theta_mult_[idr_abs] : 1;
  return std::max(1, static_cast<int>(std::round(2.0 * M_PI / (voxel_t_ / m))));
}

template <typename PointSourceType>
double CircularVoxelGrid<PointSourceType>::ringThetaWidth(int idr_abs) const
{
  return 2.0 * M_PI / ringThetaCount(idr_abs);
}

template <typename PointSourceType>
int CircularVoxelGrid<PointSourceType>::voxelIdRing(int idr_abs, int idt_ring, int idz_abs) const
{
  const int rel_r = idr_abs - min_b_r_;
  const int rel_z = idz_abs - min_b_z_;
  if (rel_r < 0 || rel_r >= vgrid_r_ || rel_z < 0 || rel_z >= vgrid_z_)
    return -1;
  const int nt = ring_offset_[rel_r + 1] - ring_offset_[rel_r];
  if (idt_ring < 0 || idt_ring >= nt)
    return -1;
  return rel_z * layer_size_ + ring_offset_[rel_r] + idt_ring;
}

template <typename PointSourceType>
bool CircularVoxelGrid<PointSourceType>::voxelBounds(int vid, double &r0, double &r1,
                                                     double &t0, double &t1,
                                                     double &z0, double &z1) const
{
  if (vid < 0 || layer_size_ <= 0 || vid >= layer_size_ * vgrid_z_)
    return false;
  const int rel_z = vid / layer_size_;
  const int rem   = vid % layer_size_;
  const auto it = std::upper_bound(ring_offset_.begin(), ring_offset_.end(), rem);
  const int rel_r = static_cast<int>(it - ring_offset_.begin()) - 1;
  const int idt   = rem - ring_offset_[rel_r];
  const int ir_abs = min_b_r_ + rel_r;
  const double w = ringThetaWidth(ir_abs);
  r0 = ir_abs * static_cast<double>(voxel_r_);           r1 = r0 + voxel_r_;
  t0 = idt * w;                                          t1 = t0 + w;
  z0 = (rel_z + min_b_z_) * static_cast<double>(voxel_z_); z1 = z0 + voxel_z_;
  return true;
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::compute()
{
  const int r_begin = real_min_br_;
  const int r_end   = real_max_br_;
  const int t_begin = real_min_bt_;
  const int t_end   = real_max_bt_;
  const int z_begin = real_min_bz_;
  const int z_end   = real_max_bz_;

  unsigned hw = std::thread::hardware_concurrency();
  const unsigned num_threads = std::max(1u, hw == 0 ? 4u : hw);

  const int total_r = r_end - r_begin + 1;
  const int chunk   = std::max(1, total_r / static_cast<int>(num_threads));

  auto worker = [&](int r_from, int r_to)
  {
    for (int idr = r_from; idr <= r_to; ++idr) {
      const int n_theta_ring = ringThetaCount(idr);
      for (int idt = 0; idt < n_theta_ring; ++idt)
        for (int idz = z_begin; idz <= z_end; ++idz)
        {
          const int i = voxelIdRing(idr, idt, idz);
          if (i < 0) continue;

          const int ipoint_num      = static_cast<int>((*points_id_)[i].size());
          const double point_num    = static_cast<double>(ipoint_num);

          Eigen::Vector3d& centroid_i = (*centroid_)[i];
          const Eigen::Vector3d  pt_sum = (*tmp_centroid_)[i];

          auto&       sem_pct_i     = (*semantic_percentage_)[i];
          const auto& tmp_sem_pct_i = (*tmp_semantic_percentage_)[i];

          if (ipoint_num > 0) {
            centroid_i = pt_sum / point_num;

            if (sem_pct_i.size() == 0) sem_pct_i.resize(20);
            for (int j = 0; j < 20; ++j)
              sem_pct_i[j] = tmp_sem_pct_i[j] / point_num;
          } else {
            if (!sem_pct_i.empty()) sem_pct_i.clear();
          }

          if (ipoint_num >= min_points_per_voxel_) {
            Eigen::Matrix3d covariance;
            covariance = ( (*tmp_cov_)[i] - 2.0 * (pt_sum * centroid_i.transpose()) ) / point_num
                        + centroid_i * centroid_i.transpose();
            covariance *= (point_num - 1.0) / point_num;

            SymmetricEigensolver3x3 sv(covariance);
            sv.compute();

            Eigen::Matrix3d evecs = sv.eigenvectors();
            Eigen::Matrix3d evals = sv.eigenvalues().asDiagonal();

            if (evals(0,0) < 0 || evals(1,1) < 0 || evals(2,2) <= 0) {
              (*points_per_voxel_)[i] = -1;
              continue;
            }

            const double min_cov_eigvalue = evals(2,2) * 0.01;

            if (evals(0,0) < min_cov_eigvalue) {
              evals(0,0) = min_cov_eigvalue;
              if (evals(1,1) < min_cov_eigvalue)
                evals(1,1) = min_cov_eigvalue;

              covariance = evecs * evals * evecs.inverse();
            }

            (*icovariance_)[i] = covariance.inverse();
          }
        }
    }
  };

  std::vector<std::pair<int, int>> ranges;
  ranges.reserve(num_threads);
  int r_start = r_begin;
  for (unsigned th = 0; th < num_threads; ++th) {
    int r_from = r_start;
    int r_to = (th == num_threads - 1) ? r_end
                                       : std::min(r_end, r_from + chunk - 1);
    if (r_from > r_end) break;
    ranges.emplace_back(r_from, r_to);
    r_start = r_to + 1;
  }

  ThreadPool::instance().run(static_cast<int>(ranges.size()),
      [&](int i) { worker(ranges[i].first, ranges[i].second); });

  if (boundary_enable_) buildBoundaryFlags();
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::buildBoundaryFlags()
{
  const int n_voxels = static_cast<int>(centroid_->size());
  boundary_flag_.assign(n_voxels, 0);
  if (n_voxels == 0) return;
  auto is_ground_class = [](int c) {
    return c == 9 || c == 10 || c == 11 || c == 12 || c == 17;
  };
  std::vector<int8_t> gnd(n_voxels, -1);
  for (int vid = 0; vid < n_voxels; ++vid) {
    if ((*points_per_voxel_)[vid] < min_points_per_voxel_) continue;
    const auto &sem = (*semantic_percentage_)[vid];
    if (sem.empty()) continue;
    int dom = 0;
    for (int c = 1; c < static_cast<int>(sem.size()); ++c)
      if (sem[c] > sem[dom]) dom = c;
    gnd[vid] = is_ground_class(dom) ? 1 : 0;
  }
  for (int idr = real_min_br_; idr <= real_max_br_; ++idr) {
    const int nt = ringThetaCount(idr);
    for (int idt = 0; idt < nt; ++idt) {
      for (int idz = real_min_bz_; idz <= real_max_bz_; ++idz) {
        const int vid = voxelIdRing(idr, idt, idz);
        if (vid < 0 || gnd[vid] < 0) continue;
        const int8_t g0 = gnd[vid];
        bool boundary = false;
        for (int d = -1; d <= 1 && !boundary; d += 2) {
          const int vn = voxelIdRing(idr, ((idt + d) % nt + nt) % nt, idz);
          if (vn >= 0 && gnd[vn] >= 0 && gnd[vn] != g0) boundary = true;
        }
        for (int d = -1; d <= 1 && !boundary; d += 2) {
          const int nt2 = ringThetaCount(idr + d);
          if (nt2 <= 0) continue;
          const int idt2 = static_cast<int>((idt + 0.5) * nt2 / nt);
          const int vn = voxelIdRing(idr + d, std::min(idt2, nt2 - 1), idz);
          if (vn >= 0 && gnd[vn] >= 0 && gnd[vn] != g0) boundary = true;
        }
        for (int d = -1; d <= 1 && !boundary; d += 2) {
          const int vn = voxelIdRing(idr, idt, idz + d);
          if (vn >= 0 && gnd[vn] >= 0 && gnd[vn] != g0) boundary = true;
        }
        if (boundary) boundary_flag_[vid] = 1;
      }
    }
  }
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::setInput(typename pcl::PointCloud<PointSourceType>::Ptr input_cloud)
{
  if (input_cloud->points.size() > 0) {
    source_cloud_ = input_cloud;

    findBoundaries();

    initialize();
    scatterPointsToVoxelGrid();

    compute();

  }
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::findBoundaries()
{
  findBoundaries(source_cloud_, max_r_, max_t_, max_z_, min_r_, min_t_, min_z_);

  real_max_br_ = max_b_r_ = static_cast<int> (floor(max_r_ / voxel_r_));
  real_max_bt_ = max_b_t_ = static_cast<int> (floor(max_t_ / voxel_t_));
  real_max_bz_ = max_b_z_ = static_cast<int> (floor(max_z_ / voxel_z_));

  real_min_br_ = min_b_r_ = static_cast<int> (floor(min_r_ / voxel_r_));
  real_min_bt_ = min_b_t_ = static_cast<int> (floor(min_t_ / voxel_t_));
  real_min_bz_ = min_b_z_ = static_cast<int> (floor(min_z_ / voxel_z_));

  max_b_r_ = roundUp(max_b_r_, MAX_BR_);
  max_b_t_ = roundUp(max_b_t_, MAX_BT_);
  max_b_z_ = roundUp(max_b_z_, MAX_BZ_);

  min_b_r_ = roundDown(min_b_r_, MAX_BR_);
  min_b_t_ = roundDown(min_b_t_, MAX_BT_);
  min_b_z_ = roundDown(min_b_z_, MAX_BZ_);

  vgrid_r_ = max_b_r_ - min_b_r_ + 1;
  vgrid_t_ = max_b_t_ - min_b_t_ + 1;
  vgrid_z_ = max_b_z_ - min_b_z_ + 1;

  if (vgrid_r_ > 0 && vgrid_t_ > 0 && vgrid_z_ > 0) {
    buildRingLayout();
    voxel_num_ = layer_size_ * vgrid_z_;
  } else{
    voxel_num_ = 0;
  }
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::findBoundaries(
    typename pcl::PointCloud<PointSourceType>::Ptr input_cloud,
    float &max_r, float &max_t, float &max_z,
    float &min_r, float &min_t, float &min_z)
{
  max_r = max_z = -FLT_MAX;
  min_r = min_z =  FLT_MAX;
  max_t = 2.0f * static_cast<float>(M_PI);
  min_t = 0.0f;

  if (!input_cloud || input_cloud->points.empty())
    return;

  const auto N = input_cloud->points.size();
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const unsigned T  = static_cast<unsigned>(std::min<std::size_t>(hw, N));

  struct LocalStats {
    float max_r = -FLT_MAX, max_z = -FLT_MAX;
    float min_r =  FLT_MAX, min_z =  FLT_MAX;
    bool  saw_finite = false;
  };
  std::vector<LocalStats> locals(T);

  auto worker = [&](unsigned tid) {
    const std::size_t chunk = (N + T - 1) / T;
    const std::size_t begin = tid * chunk;
    const std::size_t end   = std::min<std::size_t>(begin + chunk, N);
    auto &ls = locals[tid];

    for (std::size_t i = begin; i < end; ++i) {
      const auto &p = input_cloud->points[i];
      if (!pcl::isFinite(p)) continue;

      const float x = p.x, y = p.y, z = p.z;
      const float r = std::sqrt(x * x + y * y);

      ls.saw_finite = true;
      if (r > ls.max_r) ls.max_r = r;
      if (z > ls.max_z) ls.max_z = z;
      if (r < ls.min_r) ls.min_r = r;
      if (z < ls.min_z) ls.min_z = z;
    }
  };

  ThreadPool::instance().run(static_cast<int>(T),
      [&](int t) { worker(static_cast<unsigned>(t)); });

  bool any_finite = false;
  for (const auto &ls : locals) {
    if (!ls.saw_finite) continue;
    any_finite = true;
    if (ls.max_r > max_r) max_r = ls.max_r;
    if (ls.max_z > max_z) max_z = ls.max_z;
    if (ls.min_r < min_r) min_r = ls.min_r;
    if (ls.min_z < min_z) min_z = ls.min_z;
  }

  (void)any_finite;
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::radiusSearch(PointSourceType p, float radius_r, float radius_t, float radius_z, float radius, std::vector<int> &voxel_ids, int max_nn)
{
  float t_x = p.x;
  float t_y = p.y;
  float t_z = p.z;

  double r = sqrt(t_x * t_x + t_y * t_y);
  double t = atan2(t_y, t_x);
  if(t<0)
    t += 2 * M_PI;

  int max_id_r = static_cast<int>(floor((r + radius_r) / voxel_r_));
  int max_id_z = static_cast<int>(floor((t_z + radius_z) / voxel_z_));

  int min_id_r = static_cast<int>(floor((r - radius_r) / voxel_r_));
  int min_id_z = static_cast<int>(floor((t_z - radius_z) / voxel_z_));

  max_id_r = (max_id_r > real_max_br_) ? real_max_br_ : max_id_r;
  max_id_z = (max_id_z > real_max_bz_) ? real_max_bz_ : max_id_z;

  min_id_r = (min_id_r < real_min_br_) ? real_min_br_ : min_id_r;
  min_id_z = (min_id_z < real_min_bz_) ? real_min_bz_ : min_id_z;

  const double kArcCap = (arc_cap_ > 0.0)
      ? arc_cap_ : std::numeric_limits<double>::infinity();
  int nn = 0;

  for (int idr = min_id_r; idr <= max_id_r && nn < max_nn; idr++) {
    const int n_theta = ringThetaCount(idr);
    const double w = 2.0 * M_PI / n_theta;

    const double span_rad = std::min(static_cast<double>(radius_t),
                                     kArcCap / std::max(r, 1e-6) + w);
    const int ct_idx = static_cast<int>(floor(t / w));
    const int span = std::max(1, static_cast<int>(std::ceil(span_rad / w)));
    int lo = ct_idx - span, hi = ct_idx + span;
    if (hi - lo + 1 >= n_theta) { lo = 0; hi = n_theta - 1; }

    for (int idt_raw = lo; idt_raw <= hi && nn < max_nn; idt_raw++) {
      int idt = ((idt_raw % n_theta) + n_theta) % n_theta;
      for (int idz = min_id_z; idz <= max_id_z && nn < max_nn; idz++) {
        int vid = voxelIdRing(idr, idt, idz);
        if (vid < 0) continue;

        if ((*points_per_voxel_)[vid] >= min_points_per_voxel_) {
          const double c0 = (*centroid_)[vid](0);
          const double c1 = (*centroid_)[vid](1);
          const double c2 = (*centroid_)[vid](2);
          const double cr = std::sqrt(c0 * c0 + c1 * c1);
          const double ct = std::atan2(c1, c0);
          const double dt = std::atan2(std::sin(t - ct), std::cos(t - ct));
          const bool admit =
              std::fabs(cr - r) < static_cast<double>(radius_r) &&
              std::fabs(dt) < static_cast<double>(radius_t) &&
              std::fabs(dt) * r < kArcCap &&
              std::fabs(c2 - static_cast<double>(t_z)) < static_cast<double>(radius_z);
          if (admit) {
            nn++;
            voxel_ids.push_back(vid);
          }
        }
      }
    }
  }
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::scatterPointsToVoxelGrid()
{
  const int n_points = static_cast<int>(source_cloud_->points.size());
  const int n_voxels = static_cast<int>(centroid_->size());
  if (n_points == 0 || n_voxels == 0) return;

  unsigned hw = std::thread::hardware_concurrency();
  const unsigned n_threads = std::max(1u, hw ? hw : 4u);

  constexpr int kMutexPoolSize = 1024;
  std::vector<std::mutex> voxel_mtx(kMutexPoolSize);

  std::vector<std::atomic<bool>> initialized(n_voxels);
  for (int i = 0; i < n_voxels; ++i) initialized[i].store(false, std::memory_order_relaxed);

  auto worker = [&](int beg, int end)
  {
    struct Accum {
      Eigen::Vector3d sum = Eigen::Vector3d::Zero();
      Eigen::Matrix3d sumsq = Eigen::Matrix3d::Zero();
      std::array<int, 20> sem{};
      std::vector<int> pids;
      int count = 0;
    };

    std::unordered_map<int, Accum> local;
    local.reserve(std::max(1, (end - beg) / 4));

    for (int pid = beg; pid < end; ++pid) {
      const auto& pt = source_cloud_->points[pid];
      const int vid = voxelId(pt);
      if (vid < 0 || vid >= n_voxels) continue;

      Eigen::Vector3d p3d(pt.x, pt.y, pt.z);

      int semantic_category = static_cast<int>(pt.intensity * 20.0 / 65535.0);
      if (semantic_category < 0) semantic_category = 0;
      if (semantic_category > 19) semantic_category = 19;

      auto& a = local[vid];
      a.sum += p3d;
      a.sumsq.noalias() += p3d * p3d.transpose();
      a.pids.push_back(pid);
      a.count += 1;
      a.sem[semantic_category] += 1;
    }

    for (auto& kv : local) {
      const int vid = kv.first;
      Accum& a = kv.second;

      std::lock_guard<std::mutex> lk(voxel_mtx[vid & (kMutexPoolSize - 1)]);

      if (!initialized[vid].load(std::memory_order_acquire)) {
        (*centroid_)[vid].setZero();
        (*points_per_voxel_)[vid] = 0;
        (*tmp_centroid_)[vid].setZero();
        (*tmp_cov_)[vid].setIdentity();
        (*tmp_semantic_percentage_)[vid].clear();
        (*tmp_semantic_percentage_)[vid].resize(20, 0);
        (*points_id_)[vid].clear();
        initialized[vid].store(true, std::memory_order_release);
      }

      (*tmp_centroid_)[vid] += a.sum;
      (*tmp_cov_)[vid]      += a.sumsq;

      if ((*tmp_semantic_percentage_)[vid].size() < 20)
        (*tmp_semantic_percentage_)[vid].resize(20, 0);

      for (int i = 0; i < 20; ++i)
        (*tmp_semantic_percentage_)[vid][i] += a.sem[i];

      auto& gid = (*points_id_)[vid];
      gid.insert(gid.end(), a.pids.begin(), a.pids.end());

      (*points_per_voxel_)[vid] += a.count;
    }
  };

  ThreadPool::instance().run(static_cast<int>(n_threads), [&](int t) {
    int beg = static_cast<int>((uint64_t)n_points *  t      / n_threads);
    int end = static_cast<int>((uint64_t)n_points * (t + 1) / n_threads);
    worker(beg, end);
  });
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::updateBoundaries(float max_r, float max_t, float max_z,
                          float min_r, float min_t, float min_z)
{

  float new_max_r, new_max_t, new_max_z;
  float new_min_r, new_min_t, new_min_z;

  new_max_r = (max_r_ >= max_r) ? max_r_ : max_r;
  new_max_t = (max_t_ >= max_t) ? max_t_ : max_t;
  new_max_z = (max_z_ >= max_z) ? max_z_ : max_z;

  new_min_r = (min_r_ <= min_r) ? min_r_ : min_r;
  new_min_t = (min_t_ <= min_t) ? min_t_ : min_t;
  new_min_z = (min_z_ <= min_z) ? min_z_ : min_z;

  if (new_max_r > max_r_ || new_max_t > max_t_ || new_max_z > max_z_ ||
      new_min_r < min_r_ || new_min_t < min_t_ || new_min_z < min_z_) {

    int max_b_r = static_cast<int> (floor(new_max_r / voxel_r_));
    int max_b_t = static_cast<int> (floor(new_max_t / voxel_t_));
    int max_b_z = static_cast<int> (floor(new_max_z / voxel_z_));

    int min_b_r = static_cast<int> (floor(new_min_r / voxel_r_));
    int min_b_t = static_cast<int> (floor(new_min_t / voxel_t_));
    int min_b_z = static_cast<int> (floor(new_min_z / voxel_z_));

    int real_max_br = max_b_r;
    int real_max_bt = max_b_t;
    int real_max_bz = max_b_z;

    int real_min_br = min_b_r;
    int real_min_bt = min_b_t;
    int real_min_bz = min_b_z;

    max_b_r = roundUp(max_b_r, MAX_BR_);
    max_b_t = roundUp(max_b_t, MAX_BT_);
    max_b_z = roundUp(max_b_z, MAX_BZ_);

    min_b_r = roundDown(min_b_r, MAX_BR_);
    min_b_t = roundDown(min_b_t, MAX_BT_);
    min_b_z = roundDown(min_b_z, MAX_BZ_);

    if (max_b_r > max_b_r_ || max_b_t > max_b_t_ || max_b_z > max_b_z_ ||
        min_b_r < min_b_r_ || min_b_t < min_b_t_ || min_b_z < min_b_z_) {
      int vgrid_r = max_b_r - min_b_r + 1;
      int vgrid_t = max_b_t - min_b_t + 1;
      int vgrid_z = max_b_z - min_b_z + 1;

      int voxel_num = vgrid_r * vgrid_t * vgrid_z;

      boost::shared_ptr<std::vector<Eigen::Vector3d> > old_centroid = centroid_;
      boost::shared_ptr<std::vector<Eigen::Matrix3d> > old_icovariance = icovariance_;
      boost::shared_ptr<std::vector<std::vector<int> > > old_points_id = points_id_;
      boost::shared_ptr<std::vector<int> > old_points_per_voxel = points_per_voxel_;

      boost::shared_ptr<std::vector<Eigen::Vector3d> > old_tmp_centroid = tmp_centroid_;
      boost::shared_ptr<std::vector<Eigen::Matrix3d> > old_tmp_cov = tmp_cov_;

      centroid_ = boost::make_shared<std::vector<Eigen::Vector3d> >(voxel_num);
      icovariance_ = boost::make_shared<std::vector<Eigen::Matrix3d> >(voxel_num);
      semantic_percentage_ = boost::make_shared<std::vector<std::vector<double> > >(voxel_num);
      points_id_ = boost::make_shared<std::vector<std::vector<int> > >(voxel_num);
      points_per_voxel_ = boost::make_shared<std::vector<int> >(voxel_num, 0);
      tmp_centroid_ = boost::make_shared<std::vector<Eigen::Vector3d> >(voxel_num);
      tmp_cov_ = boost::make_shared<std::vector<Eigen::Matrix3d> >(voxel_num);

      int idr, idt, idz;
      int old_id, new_id;

      for (int idr = real_min_br_; idr <= real_max_br_; idr++) {
        for (int idt = real_min_bt_; idt <= real_max_bt_; idt++) {
          for (int idz = real_min_bz_; idz <= real_max_bz_; idz++) {
            old_id = voxelId(idr, idt, idz,
                      min_b_r_, min_b_t_, min_b_z_,
                      vgrid_r_, vgrid_t_, vgrid_z_);
            new_id = voxelId(idr, idt, idz,
                      min_b_r, min_b_t, min_b_z,
                      vgrid_r, vgrid_t, vgrid_z);

            if ((*old_points_id)[old_id].size() > 0) {
              (*points_per_voxel_)[new_id] = (*old_points_per_voxel)[old_id];
              (*centroid_)[new_id] = (*old_centroid)[old_id];
              (*icovariance_)[new_id] = (*old_icovariance)[old_id];
              (*points_id_)[new_id] = (*old_points_id)[old_id];

              (*tmp_centroid_)[new_id] = (*old_tmp_centroid)[old_id];
              (*tmp_cov_)[new_id] = (*old_tmp_cov)[old_id];
            }
          }
        }
      }

      max_b_r_ = max_b_r;
      max_b_t_ = max_b_t;
      max_b_z_ = max_b_z;

      min_b_r_ = min_b_r;
      min_b_t_ = min_b_t;
      min_b_z_ = min_b_z;

      vgrid_r_ = vgrid_r;
      vgrid_t_ = vgrid_t;
      vgrid_z_ = vgrid_z;

      voxel_num_ = voxel_num;

    }
    real_min_br_ = real_min_br;
    real_min_bt_ = real_min_bt;
    real_min_bz_ = real_min_bz;

    real_max_br_ = real_max_br;
    real_max_bt_ = real_max_bt;
    real_max_bz_ = real_max_bz;

    max_r_ = new_max_r;
    max_t_ = new_max_t;
    max_z_ = new_max_z;

    min_r_ = new_min_r;
    min_t_ = new_min_t;
    min_z_ = new_min_z;

  }
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::update(typename pcl::PointCloud<PointSourceType>::Ptr new_cloud)
{
  if (new_cloud->points.size() <= 0) {
    return;
  }

  float new_max_r, new_max_t, new_max_z;
  float new_min_r, new_min_t, new_min_z;

  findBoundaries(new_cloud, new_max_r, new_max_t, new_max_z, new_min_r, new_min_t, new_min_z);

  updateBoundaries(new_max_r, new_max_t, new_max_z, new_min_r, new_min_t, new_min_z);

  updateVoxelContent(new_cloud);

  *source_cloud_ += *new_cloud;
}

template <typename PointSourceType>
void CircularVoxelGrid<PointSourceType>::updateVoxelContent(typename pcl::PointCloud<PointSourceType>::Ptr new_cloud)
{
  int total_points_num = source_cloud_->points.size();

  for (int i = 0; i < new_cloud->points.size(); i++) {
    PointSourceType p = new_cloud->points[i];
    Eigen::Vector3d p3d(p.x, p.y, p.z);

    double r = sqrt(p.x * p.x + p.y * p.y);
    double t = atan2(p.y, p.x);
    if(t<0)
      t += 2 * M_PI;

    int vr = static_cast<int>(floor(r / voxel_r_));
    int vt = static_cast<int>(floor(t / voxel_t_));
    int vz = static_cast<int>(floor(p.z / voxel_z_));
    int vid = voxelId(vr, vt, vz, min_b_r_, min_b_t_, min_b_z_, vgrid_r_, vgrid_t_, vgrid_z_);
    std::vector<int> &tmp_pid = (*points_id_)[vid];

    if (tmp_pid.size() == 0) {
      (*centroid_)[vid].setZero();
      (*tmp_cov_)[vid].setZero();
      (*tmp_centroid_)[vid].setZero();
    }

    (*tmp_centroid_)[vid] += p3d;
    (*tmp_cov_)[vid] += p3d * p3d.transpose();
    (*points_id_)[vid].push_back(total_points_num + i);

    int ipoint_num = (*points_id_)[vid].size();
    (*points_per_voxel_)[vid] = ipoint_num;

    double point_num = static_cast<double>(ipoint_num);
    Eigen::Vector3d pt_sum = (*tmp_centroid_)[vid];

    (*centroid_)[vid] = (*tmp_centroid_)[vid] / point_num;

    if (ipoint_num >= min_points_per_voxel_) {
      Eigen::Matrix3d covariance;
      covariance = ((*tmp_cov_)[vid] - 2.0 * (pt_sum * (*centroid_)[vid].transpose())) / point_num + (*centroid_)[vid] * (*centroid_)[vid].transpose();
      covariance *= (point_num - 1.0) / point_num;

      SymmetricEigensolver3x3 sv(covariance);

      sv.compute();
      Eigen::Matrix3d evecs = sv.eigenvectors();
      Eigen::Matrix3d evals = sv.eigenvalues().asDiagonal();

      if (evals(0, 0) < 0 || evals(1, 1) < 0 || evals(2, 2) <= 0) {
        (*points_per_voxel_)[vid] = -1;
        continue;
      }

      double min_cov_eigvalue = evals(2, 2) * 0.01;

      if (evals(0, 0) < min_cov_eigvalue) {
        evals(0, 0) = min_cov_eigvalue;

        if (evals(1, 1) < min_cov_eigvalue) {
          evals(1, 1) = min_cov_eigvalue;
        }

        covariance = evecs * evals * evecs.inverse();
      }

      (*icovariance_)[vid] = covariance.inverse();
    }
  }
}

template class CircularVoxelGrid<pcl::PointXYZI>;

}
