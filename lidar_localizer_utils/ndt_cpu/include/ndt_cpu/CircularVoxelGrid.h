#ifndef CPU_VGRID_H_
#define CPU_VGRID_H_

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <float.h>
#include <vector>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Geometry>
#include <boost/shared_ptr.hpp>
#include <boost/make_shared.hpp>
#include <omp.h>
#include <unordered_map>
#include <array>
#include <mutex>

namespace cpu {

template <typename PointSourceType>
class CircularVoxelGrid {
public:
  CircularVoxelGrid();

  void setInput(typename pcl::PointCloud<PointSourceType>::Ptr input);

  void radiusSearch(PointSourceType query_point, float radius_r, float radius_t, float radius_z, float radius, std::vector<int> &voxel_ids, int max_nn = INT_MAX);

  int getVoxelNum() const;
  int getPointsNumInVoxel(int vid) const;
  std::vector<int>& getPointsInVoxel(int vid);

  float getMaxR() const;
  float getMaxT() const;
  float getMaxZ() const;

  float getMinR() const;
  float getMinT() const;
  float getMinZ() const;

  float getVoxelR() const;
  float getVoxelT() const;
  float getVoxelZ() const;

  int getMaxBR() const;
  int getMaxBT() const;
  int getMaxBZ() const;

  int getMinBR() const;
  int getMinBT() const;
  int getMinBZ() const;

  int getVgridR() const;
  int getVgridT() const;
  int getVgridZ() const;

  void setLeafSize(float voxel_r, float voxel_t, float voxel_z);

  Eigen::Vector3d getCentroid(int voxel_id) const;
  Eigen::Matrix3d getInverseCovariance(int voxel_id) const;
  std::vector<double> getSemanticPercentage(int voxel_id) const;

  void update(typename pcl::PointCloud<PointSourceType>::Ptr new_cloud);

  int voxelId(PointSourceType p);

  int voxelId(PointSourceType p,
        float voxel_r, float voxel_t, float voxel_z,
        int min_b_r, int min_b_t, int min_b_z,
        int vgrid_r, int vgrid_t, int vgrid_z);

  int voxelId(int idr, int idt, int idz,
        int min_b_r, int min_b_t, int min_b_z,
        int size_r, int size_t, int size_z);

  int ringThetaCount(int idr_abs) const;
  double ringThetaWidth(int idr_abs) const;
  int voxelIdRing(int idr_abs, int idt_ring, int idz_abs) const;
  void setSensorOrigin(double x, double y) { sensor_origin_xy_ = Eigen::Vector2d(x, y); }
  void setThetaSubdiv(double radius, int mult) {
    theta_subdiv_radius_ = radius;
    theta_subdiv_mult_ = std::max(1, mult);
  }
  void setArcCap(double cap_m) { arc_cap_ = cap_m; }
  bool voxelBounds(int vid, double &r0, double &r1,
                   double &t0, double &t1, double &z0, double &z1) const;

  void setBoundaryFlags(bool enable) { boundary_enable_ = enable; }
  bool isBoundary(int vid) const {
    return boundary_enable_ && vid >= 0 &&
           vid < static_cast<int>(boundary_flag_.size()) && boundary_flag_[vid];
  }
private:
  void buildRingLayout();
  void buildBoundaryFlags();

  bool boundary_enable_ = false;
  std::vector<uint8_t> boundary_flag_;

  int max_theta_mult_ = 8;
  double theta_subdiv_radius_ = 30.0;
  int theta_subdiv_mult_ = 2;
  double arc_cap_ = 1.0;
  std::vector<int> theta_mult_;
  std::vector<int> ring_offset_;
  int layer_size_ = 0;
  Eigen::Vector2d sensor_origin_xy_ = Eigen::Vector2d::Zero();

  void initialize();

  void scatterPointsToVoxelGrid();

  void compute();

  void findBoundaries();

  void findBoundaries(typename pcl::PointCloud<PointSourceType>::Ptr input_cloud,
              float &max_r, float &max_t, float &max_z,
              float &min_r, float &min_t, float &min_z);

  void updateBoundaries(float max_r, float max_t, float max_z,
              float min_r, float min_t, float min_z);

  void updateVoxelContent(typename pcl::PointCloud<PointSourceType>::Ptr new_cloud);

  int roundUp(int input, int factor);
  int roundDown(int input, int factor);
  int div(int input, int divisor);

  typename pcl::PointCloud<PointSourceType>::Ptr source_cloud_;

  int voxel_num_;

  float max_r_, max_t_, max_z_;
  float min_r_, min_t_, min_z_;

  float voxel_r_, voxel_t_, voxel_z_;

  int max_b_r_, max_b_t_, max_b_z_;
  int min_b_r_, min_b_t_, min_b_z_;

  int vgrid_r_, vgrid_t_, vgrid_z_;

  int min_points_per_voxel_;

  boost::shared_ptr<std::vector<Eigen::Vector3d> > centroid_;
  boost::shared_ptr<std::vector<Eigen::Matrix3d> > icovariance_;
  boost::shared_ptr<std::vector<std::vector<double> > > semantic_percentage_;
  boost::shared_ptr<std::vector<std::vector<int> > > points_id_;
  boost::shared_ptr<std::vector<int> > points_per_voxel_;
  boost::shared_ptr<std::vector<Eigen::Vector3d> > tmp_centroid_;
  boost::shared_ptr<std::vector<Eigen::Matrix3d> > tmp_cov_;
  boost::shared_ptr<std::vector<std::vector<double> > > tmp_semantic_percentage_;

  int real_max_br_, real_max_bt_, real_max_bz_;
  int real_min_br_, real_min_bt_, real_min_bz_;

  static const int MAX_BR_ = 16;
  static const int MAX_BT_ = 18;
  static const int MAX_BZ_ = 8;
};
}

#endif
