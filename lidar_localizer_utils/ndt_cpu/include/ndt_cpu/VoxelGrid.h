#ifndef CPU_VGRID_H_
#define CPU_VGRID_H_

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <float.h>
#include <vector>
#include <eigen3/Eigen/Dense>
#include <eigen3/Eigen/Geometry>
#include "Octree.h"
#include <boost/shared_ptr.hpp>
#include <boost/make_shared.hpp>

namespace cpu {

template <typename PointSourceType>
class VoxelGrid {
public:
  VoxelGrid();

  void setInput(typename pcl::PointCloud<PointSourceType>::Ptr input);

  void radiusSearch(PointSourceType query_point, float radius, std::vector<int> &voxel_ids, int max_nn = INT_MAX);

  int getVoxelNum() const;

  float getMaxX() const;
  float getMaxY() const;
  float getMaxZ() const;

  float getMinX() const;
  float getMinY() const;
  float getMinZ() const;

  float getVoxelX() const;
  float getVoxelY() const;
  float getVoxelZ() const;

  int getMaxBX() const;
  int getMaxBY() const;
  int getMaxBZ() const;

  int getMinBX() const;
  int getMinBY() const;
  int getMinBZ() const;

  int getVgridX() const;
  int getVgridY() const;
  int getVgridZ() const;

  void setLeafSize(float voxel_x, float voxel_y, float voxel_z);

  double nearestNeighborDistance(PointSourceType query_point, float max_range);

  Eigen::Vector3d getCentroid(int voxel_id) const;
  Eigen::Matrix3d getCovariance(int voxel_id) const;
  Eigen::Matrix3d getInverseCovariance(int voxel_id) const;

  void update(typename pcl::PointCloud<PointSourceType>::Ptr new_cloud);

  int voxelId(PointSourceType p);
  int getPointsNumInVoxel(int vid) const { return (*points_per_voxel_)[vid]; }
  const std::vector<int> &getPointsInVoxel(int vid) const { return (*points_id_)[vid]; }
  const std::vector<double> &getSemanticPercentage(int vid) const { return (*semantic_percentage_)[vid]; }
  bool voxelBounds(int vid, double &x0, double &x1, double &y0, double &y1,
                   double &z0, double &z1) const;
  void setSensorOrigin(double, double) {}
  void setThetaSubdiv(double, int) {}
  void setArcCap(double) {}
  void setBoundaryFlags(bool) {}
  bool isBoundary(int) const { return false; }

private:

  typedef struct {
    int x, y, z;
  } OctreeDim;

  void initialize();

  void scatterPointsToVoxelGrid();

  void computeCentroidAndCovariance();

  void findBoundaries();

  void findBoundaries(typename pcl::PointCloud<PointSourceType>::Ptr input_cloud,
              float &max_x, float &max_y, float &max_z,
              float &min_x, float &min_y, float &min_z);

  int voxelId(PointSourceType p,
        float voxel_x, float voxel_y, float voxel_z,
        int min_b_x, int min_b_y, int min_b_z,
        int vgrid_x, int vgrid_y, int vgrid_z);

  int voxelId(int idx, int idy, int idz,
        int min_b_x, int min_b_y, int min_b_z,
        int size_x, int size_y, int size_z);

  void updateBoundaries(float max_x, float max_y, float max_z,
              float min_x, float min_y, float min_z);

  void updateVoxelContent(typename pcl::PointCloud<PointSourceType>::Ptr new_cloud);

  int nearestVoxel(PointSourceType query_point, Eigen::Matrix<float, 6, 1> boundaries, float max_range);

  int roundUp(int input, int factor);

  int roundDown(int input, int factor);

  int div(int input, int divisor);

  typename pcl::PointCloud<PointSourceType>::Ptr source_cloud_;

  int voxel_num_;
  float max_x_, max_y_, max_z_;
  float min_x_, min_y_, min_z_;
  float voxel_x_, voxel_y_, voxel_z_;

  int max_b_x_, max_b_y_, max_b_z_;
  int min_b_x_, min_b_y_, min_b_z_;
  int vgrid_x_, vgrid_y_, vgrid_z_;
  int min_points_per_voxel_;

  boost::shared_ptr<std::vector<Eigen::Vector3d> > centroid_;
  boost::shared_ptr<std::vector<Eigen::Matrix3d> > icovariance_;
  boost::shared_ptr<std::vector<std::vector<int> > > points_id_;
  boost::shared_ptr<std::vector<int> > points_per_voxel_;
  boost::shared_ptr<std::vector<Eigen::Vector3d> > tmp_centroid_;
  boost::shared_ptr<std::vector<Eigen::Matrix3d> > tmp_cov_;
  boost::shared_ptr<std::vector<std::vector<int> > > sem_counts_;
  boost::shared_ptr<std::vector<std::vector<double> > > semantic_percentage_;

  int real_max_bx_, real_max_by_, real_max_bz_;
  int real_min_bx_, real_min_by_, real_min_bz_;

  Octree<PointSourceType> octree_;

  static const int MAX_BX_ = 16;
  static const int MAX_BY_ = 16;
  static const int MAX_BZ_ = 8;
};
}

#endif
