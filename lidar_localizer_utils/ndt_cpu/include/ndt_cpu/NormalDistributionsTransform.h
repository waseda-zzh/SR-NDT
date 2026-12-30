#ifndef CPU_NDT_H_
#define CPU_NDT_H_

#include "Registration.h"
#include <fstream>

#ifdef SNDT_CUBIC
#include "VoxelGrid.h"
#else
#include "CircularVoxelGrid.h"
#endif
#include <eigen3/Eigen/Geometry>
#include <omp.h>
#include <Eigen/Eigenvalues>

namespace cpu {

template <typename PointSourceType, typename PointTargetType>
class NormalDistributionsTransform: public Registration<PointSourceType, PointTargetType> {
public:
  NormalDistributionsTransform();

  void setStepSize(double step_size);

  void setResolution(float resolution);

  void setSemantic(bool useSemantic);

  void setWeight(double geometry_weight, double semantic_weight, int thread_num_);

  void setCircularResolution(double r, double t, double z);

  void setOutlierRatio(double olr);

  double getStepSize() const;

  float getResolution() const;

  double getOutlierRatio() const;

  double getTransformationProbability() const;

  int getRealIterations();

  void setInputTarget(typename pcl::PointCloud<PointTargetType>::Ptr input);

  void setMapSensorOrigin(double x, double y) { voxel_grid_.setSensorOrigin(x, y); }

  void setThetaSubdiv(double radius, int mult) {
    voxel_grid_.setThetaSubdiv(radius, mult);
    trans_voxel_grid.setThetaSubdiv(radius, mult);
  }

  void setArcCap(double cap_m) {
    voxel_grid_.setArcCap(cap_m);
    trans_voxel_grid.setArcCap(cap_m);
  }

  void setDynamicFilter(int mode, double tau, int cluster_min,
                        const std::string &log_path) {
    dyn_filter_mode_ = mode;
    dyn_point_tau_ = tau;
    dyn_cluster_min_ = cluster_min;
    dyn_log_path_ = log_path;
  }

  void setBoundarySemantic(bool enable) {
    boundary_sem_only_ = enable;
    voxel_grid_.setBoundaryFlags(enable);
  }

  void updateVoxelGrid(typename pcl::PointCloud<PointTargetType>::Ptr new_cloud);

protected:
  void computeTransformation(const Eigen::Matrix<float, 4, 4> &guess);


  using Registration<PointSourceType, PointTargetType>::transformation_epsilon_;
  using Registration<PointSourceType, PointTargetType>::max_iterations_;
  using Registration<PointSourceType, PointTargetType>::source_cloud_;
  using Registration<PointSourceType, PointTargetType>::trans_cloud_;
  using Registration<PointSourceType, PointTargetType>::converged_;
  using Registration<PointSourceType, PointTargetType>::nr_iterations_;
  using Registration<PointSourceType, PointTargetType>::final_transformation_;
  using Registration<PointSourceType, PointTargetType>::transformation_;
  using Registration<PointSourceType, PointTargetType>::previous_transformation_;
  using Registration<PointSourceType, PointTargetType>::target_cloud_updated_;
  using Registration<PointSourceType, PointTargetType>::target_cloud_;

private:
    double auxilaryFunction_PsiMT (double a, double f_a, double f_0, double g_0, double mu = 1.e-4);

    double auxilaryFunction_dPsiMT (double g_a, double g_0, double mu = 1.e-4);

    double updateIntervalMT (double &a_l, double &f_l, double &g_l,
                double &a_u, double &f_u, double &g_u,
                double a_t, double f_t, double g_t);

    double trialValueSelectionMT (double a_l, double f_l, double g_l,
                  double a_u, double f_u, double g_u,
                  double a_t, double f_t, double g_t);

  void updateWeight(double semanticWeight, double geometricWeight);

  void computeAngleDerivatives(Eigen::Matrix<double, 6, 1> pose, bool compute_hessian = true);

  double computeStepLengthMT(const Eigen::Matrix<double, 6, 1> &x, Eigen::Matrix<double, 6, 1> &step_dir,
                double step_init, double step_max, double step_min, double &score,
                Eigen::Matrix<double, 6, 1> &score_gradient, Eigen::Matrix<double, 6, 6> &hessian,
                typename pcl::PointCloud<PointSourceType> &trans_cloud);

  void computeHessian(Eigen::Matrix<double, 6, 6> &hessian, typename pcl::PointCloud<PointSourceType> &trans_cloud, Eigen::Matrix<double, 6, 1> &p);

  double computeDerivatives(Eigen::Matrix<double, 6, 1> &score_gradient, Eigen::Matrix<double, 6, 6> &hessian,
                typename pcl::PointCloud<PointSourceType> &trans_cloud,
                Eigen::Matrix<double, 6, 1> pose, bool compute_hessian = true);
  void computePointDerivatives(Eigen::Vector3d &x, Eigen::Matrix<double, 3, 6> &point_gradient, Eigen::Matrix<double, 18, 6> &point_hessian, bool computeHessian = true);
  double updateDerivatives(Eigen::Matrix<double, 6, 1> &score_gradient, Eigen::Matrix<double, 6, 6> &hessian,
                Eigen::Matrix<double, 3, 6> point_gradient, Eigen::Matrix<double, 18, 6> point_hessian,
                Eigen::Vector3d &x_trans, Eigen::Matrix3d &c_inv, bool compute_hessian = true);
  void updateHessian(Eigen::Matrix<double, 6, 6> &hessian,
            Eigen::Matrix<double, 3, 6> point_gradient, Eigen::Matrix<double, 18, 6> point_hessian,
            Eigen::Vector3d &x_trans, Eigen::Matrix3d &c_inv);

  double gauss_d1_, gauss_d2_;
  double outlier_ratio_;
  Eigen::Vector3d j_ang_a_, j_ang_b_, j_ang_c_, j_ang_d_, j_ang_e_, j_ang_f_, j_ang_g_, j_ang_h_;

  Eigen::Vector3d h_ang_a2_, h_ang_a3_,
          h_ang_b2_, h_ang_b3_,
          h_ang_c2_, h_ang_c3_,
          h_ang_d1_, h_ang_d2_, h_ang_d3_,
          h_ang_e1_, h_ang_e2_, h_ang_e3_,
          h_ang_f1_, h_ang_f2_, h_ang_f3_;

  double dyn_filter_ms_;
  int frame;
  double step_size_;
  float resolution_;
  double resolution_radical, resolution_theta, resolution_height;
  double weight_geometry, weight_semantic;
  double trans_probability_;

  int real_iterations_;
  bool useSemantic_;
  bool boundary_sem_only_ = false;
  int dyn_filter_mode_ = 2;
  double dyn_point_tau_ = 0.05;
  int dyn_cluster_min_ = 5;
  std::string dyn_log_path_;
  std::ofstream dyn_log_;
  int thread_num;

  double semantic_dose_ = 0.02;
  bool weight_calibrated_ = false;
  std::vector<double> calib_gnorm_, calib_snorm_;

#ifdef SNDT_CUBIC
  VoxelGrid<PointSourceType> voxel_grid_;
  VoxelGrid<PointSourceType> trans_voxel_grid;
#else
  CircularVoxelGrid <PointSourceType> voxel_grid_;
  CircularVoxelGrid <PointSourceType> trans_voxel_grid;
#endif
};
}

#endif
