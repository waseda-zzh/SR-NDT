#ifndef NDT_MAPPER_H
#define NDT_MAPPER_H

#include <fstream>
#include <glog/logging.h>
#include <iostream>
#include <math.h>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <time.h>
#include <fstream>

#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/Bool.h>
#include <std_msgs/Float32.h>
#include <std_srvs/Empty.h>
#include <queue>

#include <tf2/LinearMath/Quaternion.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2_eigen/tf2_eigen.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <geometry_msgs/TransformStamped.h>

#include <pcl/io/io.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/registration/ndt.h>
#include <pcl_conversions/pcl_conversions.h>

#include "lidar_localizer_msg/SaveMap.h"
#include "ndt_cpu/NormalDistributionsTransform.h"

namespace ndt_mapping {

class Pose {
public:
  Pose() { x = y = z = roll = pitch = yaw = 0.0; }
  virtual ~Pose() = default;
  void setPose(const Eigen::Matrix4f &t, const tf2::Matrix3x3 &m) {
    x = t(0, 3);
    y = t(1, 3);
    z = t(2, 3);
    m.getRPY(roll, pitch, yaw, 1);
  }

  double calDistance() {
    double dis = sqrt(x * x + y * y + z * z);
    return dis;
  }
  void operator=(const Pose &p) {
    x = p.x;
    y = p.y;
    z = p.z;
    roll = p.roll;
    pitch = p.pitch;
    yaw = p.yaw;
  }

  Pose operator+(const Pose &p) const {
    Pose res;
    res.x = x + p.x;
    res.y = y + p.y;
    res.z = z + p.z;
    res.roll = roll + p.roll;
    res.pitch = pitch + p.pitch;
    res.yaw = yaw + p.yaw;
    return res;
  }

  Pose operator-(const Pose &p) const {
    Pose res;
    res.x = x - p.x;
    res.y = y - p.y;
    res.z = z - p.z;

    double diff_rad = yaw - p.yaw;
    if (diff_rad >= M_PI)
      diff_rad = diff_rad - 2 * M_PI;
    else if (diff_rad < -M_PI)
      diff_rad = diff_rad + 2 * M_PI;
    res.yaw = diff_rad;

    res.roll = 0;
    res.pitch = 0;

    return res;
  }

  friend inline std::ostream &operator<<(std::ostream &os, const Pose &p) {
    os << std::fixed << std::setprecision(2) << " Position: (x:" << p.x
       << ") (y:" << p.y << ") (z:" << p.z << "); "
       << "Rotation: (roll:" << p.roll << ") (pitch:" << p.pitch
       << ") (yaw:" << p.yaw << ")\n";
    return os;
  }

  double x, y, z, roll, pitch, yaw;
};

class NDTMapper {
public:
  struct Config {
    int ros_spinner_threads = std::thread::hardware_concurrency();

    int save_frame_point = 10;
    int dynamic_map_size = 10;

    int max_iter = 30;
    float ndt_res = 1.0;
    double step_size = 0.1;
    double trans_eps = 0.01;
    double voxel_leaf_size = 2.0;
    double circular_leaf_size_radical = 0.5;
    double circular_leaf_size_theta = 12;
    double circular_leaf_size_height = 0.5;
    double circular_theta_subdiv_radius = 30.0;
    int circular_theta_subdiv_mult = 2;
    double circular_arc_cap = 1.0;
    bool boundary_semantic_only = true;
    int dynamic_filter_mode = 2;
    double dyn_point_tau = 0.05;
    int dyn_cluster_min = 5;
    std::string map_dump_path = "";
    std::string dynamic_filter_log = "";
    double min_scan_range = 5.0;
    double max_scan_range = 200.0;
    double vertical_angle_fix = 0.0;
    double min_add_scan_shift = 1.0;
    bool use_semantic = false;
    double semantic_weight = 0.1;
    double geometry_weight = 0.9;
    int thread_num = 8;

  };
  std::ofstream kittiFile;

  NDTMapper(const ros::NodeHandle &nh, const ros::NodeHandle &nh_private);
  ~NDTMapper();

  void points_callback(const sensor_msgs::PointCloud2::ConstPtr &input);
  void odom_callback(const nav_msgs::Odometry::ConstPtr &input);
  void imu_callback(const sensor_msgs::Imu::Ptr &input);

  void points_processor();

  const Config &getConfig() const { return config_; }

  template <typename Type>
  void Pose2MsgPose(Type msg_ptr, const Pose current_value);
  Pose MsgPose2Pose(const nav_msgs::Odometry::ConstPtr &input);
  Eigen::Matrix4f Pose2Matrix(const Pose &p);

  tf2::Matrix3x3 setValue(const Eigen::Matrix4f &t) {
    tf2::Matrix3x3 mat;
    mat.setValue(static_cast<double>(t(0, 0)), static_cast<double>(t(0, 1)),
                static_cast<double>(t(0, 2)), static_cast<double>(t(1, 0)),
                static_cast<double>(t(1, 1)), static_cast<double>(t(1, 2)),
                static_cast<double>(t(2, 0)), static_cast<double>(t(2, 1)),
                static_cast<double>(t(2, 2)));
    return mat;
  }

  cpu::NormalDistributionsTransform<pcl::PointXYZI, pcl::PointXYZI> ndt_;
  ros::Time last_lidar_time_;

private:
  void setupMembers();
  void setupRos();
  void setConfig();
  void getTF();
  void setTF();
  pcl::PointCloud<pcl::PointXYZI>::Ptr
  filterPoints(const sensor_msgs::PointCloud2::ConstPtr &input);
  Eigen::Matrix4f
  calTranslation(const pcl::PointCloud<pcl::PointXYZI>::Ptr scan_ptr,
                 pcl::PointCloud<pcl::PointXYZI>::Ptr transformed_scan_ptr,
                 const pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_scan_ptr);
  bool saveMap(lidar_localizer_msg::SaveMap::Request &req,
               lidar_localizer_msg::SaveMap::Response &res);
  bool savePose(Eigen::Matrix4f t, ros::Time stamp);
  void pubOtherMsgs(const sensor_msgs::PointCloud2::ConstPtr &input);
  void processPointCloudLoop();

  Config config_;

  std::queue<sensor_msgs::PointCloud2ConstPtr> pointCloudQueue;
  std::mutex mBuf;
  std::thread processing_thread_;
  std::atomic<bool> processing_thread_running_;

  Pose previous_pose, current_pose, added_pose;
  Pose imu_pose, odom_pose, guess_lidar_pose, guess_base_pose;
  Pose diff_pose, offset_imu, offset_odom;

  Eigen::Matrix4f tf_btol, tf_ltob;

  ros::NodeHandle nh_;
  ros::NodeHandle nh_private_;

  ros::Publisher current_odom_pub, offset_odom_pub, odom_path;
  ros::Publisher current_pose_pub, path_viz_pub;
  ros::Publisher ndt_map_pub, ndt_scan_pub, current_lidar_pub, ndt_dynamic_map_pub;
  ros::Subscriber points_sub, odom_sub, imu_sub;

  nav_msgs::Path ndtPath;

  ros::ServiceServer save_map_srv;

  ros::Time current_scan_time;
  ros::Time previous_scan_time;
  ros::Duration scan_duration;

  tf2_ros::TransformBroadcaster br_;
  pcl::PointCloud<pcl::PointXYZI> map;
  pcl::PointCloud<pcl::PointXYZI>::Ptr dynamicMapBuf[2];
  int dynamicMapBufIdx = 0;
  Eigen::Matrix4f dynamicMapAnchorPose_ = Eigen::Matrix4f::Identity();
  std::vector<Eigen::Matrix4f> poseDatabase;

  std::deque<pcl::PointCloud<pcl::PointXYZI> > dynamicMapQueue;


  nav_msgs::Path path_buffer;
  std::vector<float> b2l_tf;
  std::string lidar_frame;

  bool no_b2l_tf = false;
  bool _use_imu = false;
  bool _use_odom = false;
  bool _imu_upside_down = false;
  bool _odom_inverse = false;
  bool _debug_print = true;
  bool _incremental_voxel_update = false;
  bool _pub_dynamic_map = false;

  std::string _imu_topic = "/imu_raw";
  std::string _lidar_topic = "points_raw";
  std::string _odom_topic = "/vehicle/odom";
  std::string _output_odom_topic = "/guess_pose_odom";
  std::string _odom_lidar_topic = "/odom_lidar";
  std::string _output_offset_odom = "/offset_leg_odom";

  int final_num_iteration;
  bool has_converged;
  double ndtcalculation, setinput, whole;

  std::ofstream ndt_calculation, set_input, whole_time;
  std::ofstream map_dump_;
  std::mutex lockPointCloud;
};

}

#endif
