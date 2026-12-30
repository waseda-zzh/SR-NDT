/**
 * Copyright (C) 2022, IADC, Hong Kong University of Science and Technology
 * MIT License
 * Author: Kin ZHANG (https://kin-zhang.github.io/)
 * Date: 2022-11-05
 * Description: the main file for ndt cal the translation between to points and
 * then publish the msg
 */

#include <omp.h>

#include <unordered_map>
#include "ndt_mapper.h"
#include "timer.h"

namespace ndt_mapping {

NDTMapper::NDTMapper(const ros::NodeHandle &nh,
                     const ros::NodeHandle &nh_private)
    : nh_(nh), nh_private_(nh_private), processing_thread_running_(true)  {
  setConfig();
  setupMembers();
  setupRos();

  last_lidar_time_ = ros::Time::now();
  setinput = 0.0;
  ndtcalculation = 0.0;
  whole = 0.0;
  processing_thread_ = std::thread(&NDTMapper::processPointCloudLoop, this);
}

NDTMapper::~NDTMapper() {
  processing_thread_running_ = false;
  if (processing_thread_.joinable()) {
    processing_thread_.join();
  }
}


void NDTMapper::processPointCloudLoop() {
  ros::Rate rate(10);
  while (processing_thread_running_) {
    std::cout<<"Waiting for semantic inference result: "<<(ros::Time::now() - last_lidar_time_).toSec()<<std::endl;

    if ((ros::Time::now() - last_lidar_time_).toSec() > 10.0 && pointCloudQueue.empty()) {
      ROS_WARN("No message received on [%s] for 10 seconds, shutting down.", _lidar_topic.c_str());
      ros::shutdown();
      break;
    }

    if (!pointCloudQueue.empty()) {
      points_processor();
    }
    rate.sleep();
  }
}

void NDTMapper::setupRos() {
  getTF();

  ndt_dynamic_map_pub = nh_.advertise<sensor_msgs::PointCloud2>("/ndt_dynamic_map", 10);
  current_odom_pub = nh_.advertise<nav_msgs::Odometry>(_output_odom_topic, 10);
  odom_path = nh_.advertise<nav_msgs::Path>("/ndt_path", 100);

  ndt_map_pub = nh_.advertise<sensor_msgs::PointCloud2>("/ndt_map", 10);
  ndt_scan_pub = nh_.advertise<sensor_msgs::PointCloud2>("/ndt_scan", 10);

  path_viz_pub = nh_.advertise<nav_msgs::Path>("/robot_path", 10);
  current_pose_pub = nh_.advertise<geometry_msgs::PoseStamped>("/current_pose", 10);
  current_lidar_pub = nh_.advertise<sensor_msgs::PointCloud2>(_odom_lidar_topic, 10);
  offset_odom_pub = nh_.advertise<nav_msgs::Odometry>(_output_offset_odom, 10);

  points_sub = nh_.subscribe(_lidar_topic, 10, &NDTMapper::points_callback, this);
  odom_sub = nh_.subscribe(_odom_topic, 10, &NDTMapper::odom_callback, this);
  imu_sub = nh_.subscribe(_imu_topic, 10, &NDTMapper::imu_callback, this);

  save_map_srv = nh_.advertiseService("/save_map", &NDTMapper::saveMap, this);
}

void NDTMapper::setTF(){

  geometry_msgs::TransformStamped transform_;
  tf2::Quaternion q_base, q_;
  transform_.header.stamp = current_scan_time;
  transform_.header.frame_id = "map";
  transform_.child_frame_id = "base_link";
  transform_.transform.translation.x = current_pose.x;
  transform_.transform.translation.y = current_pose.y;
  transform_.transform.translation.z = current_pose.z;

  q_base.setRPY(current_pose.roll, current_pose.pitch, current_pose.yaw);
  transform_.transform.rotation.x = q_base.x();
  transform_.transform.rotation.y = q_base.y();
  transform_.transform.rotation.z = q_base.z();
  transform_.transform.rotation.w = q_base.w();

  br_.sendTransform(transform_);

  if (no_b2l_tf) {
    transform_.header.stamp = current_scan_time;
    transform_.header.frame_id = "base_link";
    transform_.child_frame_id = lidar_frame;
    transform_.transform.translation.x = b2l_tf[0];
    transform_.transform.translation.y = b2l_tf[1];
    transform_.transform.translation.z = b2l_tf[2];

    q_.setRPY(b2l_tf[3], b2l_tf[4], b2l_tf[5]);
    transform_.transform.rotation.x = q_.x();
    transform_.transform.rotation.y = q_.y();
    transform_.transform.rotation.z = q_.z();
    transform_.transform.rotation.w = q_.w();

    br_.sendTransform(transform_);

    transform_.header.stamp = current_scan_time;
    transform_.header.frame_id = "base_link";
    transform_.child_frame_id = "odom";

    br_.sendTransform(transform_);
  }
}

void NDTMapper::points_callback(
  const sensor_msgs::PointCloud2::ConstPtr &input) {
  mBuf.lock();
  pointCloudQueue.push(input);
  mBuf.unlock();
  last_lidar_time_ = ros::Time::now();
}

void NDTMapper::points_processor() {

  mBuf.lock();
  auto input = pointCloudQueue.front();
  pointCloudQueue.pop();
  mBuf.unlock();

  double twhole = omp_get_wtime();
  current_scan_time = input->header.stamp;

  TIC;
  pcl::PointCloud<pcl::PointXYZI>::Ptr scan_ptr = filterPoints(input);
  pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_scan_ptr(
      new pcl::PointCloud<pcl::PointXYZI>());

  pcl::VoxelGrid<pcl::PointXYZI> voxel_grid_filter;
  voxel_grid_filter.setLeafSize(config_.voxel_leaf_size,
                                config_.voxel_leaf_size,
                                config_.voxel_leaf_size);
  voxel_grid_filter.setInputCloud(scan_ptr);
  voxel_grid_filter.filter(*filtered_scan_ptr);

  if (config_.use_semantic) {
    const float leaf = static_cast<float>(config_.voxel_leaf_size);
    auto key_of = [leaf](const pcl::PointXYZI &p) {
      const int64_t kx = static_cast<int64_t>(std::floor(p.x / leaf));
      const int64_t ky = static_cast<int64_t>(std::floor(p.y / leaf));
      const int64_t kz = static_cast<int64_t>(std::floor(p.z / leaf));
      return (kx * 73856093LL) ^ (ky * 19349663LL) ^ (kz * 83492791LL);
    };
    std::unordered_map<int64_t, std::array<uint16_t, 20>> leaf_hist;
    leaf_hist.reserve(filtered_scan_ptr->points.size() * 2);
    for (const auto &p : scan_ptr->points) {
      int lbl = static_cast<int>(p.intensity * 20.0f / 65535.0f);
      if (lbl < 0) lbl = 0;
      if (lbl > 19) lbl = 19;
      auto &h = leaf_hist[key_of(p)];
      h[lbl]++;
    }
    for (auto &p : filtered_scan_ptr->points) {
      const auto it = leaf_hist.find(key_of(p));
      if (it == leaf_hist.end()) continue;
      int best = 0;
      for (int c = 1; c < 20; ++c)
        if (it->second[c] > it->second[best]) best = c;
      p.intensity = best * 65535.0f / 20.0f;
    }
  }

  pcl::PointCloud<pcl::PointXYZI>::Ptr transformed_scan_ptr(
      new pcl::PointCloud<pcl::PointXYZI>());

  Eigen::Matrix4f t_localizer(Eigen::Matrix4f::Identity()),
      t_base_link(Eigen::Matrix4f::Identity());

  int currentID = poseDatabase.size();
  int dynamicMapStartID = currentID - config_.dynamic_map_size;


  double t0 = omp_get_wtime();
  t_localizer = calTranslation(scan_ptr, transformed_scan_ptr, filtered_scan_ptr);
  double t1 = omp_get_wtime();
  ndtcalculation +=  (t1 - t0)*1000.0;

  if(dynamicMapStartID > 0)
    t_localizer = dynamicMapAnchorPose_ * t_localizer;

  poseDatabase.push_back(t_localizer);

  tf2::Matrix3x3 mat_l, mat_b, mat_d;
  t_base_link = t_localizer * tf_ltob;
  mat_l = setValue(t_localizer);
  mat_b = setValue(t_base_link);

  guess_lidar_pose.setPose(t_localizer, mat_l);
  guess_base_pose.setPose(t_base_link, mat_b);
  current_pose = guess_base_pose;

  setTF();

  t0 = omp_get_wtime();
  double shift = (current_pose - added_pose).calDistance();

    TRE;
    added_pose = current_pose;
    pcl::transformPointCloud(*filtered_scan_ptr, *transformed_scan_ptr, t_localizer);
    map += *transformed_scan_ptr;

    if (map_dump_.is_open()) {
      for (const auto &p : transformed_scan_ptr->points) {
        const float lbl = std::floor(p.intensity * 20.0f / 65535.0f);
        const float rec[4] = {p.x, p.y, p.z, lbl};
        map_dump_.write(reinterpret_cast<const char *>(rec), sizeof(rec));
      }
    }

    if (_incremental_voxel_update == true && config_.save_frame_point == -1)
      ndt_.updateVoxelGrid(transformed_scan_ptr);
    else{
     if(dynamicMapStartID >= 0){
        if (!dynamicMapBuf[0]) {
          dynamicMapBuf[0].reset(new pcl::PointCloud<pcl::PointXYZI>());
          dynamicMapBuf[1].reset(new pcl::PointCloud<pcl::PointXYZI>());
        }
        dynamicMapBufIdx ^= 1;
        pcl::PointCloud<pcl::PointXYZI>::Ptr dynMapPtr = dynamicMapBuf[dynamicMapBufIdx];

        dynamicMapAnchorPose_ = poseDatabase[dynamicMapStartID+1];
        pcl::transformPointCloud(map, *dynMapPtr, dynamicMapAnchorPose_.inverse());

        {
          const Eigen::Matrix4f cur_in_anchor =
              dynamicMapAnchorPose_.inverse() * t_localizer;
          ndt_.setMapSensorOrigin(cur_in_anchor(0, 3), cur_in_anchor(1, 3));
        }

        if(_pub_dynamic_map){
          sensor_msgs::PointCloud2::Ptr dynamic_map_msg_ptr(new sensor_msgs::PointCloud2);
          pcl::toROSMsg(*dynMapPtr, *dynamic_map_msg_ptr);
          dynamic_map_msg_ptr->header.frame_id = "dynamic";
          dynamic_map_msg_ptr->header.stamp = current_scan_time;
          ndt_dynamic_map_pub.publish(*dynamic_map_msg_ptr);
        }
        ndt_.setInputTarget(dynMapPtr);
     }
      else
        ndt_.setInputTarget(map.makeShared());
    }
  t1 = omp_get_wtime();
  setinput += (t1-t0)*1000;

    sensor_msgs::PointCloud2::Ptr map_msg_ptr(new sensor_msgs::PointCloud2);
    pcl::transformPointCloud(*filtered_scan_ptr, *transformed_scan_ptr, t_localizer);
    transformed_scan_ptr->width  = static_cast<uint32_t>(transformed_scan_ptr->points.size());
    transformed_scan_ptr->height = 1;
    pcl::toROSMsg(*transformed_scan_ptr, *map_msg_ptr);
    map_msg_ptr->header.frame_id = "map";
    map_msg_ptr->header.stamp = current_scan_time;
    ndt_map_pub.publish(*map_msg_ptr);

    sensor_msgs::PointCloud2::Ptr scan_msg_ptr(new sensor_msgs::PointCloud2);
    pcl::toROSMsg(*scan_ptr, *scan_msg_ptr);
    scan_msg_ptr->header.frame_id = "camera_init";
    scan_msg_ptr->header.stamp = current_scan_time;
    ndt_scan_pub.publish(*scan_msg_ptr);

    if (config_.save_frame_point != -1) {
      int one_scan_points_num = (*scan_ptr).size();
      int saved_points_num = one_scan_points_num * config_.save_frame_point;

      if (map.size() > saved_points_num) {
        auto oldest = map.begin();
        auto end_num = map.begin() + (map.size() - saved_points_num);
        map.erase(oldest, end_num);
      }
    }

  pubOtherMsgs(input);

  double twholeend = omp_get_wtime();
  whole += (twholeend - twhole) *1000;

  if (_debug_print) {
    std::cout << "Sequence number: " << input->header.seq << std::endl;
    std::cout << "Average ndt calculation: " << ndtcalculation / currentID << std::endl;
    std::cout << "Average set input: " << setinput / currentID << std::endl;
    std::cout << "Average whole: " << whole / currentID << std::endl;

    std::cout << "-----------------------------------------------------------------" << std::endl;
  }
}

void NDTMapper::odom_callback(const nav_msgs::Odometry::ConstPtr &input) {
  static Pose initial_odom_ = MsgPose2Pose(input);
  Pose offset = MsgPose2Pose(input) - initial_odom_;

  nav_msgs::Odometry odom_to_pub;
  odom_to_pub.header.stamp = current_scan_time;
  odom_to_pub.header.frame_id = "map";
  odom_to_pub.child_frame_id = lidar_frame;
  odom_to_pub.twist = input->twist;

  if (_odom_inverse) {
    offset.x = -offset.x;
    offset.y = -offset.y;
    odom_to_pub.twist.twist.linear.x = -input->twist.twist.linear.x;
  }

  Pose2MsgPose(&(odom_to_pub.pose.pose), offset);
  offset_odom_pub.publish(odom_to_pub);
}

void NDTMapper::imu_callback(const sensor_msgs::Imu::Ptr &input) {
}

Eigen::Matrix4f NDTMapper::Pose2Matrix(const Pose &p) {
  Eigen::AngleAxisf rotation_x(p.roll, Eigen::Vector3f::UnitX());
  Eigen::AngleAxisf rotation_y(p.pitch, Eigen::Vector3f::UnitY());
  Eigen::AngleAxisf rotation_z(p.yaw, Eigen::Vector3f::UnitZ());

  Eigen::Translation3f translation(p.x, p.y, p.z);

  Eigen::Matrix4f poseMatrix =
      (translation * rotation_z * rotation_y * rotation_x).matrix();
  return poseMatrix;
}

Pose NDTMapper::MsgPose2Pose(const nav_msgs::Odometry::ConstPtr &input) {
  Pose res;

  Eigen::Quaterniond q(
      input->pose.pose.orientation.w, input->pose.pose.orientation.x,
      input->pose.pose.orientation.y, input->pose.pose.orientation.z);
  Eigen::Vector3d euler = q.toRotationMatrix().eulerAngles(0, 1, 2);

  res.x = input->pose.pose.position.x;
  res.y = input->pose.pose.position.y;
  res.z = input->pose.pose.position.z;
  res.roll = euler[0];
  res.pitch = euler[1];
  res.yaw = euler[2];

  return res;
}

template <typename Type>
void NDTMapper::Pose2MsgPose(Type msg_ptr, const Pose current_value) {
  tf2::Quaternion q;
  q.setRPY(current_value.roll, current_value.pitch, current_value.yaw);

  msg_ptr->position.x = current_value.x;
  msg_ptr->position.y = current_value.y;
  msg_ptr->position.z = current_value.z;
  msg_ptr->orientation.x = q.x();
  msg_ptr->orientation.y = q.y();
  msg_ptr->orientation.z = q.z();
  msg_ptr->orientation.w = q.w();
}

void NDTMapper::setupMembers() {
}

void NDTMapper::getTF() {
  tf2_ros::Buffer tf_buffer;
  tf2_ros::TransformListener tf_listener(tf_buffer);
  geometry_msgs::TransformStamped tf_baselink2primarylidar;

  double tf_x, tf_y, tf_z, tf_roll, tf_pitch, tf_yaw;
  bool received_tf = false;

  nh_private_.getParam("lidar_frame", lidar_frame);
  if(tf_buffer.canTransform("base_link", lidar_frame, ros::Time(), ros::Duration(1.0)))
  {
    try{
      tf_baselink2primarylidar = tf_buffer.lookupTransform("base_link", lidar_frame, ros::Time());
      received_tf = true;
    }
    catch (tf2::TransformException &ex) {
      ROS_WARN("Query base_link to primary lidar frame through TF tree failed: %s", ex.what());
      received_tf = false;
      no_b2l_tf = true;
    }
  }
  else
  {
    ROS_WARN("Query base_link to primary lidar frame through TF tree failed");
    received_tf = false;
    no_b2l_tf = true;
  }

  if (!received_tf) {
    LOG(INFO) << "Getting base link 2 LiDAR tf from config file!!!";
    if (!nh_private_.getParam("baselink2LiDAR", b2l_tf))
      ROS_ERROR(
          "Failed to get parameter from server. Please CHECK THE CONFIG FILE");
    else
      LOG(INFO) << "LOAD base2LiDAR TF success from CONFIG file, baselink to "
                   "LiDAR: [x,y,z,roll,pitch,yaw]"
                << b2l_tf[0] << b2l_tf[1] << b2l_tf[2] << b2l_tf[3] << b2l_tf[4]
                << b2l_tf[5];

    tf_baselink2primarylidar.transform.translation.x = b2l_tf[0];
    tf_baselink2primarylidar.transform.translation.y = b2l_tf[1];
    tf_baselink2primarylidar.transform.translation.z = b2l_tf[2];

    tf2::Quaternion quat;
    quat.setRPY(b2l_tf[3], b2l_tf[4], b2l_tf[5]);

    tf_baselink2primarylidar.transform.rotation.x = quat.x();
    tf_baselink2primarylidar.transform.rotation.y = quat.y();
    tf_baselink2primarylidar.transform.rotation.z = quat.z();
    tf_baselink2primarylidar.transform.rotation.w = quat.w();

    received_tf = true;
  }

  if (received_tf) {
    ROS_INFO("base_link to primary lidar transform queried successfully");

    tf_x = tf_baselink2primarylidar.transform.translation.x;
    tf_y = tf_baselink2primarylidar.transform.translation.y;
    tf_z = tf_baselink2primarylidar.transform.translation.z;

    Eigen::Translation3f tl_btol(tf_x, tf_y, tf_z);

    LOG(INFO) << "LOAD TF success, baselink to LiDAR: [x,y,z,roll,pitch,yaw]: "
              << tf_x << " , "<< tf_y << " , "<< tf_z << " , "<< tf_roll << " , "<< tf_pitch
              << " , " << tf_yaw;

    tf2::Quaternion quat(tf_baselink2primarylidar.transform.rotation.x,
                        tf_baselink2primarylidar.transform.rotation.y,
                        tf_baselink2primarylidar.transform.rotation.z,
                        tf_baselink2primarylidar.transform.rotation.w);

    tf2::Matrix3x3 mat(quat);
    mat.getRPY(tf_roll, tf_pitch, tf_yaw);

    Eigen::AngleAxisf rot_x_btol(tf_roll,
                                 Eigen::Vector3f::UnitX());
    Eigen::AngleAxisf rot_y_btol(tf_pitch, Eigen::Vector3f::UnitY());
    Eigen::AngleAxisf rot_z_btol(tf_yaw, Eigen::Vector3f::UnitZ());
    tf_btol = (tl_btol * rot_z_btol * rot_y_btol * rot_x_btol).matrix();
    tf_ltob = tf_btol.inverse();
  } else
    ROS_ERROR("Failed to query base_link to primary lidar transform");
}

void NDTMapper::setConfig() {
  nh_private_.getParam("use_odom", _use_odom);
  nh_private_.getParam("use_imu", _use_imu);
  nh_private_.getParam("imu_upside_down", _imu_upside_down);
  nh_private_.getParam("odom_inverse", _odom_inverse);
  nh_private_.getParam("imu_topic", _imu_topic);
  nh_private_.getParam("lidar_topic", _lidar_topic);
  nh_private_.getParam("odom_topic", _odom_topic);
  nh_private_.getParam("debug_print", _debug_print);
  nh_private_.getParam("output_odom_topic", _output_odom_topic);
  nh_private_.getParam("odom_lidar_topic", _odom_lidar_topic);

  nh_private_.getParam("incremental_voxel_update", _incremental_voxel_update);
  nh_private_.getParam("pub_dynamic_map", _pub_dynamic_map);
  nh_private_.getParam("resolution", config_.ndt_res);
  nh_private_.getParam("step_size", config_.step_size);
  nh_private_.getParam("use_semantic", config_.use_semantic);
  nh_private_.getParam("semantic_weight", config_.semantic_weight);
  nh_private_.getParam("geometry_weight", config_.geometry_weight);
  nh_private_.getParam("thread_num", config_.thread_num);
  nh_private_.getParam("trans_epsilon", config_.trans_eps);
  nh_private_.getParam("max_iterations", config_.max_iter);
  nh_private_.getParam("leaf_size", config_.voxel_leaf_size);
  nh_private_.getParam("circular_leaf_size_radical", config_.circular_leaf_size_radical);
  nh_private_.getParam("circular_leaf_size_theta", config_.circular_leaf_size_theta);
  nh_private_.getParam("circular_leaf_size_height", config_.circular_leaf_size_height);
  nh_private_.getParam("circular_theta_subdiv_radius", config_.circular_theta_subdiv_radius);
  nh_private_.getParam("circular_theta_subdiv_mult", config_.circular_theta_subdiv_mult);
  nh_private_.getParam("circular_arc_cap", config_.circular_arc_cap);
  nh_private_.getParam("boundary_semantic_only", config_.boundary_semantic_only);
  nh_private_.getParam("dynamic_filter_mode", config_.dynamic_filter_mode);
  nh_private_.getParam("dyn_point_tau", config_.dyn_point_tau);
  nh_private_.getParam("dyn_cluster_min", config_.dyn_cluster_min);
  nh_private_.getParam("map_dump_path", config_.map_dump_path);
  if (!config_.map_dump_path.empty())
    map_dump_.open(config_.map_dump_path, std::ios::out | std::ios::binary);
  nh_private_.getParam("dynamic_filter_log", config_.dynamic_filter_log);
  nh_private_.getParam("min_scan_range", config_.min_scan_range);
  nh_private_.getParam("max_scan_range", config_.max_scan_range);
  nh_private_.getParam("vertical_angle_fix", config_.vertical_angle_fix);
  nh_private_.getParam("min_add_scan_shift", config_.min_add_scan_shift);
  nh_private_.getParam("save_frame_point", config_.save_frame_point);
  nh_private_.getParam("dynamic_map_size", config_.dynamic_map_size);

  std::cout << "======================================> PARAM" << std::endl;
  std::cout << "lidar_topic: " << _lidar_topic << std::endl;
  std::cout << "thread_num: " << config_.thread_num << std::endl;
  std::cout << "use_odom: " << _use_odom << std::endl;
  std::cout << "use_imu: " << _use_imu << std::endl;
  std::cout << "imu_upside_down: " << _imu_upside_down << std::endl;
  std::cout << "imu_topic: " << _imu_topic << std::endl;
  std::cout << "incremental_voxel_update: " << _incremental_voxel_update<< std::endl;
  std::cout << "PARAM <====================================== " << std::endl;

  poseDatabase.clear();

  if (_debug_print)
    google::SetStderrLogging(google::INFO);
  else
    google::SetStderrLogging(google::WARNING);
}

pcl::PointCloud<pcl::PointXYZI>::Ptr
NDTMapper::filterPoints(const sensor_msgs::PointCloud2::ConstPtr &input) {
  pcl::PointCloud<pcl::PointXYZI> tmp, scan;
  pcl::PointXYZI p;
  double p_radius;
  pcl::fromROSMsg(*input, tmp);

  const double va_rad = config_.vertical_angle_fix * M_PI / 180.0;
  const bool do_va = std::fabs(va_rad) > 1e-9;
  const double va_sin = std::sin(va_rad);
  const double va_cos = std::cos(va_rad);

  #pragma omp parallel
  {
    std::vector<pcl::PointXYZI> local_scan;
    #pragma omp for nowait
    for (int i = 0; i < tmp.size(); i++) {
      pcl::PointXYZI p;
      p.x = (double)tmp[i].x;
      p.y = (double)tmp[i].y;
      p.z = (double)tmp[i].z;
      p.intensity = (double)tmp[i].intensity;

      if (do_va) {
        double rxy = sqrt(p.x * p.x + p.y * p.y);
        if (rxy > 1e-6) {
          double new_rxy = rxy * va_cos + p.z * va_sin;
          double new_z = p.z * va_cos - rxy * va_sin;
          double s = new_rxy / rxy;
          p.x *= s;
          p.y *= s;
          p.z = new_z;
        }
      }

      double p_radius = sqrt(p.x * p.x + p.y * p.y);
      if (config_.min_scan_range < p_radius && p_radius < config_.max_scan_range)
        local_scan.push_back(p);
    }

    #pragma omp critical
    scan.insert(scan.end(), local_scan.begin(), local_scan.end());
  }

  pcl::PointCloud<pcl::PointXYZI>::Ptr scan_ptr(
      new pcl::PointCloud<pcl::PointXYZI>(scan));
  return scan_ptr;
}

Eigen::Matrix4f NDTMapper::calTranslation(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr scan_ptr,
    pcl::PointCloud<pcl::PointXYZI>::Ptr transformed_scan_ptr,
    const pcl::PointCloud<pcl::PointXYZI>::Ptr filtered_scan_ptr) {
  TIC;
  static int initial_scan_loaded = 0;
  if (initial_scan_loaded == 0) {
    pcl::transformPointCloud(*scan_ptr, *transformed_scan_ptr, tf_btol);
    map += *transformed_scan_ptr;
    ndt_.setTransformationEpsilon(config_.trans_eps);
    ndt_.setStepSize(config_.step_size);
    ndt_.setSemantic(config_.use_semantic);
    ndt_.setWeight(config_.geometry_weight, config_.semantic_weight, config_.thread_num);
    ndt_.setResolution(config_.ndt_res);
    ndt_.setCircularResolution(config_.circular_leaf_size_radical, 2.0 * M_PI / config_.circular_leaf_size_theta, config_.circular_leaf_size_height);
    ndt_.setThetaSubdiv(config_.circular_theta_subdiv_radius, config_.circular_theta_subdiv_mult);
    ndt_.setArcCap(config_.circular_arc_cap);
    ndt_.setBoundarySemantic(config_.boundary_semantic_only);
    ndt_.setDynamicFilter(config_.dynamic_filter_mode, config_.dyn_point_tau,
                          config_.dyn_cluster_min, config_.dynamic_filter_log);
    ndt_.setMaximumIterations(config_.max_iter);
    pcl::PointCloud<pcl::PointXYZI>::Ptr inital_map_ptr(
        new pcl::PointCloud<pcl::PointXYZI>(map));
    ndt_.setInputTarget(inital_map_ptr);
    initial_scan_loaded = 1;
  }

  guess_lidar_pose = previous_pose + diff_pose;
  Pose guess_pose = guess_lidar_pose;
  Eigen::Matrix4f init_guess = Pose2Matrix(guess_pose) * tf_btol;

  if(poseDatabase.size()>config_.dynamic_map_size)
    init_guess = dynamicMapAnchorPose_.inverse() * Pose2Matrix(guess_pose);

  pcl::PointCloud<pcl::PointXYZI>::Ptr output_cloud(new pcl::PointCloud<pcl::PointXYZI>);

  ndt_.setInputSource(filtered_scan_ptr);
  ndt_.align(*output_cloud, init_guess);

  Eigen::Matrix4f t_localizer = ndt_.getFinalTransformation();
  has_converged = ndt_.hasConverged();
  final_num_iteration = ndt_.getFinalNumIteration();
  return t_localizer;
}

bool NDTMapper::saveMap(lidar_localizer_msg::SaveMap::Request &req,
                        lidar_localizer_msg::SaveMap::Response &res) {
  std::cout
      << "-----------------------------------------------------------------"
      << std::endl;
  TIC;
  std::string save_map_path = req.path;
  double save_map_filter_res = req.filter_res;
  std::cout << " ==========> ATTENTION! START SAVING MAP" << std::endl;
  std::cout << "filter resolution: " << save_map_filter_res << std::endl;
  std::cout << "save map path:     " << save_map_path << std::endl;

  lockPointCloud.lock();
  auto map_ptr = map.makeShared();
  if (save_map_filter_res == 0.0) {
    pcl::io::savePCDFileBinary(save_map_path, map);
    std::cout << "Saved " << map.points.size() << " data points to "
              << save_map_path << "." << std::endl;
  } else {
    pcl::PointCloud<pcl::PointXYZI>::Ptr map_filtered(
        new pcl::PointCloud<pcl::PointXYZI>());
    pcl::VoxelGrid<pcl::PointXYZI> voxel_grid_filter;
    voxel_grid_filter.setLeafSize(save_map_filter_res, save_map_filter_res,
                                  save_map_filter_res);
    voxel_grid_filter.setInputCloud(map_ptr);
    voxel_grid_filter.filter(*map_filtered);
    pcl::io::savePCDFileBinary(save_map_path, *map_filtered);
    std::cout << "Original: " << map.points.size() << " points." << std::endl;
    std::cout << "Filtered: " << map_filtered->points.size() << " points."
              << std::endl;
  }
  lockPointCloud.unlock();
  std::cout << " ===========> SAVE MAP SUCCESS, PLEASE CHECK:" << save_map_path
            << std::endl;
  std::cout
      << "-----------------------------------------------------------------"
      << std::endl;
  res.success = true;
  return res.success;
}

void NDTMapper::pubOtherMsgs(const sensor_msgs::PointCloud2::ConstPtr &input) {
  diff_pose = current_pose - previous_pose;
  previous_pose = current_pose;

  geometry_msgs::PoseStamped current_pose_msg, guess_pose_msg;
  current_pose_msg.header.frame_id = "map";
  current_pose_msg.header.stamp = current_scan_time;
  Pose2MsgPose(&(current_pose_msg.pose), current_pose);

  current_pose_pub.publish(current_pose_msg);
  current_lidar_pub.publish(input);

  nav_msgs::Odometry odom_to_pub;
  odom_to_pub.header.stamp = current_scan_time;
  odom_to_pub.header.frame_id = "map";
  odom_to_pub.child_frame_id = lidar_frame;

  scan_duration = current_scan_time - previous_scan_time;
  double secs = scan_duration.toSec();
  previous_scan_time.sec = current_scan_time.sec;
  previous_scan_time.nsec = current_scan_time.nsec;

  double current_velocity_x = diff_pose.x / secs;
  double current_velocity_y = diff_pose.y / secs;
  double current_velocity_z = diff_pose.z / secs;

  double yaw = current_pose.yaw;
  double pitch = current_pose.pitch;
  double roll = current_pose.roll;

  double cy = cos(yaw * 0.5);
  double sy = sin(yaw * 0.5);
  double cp = cos(pitch * 0.5);
  double sp = sin(pitch * 0.5);
  double cr = cos(roll * 0.5);
  double sr = sin(roll * 0.5);

  double w = cr * cp * cy + sr * sp * sy;
  double x = sr * cp * cy - cr * sp * sy;
  double y = cr * sp * cy + sr * cp * sy;
  double z = cr * cp * sy - sr * sp * cy;

  odom_to_pub.pose.pose.orientation.x = x;
	odom_to_pub.pose.pose.orientation.y = y;
	odom_to_pub.pose.pose.orientation.z = z;
	odom_to_pub.pose.pose.orientation.w = w;
	odom_to_pub.pose.pose.position.x = current_pose.x;
	odom_to_pub.pose.pose.position.y = current_pose.y;
	odom_to_pub.pose.pose.position.z = current_pose.z;

  current_odom_pub.publish(odom_to_pub);

  geometry_msgs::PoseStamped laserPose;
  laserPose.header = odom_to_pub.header;
  laserPose.header.frame_id = "/camera_init";
  laserPose.pose = odom_to_pub.pose.pose;

  ndtPath.header.stamp = current_scan_time;
  ndtPath.poses.push_back(laserPose);
  ndtPath.header.frame_id = "/camera_init";
  odom_path.publish(ndtPath);

  static int jjj = 0;
  jjj++;
  path_buffer.header = current_pose_msg.header;
  if (jjj % 5 == 0) {
    path_buffer.poses.push_back(current_pose_msg);
    path_viz_pub.publish(path_buffer);
  }
}
}
