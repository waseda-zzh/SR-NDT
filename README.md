<h1 align="center">SR-NDT</h1>

<p align="center">
  <b>A Semantic Ring-based Normal Distribution Transformation for LiDAR Localization and Mapping</b><br>
  Zhihe Zhang, Yichi Zhang, Rui Zhao, Tatsuya Mori<br>
  IEEE Transactions on Instrumentation and Measurement, 2026
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TIM.2026.3764624"><img src="https://img.shields.io/badge/Paper-IEEE%20TIM-00629B" alt="Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <img src="assets/demo_kitti07.gif" width="85%" alt="SR-NDT building a map of KITTI sequence 07 in RViz">
</p>
<p align="center">
  <sub>Odometry and mapping on KITTI sequence 07. Points are colored by semantic class. </sub>
</p>

## Overview

SR-NDT is a LiDAR registration method based on the Normal Distribution Transformation (NDT). It replaces the uniform cubic voxels of NDT with ring-structured voxels that follow the scanning pattern of a mechanical LiDAR. It also uses the semantic label of each point in two places: to remove dynamic points before registration, and to add a semantic term to the registration objective. The system runs on ROS and was developed on Autoware.AI 1.14.0.

<p align="center">
  <img src="assets/rosnode.png" width="100%" alt="System overview of SR-NDT">
</p>

## Scope of this repository

This repository contains the LiDAR odometry node: the ring-structured voxelization, the dynamic object filter, and the registration with the joint objective. The code is organized in three catkin packages:

| Package | Path | Content |
| --- | --- | --- |
| `lidar_localizer` | `lidar_localizer/` | The ROS node: pre-processing, regional map, input and output |
| `ndt_cpu` | `lidar_localizer_utils/ndt_cpu/` | The registration library: ring-structured voxelization, dynamic object filter, joint objective, optimizer |
| `lidar_localizer_msg` | `lidar_localizer_utils/ros_msg/` | The service definition for saving the map |

Two parts of the full system in the paper rely on existing methods and are not included:

- Semantic segmentation. The paper uses [SalsaNext](https://github.com/TiagoCortinhal/SalsaNext), with a model matched to each dataset. SR-NDT needs one semantic label for each input point.
- Loop closure. The paper uses [Scan Context](https://github.com/gisbi-kim/scancontext) for loop detection.

The node exchanges data with these two parts through ROS topics. It reads one labeled scan per frame and publishes the estimated pose:

| | Topic (default) | Type | Content |
| --- | --- | --- | --- |
| Input | `/semantic_result` | `sensor_msgs/PointCloud2` | Scan in the sensor frame, with the semantic label of each point in the `intensity` field, see [Data](#data) |
| Output | `/ndt_odom` | `nav_msgs/Odometry` | Estimated pose, one message per scan |
| Output | `/ndt_scan` | `sensor_msgs/PointCloud2` | The scan in the sensor frame, for a loop closure back end |

## Requirements

The odometry node in this repository runs on the CPU. Semantic segmentation runs in a separate node and needs a GPU. For its requirements, please refer to the paper of the segmentation method you use.

The odometry node was built and tested with:

| Component | Version |
| --- | --- |
| OS | Ubuntu 20.04 |
| ROS | Noetic |
| Compiler | GCC 7.5 and GCC 9.4 |
| CMake | 3.16 and 3.22 |
| PCL | 1.10 |
| Eigen | 3.3.7 |
| glog | 0.5.0, built from source |
| gflags | 2.2.2 |
| OpenMP | shipped with GCC |

## Data

The experiments in the paper use the following datasets. They are not redistributed here. Please download them from the official pages and follow their licenses.

- [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), with the labels of [SemanticKITTI](https://semantic-kitti.org/)
- [SemanticPOSS](https://www.poss.pku.edu.cn/semanticposs.html)
- [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D)

The node does not read dataset files. It expects each scan as a `sensor_msgs/PointCloud2` message in the sensor frame, with the fields `x`, `y`, `z`, and `intensity`, all `FLOAT32`. The `intensity` field carries the semantic class of the point:

```
intensity = label * 65535 / 20        label in 0 ... 19
```

The labels are the 20 training classes of SemanticKITTI, that is, the class indices after the `learning_map` of the SemanticKITTI API and not the raw label IDs. Labels of other datasets have to be mapped to these classes first.

| Label | Class | Label | Class | Label | Class | Label | Class |
| ---: | --- | ---: | --- | ---: | --- | ---: | --- |
| 0 | unlabeled | 5 | other-vehicle | 10 | parking | 15 | vegetation |
| 1 | car | 6 | person | 11 | sidewalk | 16 | trunk |
| 2 | bicycle | 7 | bicyclist | 12 | other-ground | 17 | terrain |
| 3 | motorcycle | 8 | motorcyclist | 13 | building | 18 | pole |
| 4 | truck | 9 | road | 14 | fence | 19 | traffic-sign |

Two groups of classes have a fixed role in the code. Classes 1 to 8 are the movable classes tested by the dynamic object filter. Classes 9, 10, 11, 12, and 17 are the ground classes that define the semantic boundary voxels.

The labels can come from a segmentation network that runs online, from predictions computed offline, or from ground-truth annotations. With `use_semantic: false` the node runs without labels and ignores the `intensity` field.

## Parameters

The parameters are read from a YAML file when the node starts. The main ones, with the values of the default file `lidar_localizer/config/ndt_mapping.yaml`:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `circular_leaf_size_radical` | `2.0` | Size of a radial bin in meters |
| `circular_leaf_size_theta` | `18` | Number of angular sectors per revolution |
| `circular_leaf_size_height` | `1.0` | Size of a height bin in meters |
| `circular_theta_subdiv_radius` | `30.0` | Rings beyond this radius in meters use more sectors |
| `circular_theta_subdiv_mult` | `2` | Factor applied to the number of sectors of these rings |
| `semantic_weight` | `0.2` | Weight of the semantic term relative to the geometric term |
| `boundary_semantic_only` | `true` | Evaluate the semantic term only on voxels at a boundary between ground and non-ground classes |
| `dynamic_map_size` | `10` | Window length of the regional map in scans |
| `dynamic_filter_mode` | `2` | `2` enables the dynamic object filter of the paper, `0` disables it |
| `dyn_point_tau` | `0.05` | A point with a movable label is a removal candidate when movable classes hold less than this share of the points of its map voxel |
| `dyn_cluster_min` | `5` | Candidates are removed only in connected groups of at least this number of points |
| `min_scan_range`, `max_scan_range` | `5.0`, `50.0` | Horizontal range in meters that is kept from each scan |
| `use_semantic` | `true` | `false` gives a purely geometric registration on the ring-structured voxels |

The folder `config/` holds one parameter file for each KITTI odometry sequence, `00.yaml` to `10.yaml`.

## Citation

```bibtex
@article{zhang2026srndt,
  author  = {Zhang, Zhihe and Zhang, Yichi and Zhao, Rui and Mori, Tatsuya},
  title   = {{SR-NDT}: A Semantic Ring-based Normal Distribution Transformation for {LiDAR} Localization and Mapping},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  year    = {2026},
  doi     = {10.1109/TIM.2026.3764624},
  note    = {Early Access}
}
```
