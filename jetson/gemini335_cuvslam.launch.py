import os
from ament_index_python.packages import get_package_share_directory
import launch
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    orbbec_launch = os.path.join(
        get_package_share_directory('orbbec_camera'),
        'launch', 'gemini_330_series.launch.py')

    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(orbbec_launch),
        launch_arguments={
            'enable_left_ir': 'true',
            'enable_right_ir': 'true',
            'enable_laser': 'false',
            'enable_color': 'false',
            'enable_depth': 'true',
            'enable_point_cloud': 'true',
        }.items())

    slam_node = ComposableNode(
        name='visual_slam_node',
        package='isaac_ros_cuvslam',
        plugin='nvidia::isaac_ros::visual_slam::VisualSlamNode',
        parameters=[{
            'num_cameras': 2,
            'rectified_images': True,
            'enable_image_denoising': False,
            'enable_localization_n_mapping': False,
            'base_frame': 'camera_link',
            'odom_frame': 'odom',
            'image_qos': 'SENSOR_DATA',
            'image_jitter_threshold_ms': 120.0,
        }],
        remappings=[
            ('visual_slam/image_0', '/camera/left_ir/image_raw'),
            ('visual_slam/camera_info_0', '/camera/left_ir/camera_info'),
            ('visual_slam/image_1', '/camera/right_ir/image_raw'),
            ('visual_slam/camera_info_1', '/camera/right_ir/camera_info'),
        ])

    container = ComposableNodeContainer(
        name='visual_slam_launch_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container',
        composable_node_descriptions=[slam_node],
        output='screen')

    return launch.LaunchDescription([camera, container])
