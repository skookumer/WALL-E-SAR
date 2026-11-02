import os
from ament_index_python.packages import get_package_share_directory
import launch
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    share = get_package_share_directory('nvblox_examples_bringup')
    base_config = os.path.join(share, 'config', 'nvblox', 'nvblox_base.yaml')

    nvblox_node = ComposableNode(
        name='nvblox_node',
        package='nvblox_ros',
        plugin='nvblox::NvbloxNode',
        remappings=[
            ('camera_0/depth/image', '/camera/depth/image_raw'),
            ('camera_0/depth/camera_info', '/camera/depth/camera_info'),
            ('camera_0/color/image', '/camera/color/image_raw'),
            ('camera_0/color/camera_info', '/camera/color/camera_info'),
        ],
        parameters=[
            base_config,
            {'num_cameras': 1, 'use_lidar': False},
            {'use_color': False, 'voxel_size': 0.10, 'integrate_depth_rate_hz': 15.0, 'map_clearing_frame_id': 'camera_link', 'pose_frame': 'camera_link', 'ground_plane_visualization_attachment_frame_id': 'camera_link', 'esdf_slice_bounds_visualization_attachment_frame_id': 'camera_link', 'workspace_height_bounds_visualization_attachment_frame_id': 'camera_link'},
        ])

    container = ComposableNodeContainer(
        name='nvblox_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[nvblox_node],
        output='screen')

    return launch.LaunchDescription([container])
