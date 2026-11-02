import os
import launch
from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetParametersFromFile

WS = os.environ.get('ISAAC_ROS_WS', '/workspaces/isaac_ros-dev')


def static_tf(parent, child):
    return Node(
        package='tf2_ros', executable='static_transform_publisher',
        arguments=['--x', '0', '--y', '0', '--z', '0',
                   '--roll', '0', '--pitch', '0', '--yaw', '0',
                   '--frame-id', parent, '--child-frame-id', child])


def generate_launch_description():
    params = os.path.join(WS, 'config', 'nav2_gemini.yaml')
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('nav2_bringup'),
            'launch', 'navigation_launch.py')),
        launch_arguments={
            'params_file': params,
            'container_name': 'nvblox_container',
            'use_composition': 'False',
            'use_sim_time': 'False',
        }.items())
    return launch.LaunchDescription([
        SetParametersFromFile(params),
        static_tf('camera_link', 'base_link'),
        static_tf('map', 'odom'),
        nav2,
    ])
