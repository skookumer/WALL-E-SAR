import os
import launch
from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetParametersFromFile

WS = os.environ.get('ISAAC_ROS_WS', '/workspaces/isaac_ros-dev')
CAM_FWD = 0.0   # m: camera ahead of the rear axle centre, measure then set
CAM_UP = 0.0    # m: camera above base_link, measure then set

def static_tf(parent, child, x=0.0, y=0.0, z=0.0, yaw=0.0):
    return Node(
        package='tf2_ros', executable='static_transform_publisher',
        arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                   '--roll', '0', '--pitch', '0', '--yaw', str(yaw),
                   '--frame-id', parent, '--child-frame-id', child])

# x,y,z is where the CHILD sits in the parent frame. If the camera is CAM_FWD
# metres ahead of the rear axle centre and CAM_UP metres above it:
static_tf('camera_link', 'base_link', x=-CAM_FWD, z=-CAM_UP),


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
