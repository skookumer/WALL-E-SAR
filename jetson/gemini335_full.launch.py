import os
import launch
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

WS = os.environ.get('ISAAC_ROS_WS', '/workspaces/isaac_ros-dev')


def inc(name, condition=None):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(WS, 'launch', name)),
        condition=condition)


def generate_launch_description():
    return launch.LaunchDescription([
        DeclareLaunchArgument('nvblox', default_value='true'),
        DeclareLaunchArgument('nav2', default_value='false'),
        inc('gemini335_cuvslam.launch.py'),
        TimerAction(period=8.0, actions=[
            inc('gemini335_nvblox.launch.py',
                IfCondition(LaunchConfiguration('nvblox')))]),
        TimerAction(period=20.0, actions=[
            inc('gemini335_nav2.launch.py',
                IfCondition(LaunchConfiguration('nav2')))]),
    ])
