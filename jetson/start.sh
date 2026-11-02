#!/bin/bash
source /opt/ros/lyrical/setup.bash
source /workspaces/isaac_ros-dev/install/setup.bash
exec ros2 launch /workspaces/isaac_ros-dev/launch/gemini335_full.launch.py "$@"
