#!/bin/bash
source /opt/ros/lyrical/setup.bash
source /workspaces/isaac_ros-dev/install/setup.bash
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/tegra:$LD_LIBRARY_PATH

J=/workspaces/isaac_ros-dev/WALL-E-SAR/jetson
IP='*'
LAUNCH_ARGS=()
for a in "$@"; do
  case "$a" in
    ip:=*) IP="${a#ip:=}" ;;
    *)     LAUNCH_ARGS+=("$a") ;;
  esac
done

CMD_PID=""
cleanup() { [ -n "$CMD_PID" ] && kill "$CMD_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

python3 "$J/commander.py" --ip "$IP" &
CMD_PID=$!
sleep 3
kill -0 "$CMD_PID" 2>/dev/null || echo "WARNING: commander.py exited early, see its output above"

ros2 launch "$J/gemini335_full.launch.py" "${LAUNCH_ARGS[@]}"
