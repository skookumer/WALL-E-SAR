#!/bin/bash
source /opt/ros/lyrical/setup.bash
source /workspaces/isaac_ros-dev/install/setup.bash
# No LD_LIBRARY_PATH export here: prepending the tegra dir broke Nav2 bringup.

J=/workspaces/isaac_ros-dev/WALL-E-SAR/jetson

# ip:=...  -> commander bind address (not passed to ros2 launch)
# everything else, including nav2:=true, goes to ros2 launch
IP='*'
NAV2=false
LAUNCH_ARGS=()
for a in "$@"; do
  case "$a" in
    ip:=*)   IP="${a#ip:=}" ;;
    nav2:=*) NAV2="${a#nav2:=}"; LAUNCH_ARGS+=("$a") ;;
    *)       LAUNCH_ARGS+=("$a") ;;
  esac
done

CMD_PID=""
cleanup() { [ -n "$CMD_PID" ] && kill "$CMD_PID" 2>/dev/null; }
trap cleanup EXIT INT TERM

# NO_COMMANDER=1 ./start.sh ...  skips the commander
if [ -z "$NO_COMMANDER" ]; then
  (
    # with nav2:=true, wait (up to ~2 min) for Nav2 to be active before starting the commander
    if [ "${NAV2,,}" = "true" ]; then
      for _ in $(seq 1 60); do
        ros2 lifecycle get /bt_navigator 2>/dev/null | grep -q 'active \[3\]' && break
        sleep 2
      done
    fi
    exec python3 -u "$J/commander.py" --ip "$IP"
  ) &
  CMD_PID=$!
fi

ros2 launch "$J/gemini335_full.launch.py" "${LAUNCH_ARGS[@]}"