#!/usr/bin/env bash
set -e
ulimit -Sn 65535

N_ENVS=3
ROS_BASE=1
GAZ_BASE=1
SLEEP_BETWEEN=1   # important: stability > ego

echo "Killing old Gazebo / ROS2 processes..."
pkill -9 -x gzserver || true
pkill -9 -x gzclient || true
pkill -9 -f gazebo || true
pkill -9 -f "ros2 launch ugv_gazebo bringup.launch.py" || true
sleep 2

echo "Launching $N_ENVS isolated Gazebo environments..."

for i in $(seq 0 $((N_ENVS-1))); do
  export ROS_DOMAIN_ID=$((ROS_BASE + i))
  export GAZEBO_MASTER_URI="http://127.0.0.1:$((GAZ_BASE + i))"

  echo "▶ env $i | ROS_DOMAIN_ID=$ROS_DOMAIN_ID | GZ_PORT=$((GAZ_BASE+i))"

  ros2 launch ugv_gazebo bringup.launch.py gui:=true \
    headless:=true \
    use_sim_time:=true \
    world:=empty.world &

  sleep $SLEEP_BETWEEN
done

echo "✅ All $N_ENVS Gazebo instances launched"
echo "ROS_DOMAIN_ID: $ROS_BASE..$((ROS_BASE+N_ENVS-1))"
echo "GAZEBO ports:  $GAZ_BASE..$((GAZ_BASE+N_ENVS-1))"

wait





#export ROS_DOMAIN_ID=2
#export GAZEBO_MASTER_URI=http://127.0.0.1:2
#export ROBOT_NS=""