#!/usr/bin/env bash
set -e
ulimit -Sn 65535

N_ENVS=1   # gan_v1 uses ONE Gazebo on domain/port 2
ROS_BASE=2
GAZ_BASE=2
SLEEP_BETWEEN=1   # important: stability > ego

echo "Killing old Gazebo / ROS2 processes of domain $ROS_BASE only (your other project is left alone)..."
# Only processes started with GAZEBO_MASTER_URI=...:$GAZ_BASE are killed, never every gzserver.
for pid in $(pgrep -f "gzserver|gzclient|gazebo|ros2 launch ugv_gazebo" || true); do
  if tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -qx "GAZEBO_MASTER_URI=http://127.0.0.1:$GAZ_BASE"; then
    kill -9 "$pid" 2>/dev/null || true
  fi
done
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

# Every gan_v1 script sets: ROS_DOMAIN_ID=2, GAZEBO_MASTER_URI=http://127.0.0.1:2
