source /home/droid/anaconda3/etc/profile.d/conda.sh
conda activate polymetis-local
sudo pkill -9 run_server
sudo pkill -9 franka_panda_cl
# wait for port 50051 to be released before relaunching
for _ in $(seq 20); do ss -ltn 'sport = :50051' 2>/dev/null | grep -q :50051 || break; sleep 0.5; done
launch_robot.py robot_client=franka_hardware
