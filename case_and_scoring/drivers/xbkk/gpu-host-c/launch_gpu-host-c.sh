#!/bin/bash
# X-BKK on GPU host C (lock A35): two streams sharing queue_x.txt under the ~/GPU_SLOTS protocol (MAX_SLOTS 2, cores 112-127).
# Launch ONLY after the X-BKK declaration is sealed in the lock:  bash launch_gpu-host-c.sh
P=$HOME/lab_research/projects/claude_xbkk_20261109
cd $P && for k in 1 2; do nohup bash run_queue_x.sh gpu-host-c $k > $P/logs/stream$k.log 2>&1 & sleep 90; done
