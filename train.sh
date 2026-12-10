#!/bin/bash
# Run one group of experiments unattended: ./train.sh plain   (or diffeo, seeds)
# Restarts run.py after a crash (it resumes from last.pt), up to 20 times.
# Each group takes hours, so start it detached, with the Mac kept awake (charger in):
#   nohup caffeinate -ims ./train.sh plain > /dev/null 2>&1 &
cd "$(dirname "$0")"
mkdir -p logs
for attempt in $(seq 1 20); do
    echo "$(date +%H:%M:%S) attempt $attempt" >> "logs/$1.log"
    python -u run.py "$1" >> "logs/$1.log" 2>&1 && exit 0
    echo "$(date +%H:%M:%S) run.py exited with an error, restarting in 30 s" >> "logs/$1.log"
    sleep 30
done
echo "$(date +%H:%M:%S) giving up after 20 attempts" >> "logs/$1.log"
