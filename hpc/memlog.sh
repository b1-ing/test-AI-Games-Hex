# Source from a job script: logs total RSS of this job's processes to $1 every 60 s, in the background.
memlog() { while true; do
  echo "$(date '+%F %T') rss_total_GB=$(ps -u $USER -o rss=,cmd= | grep -E 'python|multiprocessing' | grep -v grep | awk '{s+=$1} END{printf "%.2f", s/1048576}') nproc=$(pgrep -u $USER -c python)" >> "$1"
  sleep 60; done & }
