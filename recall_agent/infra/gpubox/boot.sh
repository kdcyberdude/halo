#!/usr/bin/env bash
# Run at boot (crontab: @reboot bash /alex/halo/gpubox/boot.sh). The box loses power now and then; this brings the
# model servers and the job queue back so queued work continues without anyone logging in.
sleep 60  # let docker and the GPUs settle
echo "=== boot $(date -u +%FT%TZ)" >> /alex/halo/q/logs/boot.log
pgrep -f "[g]pulog.sh" >/dev/null || setsid nohup /alex/halo/gpubox/gpulog.sh >/dev/null 2>&1 < /dev/null &
python3 /alex/halo/gpubox/gq.py boot >> /alex/halo/q/logs/boot.log 2>&1
