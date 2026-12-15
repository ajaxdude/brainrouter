#!/bin/bash
# usage: bake.sh <gguf> <alias> ; runs llama-bench and 4 review prompts on :8751
M=$1; A=$2; B=~/ai/ik_llama.cpp/build/bin; OUT=/tmp/bake-$A; mkdir -p $OUT
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable ${avail} GiB" > $OUT/summary
$B/llama-bench -m $M -t 16 -p 512 -n 128 -r 2 > $OUT/bench.txt 2>&1
t0=$(date +%s.%N)
$B/llama-server -m $M --alias $A --host 127.0.0.1 --port 8751 -t 16 -c 32768 --parallel 1 --jinja > $OUT/server.log 2>&1 &
SP=$!
until curl -sf http://127.0.0.1:8751/health >/dev/null; do sleep 0.5; kill -0 $SP || { echo dead >> $OUT/summary; exit 1; }; done
t1=$(date +%s.%N); echo "load_s $(echo "$t1-$t0"|bc)" >> $OUT/summary
for i in 1 2 3 4; do
  jq -n --rawfile p ~/cpugw/prompts/p$i.txt '{model:"x",messages:[{role:"user",content:$p}],max_tokens:4096,temperature:0.2}' > $OUT/req$i.json
  s=$(date +%s.%N)
  curl -s http://127.0.0.1:8751/v1/chat/completions -H content-type:application/json -d @$OUT/req$i.json > $OUT/resp$i.json
  e=$(date +%s.%N)
  echo "p$i secs $(echo "$e-$s"|bc) $(jq -c '.usage,.timings|{prompt_n,predicted_n,predicted_per_second,prompt_per_second}?' $OUT/resp$i.json 2>/dev/null | tr '\n' ' ')" >> $OUT/summary
  [ $i = 1 ] && echo "cold_first_request_total_s $(echo "$e-$t0"|bc)" >> $OUT/summary
done
echo "VmHWM $(grep VmHWM /proc/$SP/status)" >> $OUT/summary
echo "minAvail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB" >> $OUT/summary
kill $SP; wait $SP 2>/dev/null; echo finished >> $OUT/summary
