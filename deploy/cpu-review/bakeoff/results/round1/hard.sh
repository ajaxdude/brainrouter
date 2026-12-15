#!/bin/bash
M=$1; A=$2; OUT=/tmp/bake-$A; B=~/ai/ik_llama.cpp/build/bin
$B/llama-server -m $M --alias $A --host 127.0.0.1 --port 8751 -t 16 -c 32768 --parallel 1 --jinja > $OUT/server-h.log 2>&1 &
SP=$!
until curl -sf http://127.0.0.1:8751/health >/dev/null; do sleep 0.5; kill -0 $SP || exit 1; done
for i in 1 2; do
  jq -n --rawfile p ~/cpugw/prompts/h$i.txt '{model:"x",messages:[{role:"user",content:$p}],max_tokens:8192,temperature:0.2}' > $OUT/hreq$i.json
  s=$(date +%s.%N); curl -s http://127.0.0.1:8751/v1/chat/completions -H content-type:application/json -d @$OUT/hreq$i.json > $OUT/hresp$i.json; e=$(date +%s.%N)
  echo "h$i secs $(echo "$e-$s"|bc)" >> $OUT/summary
done
kill $SP; wait $SP 2>/dev/null
