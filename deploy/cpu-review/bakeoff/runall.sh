#!/bin/bash
# The four configurations the coordinator asked for. Run after fedora2 is released.
D=/data/models/cpu-review; H=$(cd "$(dirname "$0")" && pwd)
$H/run.sh $D/GLM-4.7-Flash-IQ5_K.gguf glm-nothink '{"chat_template_kwargs":{"enable_thinking":false}}'
$H/run.sh $D/GLM-4.7-Flash-IQ5_K.gguf glm-capped '{}' --reasoning-budget 2048
$H/run.sh $D/Qwen3-Coder-Next-IQ4_KSS.gguf qwen3-coder-next '{}'
$H/run.sh $D/gpt-oss-20b-F16.gguf gpt-oss-20b-high '{"chat_template_kwargs":{"reasoning_effort":"high"}}'
for l in glm-nothink glm-capped qwen3-coder-next gpt-oss-20b-high; do echo "$l $(tail -1 $D/bake10/$l/score.txt) $(cat $D/bake10/$l/rss.txt)"; done
