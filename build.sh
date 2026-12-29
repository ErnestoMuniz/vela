#!/bin/sh
# Compile the shaders and the Blood program into build/.
set -e
cd "$(dirname "$0")"
mkdir -p build/spv build/assets
for f in shaders/*.comp; do
    name=$(basename "$f" .comp)
    case "$name" in
        sol_sage2_int8_rdna2) name=sol_sage2_int8 ;;
        sol_sage_attn_rdna2) name=sol_sage_attn ;;
    esac
    [ "build/spv/$name.spv" -nt "$f" ] || glslangValidator --target-env vulkan1.3 -V "$f" -o "build/spv/$name.spv" >/dev/null
done
cp -u assets/qwen2_merges.txt build/assets/qwen2_merges.txt
blood build vela.main --release -o build/vela
