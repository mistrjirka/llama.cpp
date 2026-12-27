#!/usr/bin/env bash
# Powered by Neutrino, Fermion Research.
# Run this on a CPU host with enough RAM for two decoded copies of the backbone.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
if [[ $# != 1 || -z $1 ]]; then
    echo "Usage: $0 MODEL_DIRECTORY" >&2
    exit 2
fi
mkdir -p -- "$1"
dest=$(cd -- "$1" && pwd)
cd "$dest"
weights=neutrino-2-server.weights
meta=neutrino2-compact.meta.gguf
pack=native-numeric-data.pack
model=https://huggingface.co/FermionResearch/Neutrino-2/resolve
rev=1c3d929300a9c4629a469b33ca6c247f81939990
# Match the chat template used by the 0.3.29 reference.
template_rev=8b242b071c7ff77d34a57c42deb4450d36ce7c27
echo "Model terms: $model/$rev/LICENSE.md"
fetch() {
    local url=$1 file=$2 digest=$3
    if [[ ! -e $file ]]; then
        curl --fail --location --retry 3 --continue-at - --output "$file.part" "$url"
        printf '%s  %s\n' "$digest" "$file.part" | sha256sum -c -
        mv -n -- "$file.part" "$file"
    fi
    printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
}

fetch "$model/$rev/LICENSE.md" LICENSE.md 4262eb40b8a9ffd4d1fd6eb8eb60d029e65e7e130e3f2b60986e942373932537
fetch "$model/$rev/NOTICE" NOTICE d22bfee11cb6a945aec719c6ef8949c63fb5830d69576d76a960c309527f902a
fetch "$model/$rev/LICENSE-APACHE-2.0.txt" LICENSE-APACHE-2.0.txt cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30
fetch "$model/$rev/$weights" "$weights" "$(awk -v file="$weights" '$2 == file { print $1 }' "$here/SHA256SUMS")"
if [[ -f $meta && -f $pack ]]; then
    exec sha256sum -c "$here/SHA256SUMS"
fi
work=$(mktemp -d "$dest/.prepare.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
ln -s "$dest/$weights" .
mkdir metadata
fetch "$model/$rev/tokenizer.json" metadata/neutrino-tokenizer.json 7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
fetch "$model/$template_rev/chat_template.jinja" metadata/neutrino-chat_template.jinja e0246c3b9a0cc37fc74a1f00fbd80179010692700c8bb5c514bc8f9466b00c23

"${CXX:-g++}" -O3 -fopenmp -fno-fast-math -ffp-contract=off -fPIC -shared \
    "$root/src/neutrino-native/wire_decode.cpp" -o libwire_decode.so
export PYTHONPATH="$root/gguf-py" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12
unset PYTHONOPTIMIZE
for step in export_gguf export_model_coefficients export_rounding_reference pack_numeric_sidecars; do
    echo "Running $step"
    python -B "$here/prepare/$step.py"
done
sha256sum -c "$here/SHA256SUMS"
mv -n -- "$meta" "$pack" "$dest/"
cd "$dest"
sha256sum -c "$here/SHA256SUMS"
