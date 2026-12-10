#!/usr/bin/env bash
# tools/release.sh VERSION : build release VERSION (e.g. 0.1.1) on the Linux build box and print the publish
# commands. Publishes nothing. Steps (INFO.md "Releases" has the checklist around it):
#   1. checks: clean tree, kernel/Cargo.toml and release/NOTES.md name VERSION, the blocks tools/spec_gen.py writes
#      from the specs are current, tools/surfaces_check.sh passes
#   2. make beta into build/release-VERSION (both ISOs, the data disk; the manual-vector pass boots a VM, so it
#      runs under the shared VM lock ~/.ringzero-vm.lock)
#   3. renames to ringzero-VERSION-{4b-q4,2b-q8}.iso, xz -9 of the disk, SHA256SUMS, a Hugging Face upload folder
#      hf/ for the runtime repo (ISOs, sums, card, models/ with the shipped .asmbin files and their sums) and one
#      folder per model repo in hf-models/ (the card from release/hf-models/REPO/, the weights staged in
#      HF_MODELS/REPO: merged safetensors, config, tokenizer and lora/; docs/research/SEALED_TEST_012.md, T121)
#   4. prints gh / hf / collection / site commands to run after the checks (boot tests, upgrade test, tooleval),
#      also saved as OUT/PUBLISH.txt
# Env: WASM_DIR (reuse built WASI programs), LOCK (lock file), HF_MODELS (staged weights, default build/hf-models).
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:?usage: tools/release.sh VERSION}
die() { echo "release: $*" >&2; exit 1; }

grep -q "^version = \"$V\"" kernel/Cargo.toml || die "kernel/Cargo.toml version is not $V"
head -1 release/NOTES.md | grep -qF "ringzero $V " || die "release/NOTES.md does not start with 'ringzero $V'"
git diff --quiet HEAD -- . ':!.mycelium' || die "uncommitted changes (commit first: the build epoch is the commit time)"
python3 tools/spec_gen.py --check || die "generated blocks differ from openspec/specs: run tools/spec_gen.py and commit"
tools/surfaces_check.sh >/dev/null || die "tools/surfaces_check.sh failed"
HFM=$(realpath "${HF_MODELS:-build/hf-models}")
REPOS=$(cd release/hf-models && ls -d */ | tr -d / | sort -r)   # 4B, 2B, judge: the collection order
for r in $REPOS; do ls "$HFM/$r"/*.safetensors "$HFM/$r/lora/adapter_model.safetensors" >/dev/null 2>&1 \
  || die "no staged weights in $HFM/$r (merged *.safetensors and lora/)"; done
ASM="models/systemist-4b-q4_0mlp-v4.asmbin models/systemist-2b-q8_0-v3.asmbin models/decider-0.8b-judge-q8_0-v3.asmbin
     models/qwen3-embed-0.6b-q8_0-v3.asmbin"
# The 4B file name says v4 but the shipped file is v3 format; an older real v4 export boots to model_init -6.
SHA4B=00353d93802be07b402e23cc7383cd62f82044098983fea8e90924c2af2084c1
[ "$(sha256sum < models/systemist-4b-q4_0mlp-v4.asmbin | cut -d' ' -f1)" = "$SHA4B" ] \
  || die "models/systemist-4b-q4_0mlp-v4.asmbin is not the shipped 4B (sha256 $SHA4B)"

OUT=build/release-$V
rm -rf "$OUT"
flock "${LOCK:-$HOME/.ringzero-vm.lock}" make beta BETA="$OUT"
cd "$OUT"
mv ringzero-beta-4b-q4.iso "ringzero-$V-4b-q4.iso"
mv ringzero-beta-2b-q8.iso "ringzero-$V-2b-q8.iso"
xz -9 -T1 -k -c disk.img > "ringzero-$V-disk.img.xz"
sha256sum "ringzero-$V-4b-q4.iso" "ringzero-$V-2b-q8.iso" "ringzero-$V-disk.img.xz" > SHA256SUMS
mkdir hf
for f in ../../release/hf/*; do ln -s "../$f" hf/; done
for f in "ringzero-$V-4b-q4.iso" "ringzero-$V-2b-q8.iso" SHA256SUMS; do ln -s "../$f" hf/; done
mkdir hf/models
for f in $ASM; do ln -s "$(realpath "../../$f")" hf/models/; done
(cd hf/models && sha256sum *.asmbin > SHA256SUMS)
for r in $REPOS; do
  mkdir -p "hf-models/$r"
  cp -rs "$HFM/$r/." "hf-models/$r/"     # the tree as symlinks to the staged files (lora/ is a real directory)
  for f in ../../release/hf-models/$r/*; do ln -sf "$(realpath "$f")" "hf-models/$r/"; done
done
cd - >/dev/null
ls -l "$OUT"; cat "$OUT/SHA256SUMS" "$OUT/hf/models/SHA256SUMS"; du -shL "$OUT"/hf-models/*

cat <<EOF | tee "$OUT/PUBLISH.txt"

release: $OUT ready for $V ($(git rev-parse --short HEAD)). Before publishing: INFO.md "Releases" checks.
Publish (from this checkout, after review):

  git tag v$V && git push origin HEAD:main v$V     # this commit becomes main (fast-forward only)
  gh release create v$V --latest --title "ringzero $V $(sed -n '1s/.*"\(.*\)".*/\1/p' release/NOTES.md) (beta)" \\
    --notes-file release/NOTES.md $OUT/ringzero-$V-disk.img.xz $OUT/SHA256SUMS
  hf upload Pleistocene/ringzero $OUT/hf . --repo-type model --commit-message "ringzero $V"
$(for r in $REPOS; do echo "  hf upload Pleistocene/$r $OUT/hf-models/$r . --repo-type model --commit-message \"ringzero $V\""; done)
  C=\$(hf collections create ringzero --namespace Pleistocene --exists-ok -q \\
    --description "ringzero: an x86-64 OS with its language model in ring 0. Images, engine files, fine-tuned models.")
  hf collections add-item \$C Pleistocene/ringzero model --exists-ok --note "Bootable ISOs and the engine's .asmbin files"
$(for r in $REPOS; do echo "  hf collections add-item \$C Pleistocene/$r model --exists-ok"; done)
  tools/publish_site.sh
  tools/publish_wiki.sh
EOF
