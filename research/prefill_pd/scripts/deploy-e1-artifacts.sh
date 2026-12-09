#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copy B0's existing build artifacts into a separate E1 checkout. Shell/Git file
# operations only: no Python, no build, and nothing in B0 is written.
set -euo pipefail
export GIT_OPTIONAL_LOCKS=0  # keep B0 strictly read-only

B0_REPO=${B0_REPO:-"$HOME/fyp/vllm-fyp"}
E1_REPO=${E1_REPO:-"$HOME/fyp/vllm-e1"}
PIN=b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0
BUILD_PATHS=(vllm csrc cmake rust requirements CMakeLists.txt setup.py pyproject.toml)
manifest="$E1_REPO/e1-artifacts.paths"
fail() { echo "deploy-e1-artifacts: $*" >&2; exit 1; }

[[ $(cd "$B0_REPO" && pwd -P) != $(cd "$E1_REPO" && pwd -P) ]] ||
  fail "B0_REPO and E1_REPO are the same directory"
[[ ! -e "$manifest" ]] || fail "$manifest exists; inspect the earlier run"
git -C "$B0_REPO" diff --quiet "$PIN" -- "${BUILD_PATHS[@]}" ||
  fail "B0 build inputs differ from $PIN"
git -C "$E1_REPO" diff --quiet "$PIN" -- csrc cmake rust requirements \
  CMakeLists.txt setup.py pyproject.toml ||
  fail "E1 build inputs differ from $PIN"
# E1 may differ from the pin only in these pure-Python files.
changed=$(git -C "$E1_REPO" diff --name-only "$PIN" -- vllm)
allowed=$'vllm/config/vllm.py\nvllm/envs.py\nvllm/model_executor/models/llama.py'
[[ "$changed" == "$allowed" ]] || fail "unexpected E1 vllm changes: $changed"

required=(
  vllm/cumem_allocator.abi3.so
  vllm/spinloop.abi3.so
  vllm/vllm_flash_attn/_vllm_fa3_C.abi3.so
  vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so
  vllm/fs_io_C.abi3.so
  vllm/_C_stable_libtorch.abi3.so
  vllm/_moe_C_stable_libtorch.abi3.so
)
for relative in "${required[@]}"; do
  [[ -f "$B0_REPO/$relative" ]] || fail "missing $B0_REPO/$relative"
done

# Only generated/untracked build artifacts; never replace E1 tracked source.
while IFS= read -r -d '' relative; do
  case "$relative" in
    */__pycache__/*|*.pyc) continue ;;
    *.so|*.so.*|vllm/_version.py|vllm/vllm_flash_attn/*|\
    vllm/third_party/triton_kernels/*|vllm/third_party/deep_gemm/*|\
    vllm/third_party/fmha_sm100/*|vllm/third_party/tml_fa4/*) ;;
    *) continue ;;
  esac
  if git -C "$E1_REPO" ls-files --error-unmatch "$relative" >/dev/null 2>&1; then
    fail "refusing to replace tracked file: $relative"
  fi
  [[ ! -e "$E1_REPO/$relative" && ! -L "$E1_REPO/$relative" ]] ||
    fail "refusing to overwrite $E1_REPO/$relative"
  mkdir -p "$(dirname "$E1_REPO/$relative")"
  cp -pL "$B0_REPO/$relative" "$E1_REPO/$relative"
  printf '%s\n' "$relative" >> "$manifest"
done < <(
  git -C "$B0_REPO" ls-files --others --exclude-standard -z -- vllm
  git -C "$B0_REPO" ls-files --others --ignored --exclude-standard -z -- vllm
)

for relative in "${required[@]}"; do
  [[ -f "$E1_REPO/$relative" ]] || fail "not copied: $relative"
  grep -qxF "$relative" "$manifest" || fail "not in manifest: $relative"
done
echo "Copied $(wc -l < "$manifest") artifacts; hashes and imports are verified in PBS."
