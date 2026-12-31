#!/usr/bin/env bash
# Build and run the fork's CPU router and memory-budget unit tests under
# AddressSanitizer + UndefinedBehaviorSanitizer ("asan") or ThreadSanitizer ("tsan").
set -euo pipefail

mode="${1:-asan}"
case "$mode" in
  asan)
    san_flags=(-fsanitize=address,undefined -fno-sanitize-recover=all)
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=1:halt_on_error=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"
    ;;
  tsan)
    san_flags=(-fsanitize=thread)
    export TSAN_OPTIONS="${TSAN_OPTIONS:-halt_on_error=1}"
    ;;
  *)
    echo "usage: $0 [asan|tsan]" >&2
    exit 2
    ;;
esac

cxx="${CXX:-g++}"
jobs="${JOBS:-$(nproc)}"
workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

common_srcs=(
  src/artifact/file_io.cpp
  src/artifact/formats.cpp
  src/artifact/layouts.cpp
  src/artifact/package.cpp
  src/artifact/reader.cpp
  src/artifact/schema.cpp
  src/core/dtype.cpp
  src/core/tensor.cpp
  src/core/weight_view.cpp
  src/models/dspine/config.cpp
  src/product/launch_config/launch_config.cpp
  src/runtime/engine/load_estimate.cpp
  src/runtime/engine/public_types.cpp
  src/serve/conversation_homes.cpp
  src/serve/model_catalog.cpp
  src/serve/model_registry.cpp
  src/serve/serve_options.cpp
  src/text/banned_scripts.cpp
  tests/host/router_sanitizer_shims.cpp
)

test_srcs=(
  tests/test_memory_budget.cpp
  tests/test_model_registry.cpp
  tests/host/test_host_kv_clamp.cpp
  tests/host/test_checkpoint_recovery_impact.cpp
)

all_srcs=("${common_srcs[@]}" "${test_srcs[@]}")

export cxx workdir
export SAN_FLAGS_STR="${san_flags[*]}"

echo "Compiling ${#all_srcs[@]} translation units with $cxx ($mode, $jobs jobs)..."
printf '%s\n' "${all_srcs[@]}" | xargs -P"$jobs" -I{} bash -c '
  set -euo pipefail
  src="$1"
  obj="${workdir}/$(printf "%s" "$src" | tr "/." "__").o"
  read -r -a flags <<< "$SAN_FLAGS_STR"
  "$cxx" -std=c++20 -O1 -g -fno-omit-frame-pointer "${flags[@]}" \
    -Isrc -Iinclude -Ithird_party -Ithird_party/nlohmann/include \
    -Ithird_party/cpp-httplib -Ithird_party/spdlog/include \
    -c "$src" -o "$obj"
' _ {}

common_objs=()
for src in "${common_srcs[@]}"; do
  common_objs+=("${workdir}/$(printf '%s' "$src" | tr '/.' '__').o")
done

link_and_run() {
  local name="$1"
  local test_src="$2"
  local test_obj="${workdir}/$(printf '%s' "$test_src" | tr '/.' '__').o"
  local bin="${workdir}/${name}"
  if [ "$3" = "standalone" ]; then
    "$cxx" "${san_flags[@]}" "$test_obj" -lpthread -o "$bin"
  else
    "$cxx" "${san_flags[@]}" "$test_obj" "${common_objs[@]}" -lzstd -lpthread -o "$bin"
  fi
  echo "Running ${name} (${mode})..."
  if [ "$mode" = "tsan" ] && command -v setarch >/dev/null 2>&1; then
    setarch "$(uname -m)" -R "$bin"
  else
    "$bin"
  fi
}

link_and_run test_host_kv_clamp tests/host/test_host_kv_clamp.cpp standalone
link_and_run test_checkpoint_recovery_impact tests/host/test_checkpoint_recovery_impact.cpp standalone
link_and_run test_memory_budget tests/test_memory_budget.cpp common
link_and_run test_model_registry tests/test_model_registry.cpp common

echo "All router sanitizer tests passed (${mode})."
