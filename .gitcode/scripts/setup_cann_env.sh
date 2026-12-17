#!/usr/bin/env bash
# Source this file so the build inherits LD_LIBRARY_PATH.

# On CPU runners, use the toolkit HAL library only when the driver is unavailable.
check_hal() {
  python -c 'import ctypes; ctypes.CDLL("libascend_hal.so")'
}

configure_hal() {
  local arch root dir candidate
  check_hal 2>/dev/null && return 0
  arch=$(uname -m)
  for root in "${ASCEND_HOME_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}" /usr/local/Ascend/ascend-toolkit/latest; do
    [ -n "$root" ] || continue
    for dir in \
      "$root/$arch-linux/devlib/linux/$arch" \
      "$root/$arch-linux/devlib" \
      "$root/runtime/lib64/stub" \
      "$root/lib64/stub" \
      "$root/$arch-linux/lib64/stub"; do
      [ -f "$dir/libascend_hal.so" ] || continue
      candidate="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$dir"
      if LD_LIBRARY_PATH="$candidate" check_hal; then
        export LD_LIBRARY_PATH="$candidate"
        echo "Using CANN HAL library from $dir"
        return 0
      fi
    done
  done
  echo "HAL unavailable. Continuing with the original library path."
}

configure_hal
