#!/usr/bin/env bash
set -euo pipefail

resolve_script_dir() {
  local p="$1" d t
  while [ -L "$p" ]; do
    d="$(cd -P "$(dirname "$p")" && pwd)"
    t="$(readlink "$p")"
    case "$t" in
      /*) p="$t" ;;
      *) p="$d/$t" ;;
    esac
  done
  cd -P "$(dirname "$p")" && pwd
}

SCRIPT_DIR="$(resolve_script_dir "${BASH_SOURCE[0]}")"
SRC_SO="$SCRIPT_DIR/driver_slimevr.so"
SHA_FILE="$SCRIPT_DIR/driver_slimevr.so.sha256"
MARKER_FILE="$SCRIPT_DIR/installed_driver_path.txt"

NO_PROMPT=0
EXPLICIT_ARG=""
for arg in "$@"; do
  case "$arg" in
    --no-prompt) NO_PROMPT=1 ;;
    *)
      if [ -z "$EXPLICIT_ARG" ]; then
        EXPLICIT_ARG="$arg"
      fi
      ;;
  esac
done

fail() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

is_valid_sha256() {
  local h="$1"
  [ "${#h}" -eq 64 ] || return 1
  case "$h" in
    *[!0-9a-f]*) return 1 ;;
  esac
  return 0
}

compute_sha256() {
  local f="$1"
  local h=""
  [ -f "$f" ] || return 1
  if command -v sha256sum >/dev/null 2>&1; then
    h="$(sha256sum -- "$f" | awk '{print tolower($1)}')" || return 1
  elif command -v shasum >/dev/null 2>&1; then
    h="$(shasum -a 256 -- "$f" | awk '{print tolower($1)}')" || return 1
  else
    return 1
  fi
  is_valid_sha256 "$h" || return 1
  printf '%s\n' "$h"
}

resolve_driver_dir() {
  local raw="$1"
  local fname="$2"
  raw="${raw%/}"
  [ -n "$raw" ] || return 1
  if [ -f "$raw" ] && [ "$(basename -- "$raw")" = "$fname" ]; then
    dirname -- "$raw"
    return 0
  fi
  local sub cand
  for sub in "" "bin/linux64" "drivers/slimevr/bin/linux64" "slimevr/bin/linux64" "driver/slimevr/bin/linux64"; do
    if [ -z "$sub" ]; then
      cand="$raw"
    else
      cand="$raw/$sub"
    fi
    if [ -f "$cand/$fname" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

extract_vrpath_dirs() {
  local vpath="$1"
  [ -f "$vpath" ] || return 0
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$vpath" <<'PY' 2>/dev/null || true
import json, sys
try:
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        data = json.load(f)
    for key in ("external_drivers", "runtime"):
        vals = data.get(key) or []
        if isinstance(vals, list):
            for item in vals:
                if isinstance(item, str) and item.strip():
                    print(item.strip())
except Exception:
    pass
PY
  else
    awk '
      BEGIN { mode = 0 }
      {
        sub(/\r$/, "")
        rest = $0
        while (rest != "") {
          if (mode == 0) {
            if (match(rest, /"(external_drivers|runtime)"[[:space:]]*:/)) {
              rest = substr(rest, RSTART + RLENGTH)
              mode = 1
            } else {
              break
            }
          } else if (mode == 1) {
            sub(/^[[:space:]]+/, "", rest)
            if (rest == "") break
            if (substr(rest, 1, 1) == "[") {
              rest = substr(rest, 2)
              mode = 2
            } else {
              mode = 0
            }
          } else {
            sub(/^[[:space:],]+/, "", rest)
            if (rest == "") break
            c = substr(rest, 1, 1)
            if (c == "]") {
              rest = substr(rest, 2)
              mode = 0
            } else if (c == "\"") {
              n = length(rest)
              val = ""
              esc = 0
              closed = 0
              for (i = 2; i <= n; i++) {
                ch = substr(rest, i, 1)
                if (esc) {
                  if (ch == "\\" || ch == "/" || ch == "\"") {
                    val = val ch
                  } else {
                    val = val "\\" ch
                  }
                  esc = 0
                } else if (ch == "\\") {
                  esc = 1
                } else if (ch == "\"") {
                  rest = substr(rest, i + 1)
                  closed = 1
                  break
                } else {
                  val = val ch
                }
              }
              if (closed) {
                if (val != "") print val
              } else {
                break
              }
            } else {
              rest = substr(rest, 2)
            }
          }
        }
      }
    ' "$vpath" 2>/dev/null || true
  fi
}

extract_vdf_paths() {
  local vdf="$1"
  [ -f "$vdf" ] || return 0
  awk '
    /"path"[[:space:]]+"/ {
      line = $0
      sub(/^.*"path"[[:space:]]+"/, "", line)
      sub(/".*$/, "", line)
      gsub(/\\\\/, "/", line)
      if (line != "") print line
    }
  ' "$vdf" 2>/dev/null || true
}

discover_target_dir() {
  local fname="$1"
  local hit=""

  local -a vrpaths=(
    "${XDG_CONFIG_HOME:-$HOME/.config}/openvr/openvrpaths.vrpath"
    "$HOME/.config/openvr/openvrpaths.vrpath"
    "$HOME/.var/app/com.valvesoftware.Steam/config/openvr/openvrpaths.vrpath"
  )
  local vp entry
  for vp in "${vrpaths[@]}"; do
    [ -f "$vp" ] || continue
    while IFS= read -r entry; do
      [ -n "$entry" ] || continue
      if hit="$(resolve_driver_dir "$entry" "$fname")"; then
        printf '%s\n' "$hit"
        return 0
      fi
    done < <(extract_vrpath_dirs "$vp")
  done

  local -a steam_roots=(
    "$HOME/.local/share/Steam"
    "$HOME/.steam/steam"
    "$HOME/.var/app/com.valvesoftware.Steam/.local/share/Steam"
  )
  local -a libs=()
  local sr vdf lb
  for sr in "${steam_roots[@]}"; do
    [ -d "$sr" ] || continue
    libs+=("$sr")
    vdf="$sr/steamapps/libraryfolders.vdf"
    if [ -f "$vdf" ]; then
      while IFS= read -r lb; do
        [ -n "$lb" ] && libs+=("$lb")
      done < <(extract_vdf_paths "$vdf")
    fi
  done

  local sd found_file
  for lb in "${libs[@]}"; do
    if hit="$(resolve_driver_dir "$lb/steamapps/common/SteamVR" "$fname")"; then
      printf '%s\n' "$hit"
      return 0
    fi
    sd="$lb/steamapps/common/SlimeVR"
    if [ -d "$sd" ]; then
      if hit="$(resolve_driver_dir "$sd" "$fname")"; then
        printf '%s\n' "$hit"
        return 0
      fi
      found_file="$(find "$sd" -maxdepth 4 -type f -name "$fname" 2>/dev/null | head -n 1 || true)"
      if [ -n "$found_file" ]; then
        dirname -- "$found_file"
        return 0
      fi
    fi
  done

  return 1
}

printf '=== SlimeVR SHARK Custom SteamVR Driver Installer (Linux) ===\n\n'

if command -v pgrep >/dev/null 2>&1 && pgrep -x vrserver >/dev/null 2>&1; then
  fail "vrserver is still running. Close SteamVR completely first, then run ./install_custom_driver.sh again."
fi

[ -f "$SRC_SO" ] || fail "Bundled custom driver not found: $SRC_SO"
[ -f "$SHA_FILE" ] || fail "Bundled checksum file not found: $SHA_FILE"

EXPECTED_HASH="$(tr -d '\r' < "$SHA_FILE" | awk 'NF {print tolower($1); exit}')"
is_valid_sha256 "$EXPECTED_HASH" || fail "Invalid SHA-256 checksum in $SHA_FILE"

SRC_HASH="$(compute_sha256 "$SRC_SO")" || fail "sha256sum / shasum is required to verify driver checksums."
if [ "$SRC_HASH" != "$EXPECTED_HASH" ]; then
  printf 'ERROR: Bundled driver_slimevr.so SHA-256 mismatch!\n' >&2
  printf '  Expected: %s\n' "$EXPECTED_HASH" >&2
  printf '  Actual  : %s\n' "$SRC_HASH" >&2
  exit 1
fi

TARGET_DIR=""
if [ -n "$EXPLICIT_ARG" ]; then
  TARGET_DIR="$(resolve_driver_dir "$EXPLICIT_ARG" "driver_slimevr.so" || true)"
  [ -n "$TARGET_DIR" ] || fail "driver_slimevr.so was not found under specified path: $EXPLICIT_ARG"
else
  TARGET_DIR="$(discover_target_dir "driver_slimevr.so" || true)"
  if [ -z "$TARGET_DIR" ] && [ "$NO_PROMPT" -eq 0 ] && [ -t 0 ]; then
    printf 'Could not auto-locate driver_slimevr.so.\n'
    printf 'Enter the folder path containing driver_slimevr.so (or SteamVR/driver root), or press Enter to cancel:\n> '
    IFS= read -r USER_INPUT || USER_INPUT=""
    USER_INPUT="${USER_INPUT#\"}"
    USER_INPUT="${USER_INPUT%\"}"
    [ -n "$USER_INPUT" ] || fail "Cancelled."
    TARGET_DIR="$(resolve_driver_dir "$USER_INPUT" "driver_slimevr.so" || true)"
    [ -n "$TARGET_DIR" ] || fail "driver_slimevr.so was not found under: $USER_INPUT"
  fi
  [ -n "$TARGET_DIR" ] || fail "Could not auto-locate SteamVR SlimeVR driver (driver_slimevr.so). Pass the driver folder path as argument 1."
fi

TARGET_SO="$TARGET_DIR/driver_slimevr.so"
BACKUP_SO="$TARGET_DIR/driver_slimevr.so.stock_backup"
BACKUP_TMP="$TARGET_DIR/driver_slimevr.so.stock_backup.tmp"
[ -f "$TARGET_SO" ] || fail "Target driver_slimevr.so not found: $TARGET_SO"

CUR_HASH="$(compute_sha256 "$TARGET_SO")" || fail "Failed to hash existing target driver_slimevr.so."

if [ -f "$BACKUP_SO" ]; then
  printf 'Stock backup already exists (preserving original):\n  %s\n' "$BACKUP_SO"
elif [ "$CUR_HASH" = "$SRC_HASH" ]; then
  printf 'WARNING: Target driver_slimevr.so is already this custom driver and no stock backup exists.\n'
  printf 'Skipping backup creation so the custom .so is not saved as stock.\n'
else
  printf 'Creating single verified stock backup:\n  %s\n' "$BACKUP_SO"
  rm -f -- "$BACKUP_TMP"
  if ! cp -f -- "$TARGET_SO" "$BACKUP_TMP"; then
    rm -f -- "$BACKUP_TMP"
    fail "Failed to create temporary stock backup: $BACKUP_TMP"
  fi
  BAK_HASH="$(compute_sha256 "$BACKUP_TMP" || true)"
  if [ -z "$BAK_HASH" ] || [ "$BAK_HASH" != "$CUR_HASH" ]; then
    rm -f -- "$BACKUP_TMP"
    fail "Stock backup SHA-256 verification failed. Aborting before modifying target."
  fi
  if ! mv -f -- "$BACKUP_TMP" "$BACKUP_SO"; then
    rm -f -- "$BACKUP_TMP"
    fail "Failed to atomically finalize stock backup rename: $BACKUP_SO"
  fi
  printf 'Stock backup SHA-256: %s\n' "$BAK_HASH"
fi

printf 'Installing custom driver_slimevr.so to:\n  %s\n' "$TARGET_SO"
cp -f -- "$SRC_SO" "$TARGET_SO"
chmod 755 -- "$TARGET_SO"

DST_HASH="$(compute_sha256 "$TARGET_SO")" || fail "Failed to hash installed driver_slimevr.so."
if [ "$DST_HASH" != "$SRC_HASH" ]; then
  printf 'ERROR: Installed driver SHA-256 verification FAILED!\n' >&2
  printf '  Expected: %s\n' "$SRC_HASH" >&2
  printf '  Actual  : %s\n' "$DST_HASH" >&2
  exit 1
fi

printf '%s\n' "$TARGET_DIR" > "$MARKER_FILE" || printf 'WARNING: Could not write %s\n' "$MARKER_FILE" >&2

printf '\nSUCCESS: Custom driver_slimevr.so installed and verified.\n'
printf '  Target : %s\n' "$TARGET_SO"
printf '  SHA-256: %s\n' "$DST_HASH"
if [ -f "$BACKUP_SO" ]; then
  printf '  Backup : %s\n' "$BACKUP_SO"
fi
