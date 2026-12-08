#!/usr/bin/env bash
# ==============================================================================
# macos_triage_audit.sh — Strictly Read-Only macOS Counter-Surveillance Triage
# ==============================================================================
# Target OS:   macOS 14+ (Sonoma / Sequoia / 16+) — Apple Silicon & Intel
# Shell:       Compatible with macOS /bin/bash (3.2+) and zsh
# Safety:      STRICTLY READ-ONLY & NON-DESTRUCTIVE. Makes zero system changes.
#
# Output:      ./macos_triage_<YYYYMMDD_HHMMSS>/  (owner-only; must not already exist)
# Offline Use: python src/ml_harness.py --mode macos --no-network --audit-dir ./macos_triage_<timestamp>
#
# Privilege Notes:
#   - Can run as a standard user; missing privileges NEVER abort collection.
#   - Running under `sudo` inside a Terminal granted Full Disk Access (FDA)
#     unlocks deeper read-only visibility for:
#       * sfltool dumpbtm, pfctl -sr/-sn, systemsetup, ARDAgent kickstart -status
#       * launchctl print system/com.apple.screensharing, bputil -d
#       * lsof -i -n -P (all UIDs), /Library/Application Support/com.apple.TCC/TCC.db
#       * ~/Library/Application Support/com.apple.TCC/TCC.db (requires FDA)
#       * /Library/Logs/DiagnosticReports, /usr/lib/cron/tabs, /var/at/tabs
# ==============================================================================

set -u
umask 077   # every file and directory created below is owner-only

SCRIPT_VERSION="1.0.0"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
OUT_DIR="./macos_triage_${TIMESTAMP}"
LOG_WINDOW="24h"

usage() {
  cat <<'EOF'
Usage: macos_triage_audit.sh [OPTIONS]

Strictly read-only defensive triage collector for macOS 14+ (Apple Silicon & Intel).
Collects diagnostic artifacts into a local timestamped directory for offline auditing:
  python src/ml_harness.py --mode macos --no-network --audit-dir ./macos_triage_<timestamp>

Options:
  -o, --out DIR          New output directory; refused if it already exists
                         (default: ./macos_triage_<YYYYMMDD_HHMMSS>)
  -w, --log-window SPEC  Unified Log lookback window (default: 24h; e.g. 12h, 48h, 7d)
  -h, --help             Show this help message and exit
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -o|--out)
      if [ $# -lt 2 ]; then
        printf 'Error: %s requires a directory argument.\n' "$1" >&2
        exit 2
      fi
      OUT_DIR="$2"
      shift 2
      ;;
    -w|--log-window)
      if [ $# -lt 2 ]; then
        printf 'Error: %s requires a duration argument (e.g. 24h).\n' "$1" >&2
        exit 2
      fi
      LOG_WINDOW="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Error: unknown option: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# ------------------------------------------------------------------------------
# Platform guard & privilege banner
# ------------------------------------------------------------------------------
OS_NAME="$(uname -s 2>/dev/null || printf 'Unknown')"
ARCH_NAME="$(uname -m 2>/dev/null || printf 'Unknown')"
IS_ROOT=0
if [ "$(id -u 2>/dev/null || printf '1')" -eq 0 ]; then
  IS_ROOT=1
fi

# Look up a user's home directory. The name is only ever passed as data (no eval),
# and paths containing spaces are kept whole.
lookup_home() {
  _home=""
  if command -v dscl >/dev/null 2>&1; then
    # dscl puts a value containing spaces on the line after the key.
    _home="$(dscl . -read "/Users/$1" NFSHomeDirectory 2>/dev/null |
      sed -n -e 's/^NFSHomeDirectory:[[:space:]]*//' -e 's/^[[:space:]]*//' -e '/./{p;q;}')"
  fi
  if [ -z "${_home}" ] && command -v getent >/dev/null 2>&1; then
    _home="$(getent passwd "$1" 2>/dev/null | cut -d: -f6)"
  fi
  if [ -z "${_home}" ] && command -v python3 >/dev/null 2>&1; then
    # -I keeps the current directory off sys.path (this may be running as root).
    _home="$(python3 -I -c 'import pwd, sys; print(pwd.getpwnam(sys.argv[1]).pw_dir)' "$1" 2>/dev/null)"
  fi
  printf '%s' "${_home}"
}

# Preserve real invoking user's home if run via sudo
if [ -n "${SUDO_USER:-}" ] && [ "${SUDO_USER}" != "root" ]; then
  TARGET_USER="${SUDO_USER}"
  TARGET_HOME="$(lookup_home "${SUDO_USER}")"
  if [ -z "${TARGET_HOME}" ]; then
    TARGET_HOME="${HOME:-}"
    printf '[WARN] Could not resolve the home directory of %s; using HOME=%s\n' \
      "${SUDO_USER}" "${TARGET_HOME}" >&2
  fi
else
  TARGET_USER="$(id -un 2>/dev/null || printf 'unknown')"
  TARGET_HOME="${HOME:-}"
fi

printf '==============================================================================\n'
printf '  macOS Read-Only Counter-Surveillance Triage Collector (v%s)\n' "${SCRIPT_VERSION}"
printf '==============================================================================\n'
printf 'Host OS:      %s (%s)\n' "${OS_NAME}" "${ARCH_NAME}"
printf 'Target User:  %s (Home: %s)\n' "${TARGET_USER}" "${TARGET_HOME}"
printf 'Output Dir:   %s\n' "${OUT_DIR}"
printf 'Log Window:   %s\n' "${LOG_WINDOW}"
printf 'Mode:         STRICTLY READ-ONLY (no system state modified)\n'

if [ "${OS_NAME}" != "Darwin" ]; then
  printf '\n[WARN] Non-macOS host detected (%s). macOS-specific tools will be skipped.\n' "${OS_NAME}"
fi

if [ "${IS_ROOT}" -eq 0 ]; then
  printf '\n[NOTICE] Running WITHOUT sudo (uid=%s).\n' "$(id -u 2>/dev/null || printf '?')"
  printf '  Commands that benefit from `sudo` and/or Terminal Full Disk Access (FDA):\n'
  printf '    - bputil -d (Apple Silicon Boot Policy)\n'
  printf '    - systemsetup -getremotelogin -getremoteappleevents\n'
  printf '    - launchctl print system/com.apple.screensharing & ARDAgent kickstart -status\n'
  printf '    - sfltool dumpbtm (Background Task Management source of truth)\n'
  printf '    - TCC.db read-only SQLite dumps (System + User require Full Disk Access)\n'
  printf '    - lsof -i -n -P (all processes), pfctl -sr / -sn, /usr/lib/cron/tabs\n'
  printf '  Missing privileges will be logged cleanly; collection will NOT abort.\n'
else
  printf '\n[INFO] Running with root privileges (uid=0). Note: reading TCC.db and some\n'
  printf '       protected logs still requires Full Disk Access for your terminal app.\n'
fi
printf '==============================================================================\n\n'

# ------------------------------------------------------------------------------
# Create output directory layout (owner-only permissions)
# ------------------------------------------------------------------------------
# This often runs under sudo, so never write into something that already exists:
# a planted symlink (or a directory holding symlinks) could redirect the writes.
if [ -z "${OUT_DIR}" ]; then
  printf 'Error: output directory must not be empty.\n' >&2
  exit 2
fi
# A trailing slash would make the -L test follow the link.
while [ "${OUT_DIR}" != "/" ] && [ "${OUT_DIR%/}" != "${OUT_DIR}" ]; do
  OUT_DIR="${OUT_DIR%/}"
done
# Keep a leading "-" from being read as an option.
case "${OUT_DIR}" in
  -*) OUT_DIR="./${OUT_DIR}" ;;
esac
if [ -L "${OUT_DIR}" ]; then
  printf 'Error: refusing to write into a symlink: %s\n' "${OUT_DIR}" >&2
  exit 1
fi
if [ -e "${OUT_DIR}" ]; then
  printf 'Error: output path already exists, choose a new one: %s\n' "${OUT_DIR}" >&2
  exit 1
fi
mkdir -p "$(dirname "${OUT_DIR}")" || exit 1
# No -p here: mkdir fails if the path appeared after the checks above.
if ! mkdir "${OUT_DIR}"; then
  printf 'Error: could not create output directory: %s\n' "${OUT_DIR}" >&2
  exit 1
fi
mkdir \
  "${OUT_DIR}/01_integrity" \
  "${OUT_DIR}/02_sharing_and_tcc" \
  "${OUT_DIR}/03_persistence_and_extensions" \
  "${OUT_DIR}/04_network_and_egress" \
  "${OUT_DIR}/05_hardware_and_displays" \
  "${OUT_DIR}/06_zeroclick_and_crashes" || exit 1

MANIFEST_TXT="${OUT_DIR}/MANIFEST.txt"
MANIFEST_TSV="${OUT_DIR}/.manifest_rows.tsv"
: > "${MANIFEST_TSV}"

COUNT_OK=0
COUNT_PRIV=0
COUNT_SKIP=0
COUNT_WARN=0

# Classify non-zero exit output to distinguish missing privileges vs other warnings
classify_error() {
  _err_file="$1"
  if grep -qiE 'operation not permitted|permission denied|must be run as root|not authorized|authorization denied|unable to open database|root privileges|sudo|full disk access|access denied' "${_err_file}" 2>/dev/null; then
    printf 'NEEDS_PRIVILEGE'
  else
    printf 'PARTIAL_OR_WARN'
  fi
}

record_item() {
  _section="$1"
  _rel_file="$2"
  _status="$3"
  _rc="$4"
  _note="$5"

  case "${_status}" in
    OK)              COUNT_OK=$((COUNT_OK + 1)) ;;
    NEEDS_PRIVILEGE) COUNT_PRIV=$((COUNT_PRIV + 1)) ;;
    SKIPPED)         COUNT_SKIP=$((COUNT_SKIP + 1)) ;;
    *)               COUNT_WARN=$((COUNT_WARN + 1)) ;;
  esac

  _bytes=0
  if [ -f "${OUT_DIR}/${_rel_file}" ]; then
    _bytes="$(wc -c < "${OUT_DIR}/${_rel_file}" 2>/dev/null | tr -d ' ' || printf '0')"
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${_section}" "${_rel_file}" "${_status}" "${_rc}" "${_bytes}" "${_note}" \
    >> "${MANIFEST_TSV}"

  printf '  [%-15s] %-52s (%s bytes)\n' "${_status}" "${_rel_file}" "${_bytes}"
}

# Run a single read-only command safely, capturing stdout+stderr with metadata header.
# Usage: collect_cmd <section> <rel_file> <binary_to_check> <note> -- <cmd...>
collect_cmd() {
  _section="$1"
  _rel_file="$2"
  _bin="$3"
  _note="$4"
  shift 4
  if [ "${1:-}" = "--" ]; then
    shift
  fi

  _dest="${OUT_DIR}/${_rel_file}"
  _tmp_err="${OUT_DIR}/.tmp_stderr"

  {
    printf '# Section:   %s\n' "${_section}"
    printf '# Collected: %s\n' "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    printf '# Command:   %s\n' "$*"
    printf '# Note:      %s\n' "${_note}"
    printf '# ------------------------------------------------------------------------------\n'
  } > "${_dest}"

  if ! command -v "${_bin}" >/dev/null 2>&1 && [ ! -x "${_bin}" ]; then
    printf '[SKIPPED] Command not available on this host: %s\n' "${_bin}" >> "${_dest}"
    record_item "${_section}" "${_rel_file}" "SKIPPED" "127" "missing:${_bin}"
    return 0
  fi

  "$@" >> "${_dest}" 2> "${_tmp_err}"
  _rc=$?

  if [ -s "${_tmp_err}" ]; then
    printf '\n# --- stderr ---\n' >> "${_dest}"
    cat "${_tmp_err}" >> "${_dest}"
  fi

  if [ "${_rc}" -eq 0 ]; then
    record_item "${_section}" "${_rel_file}" "OK" "0" "${_note}"
  elif [ "${_rc}" -eq 127 ]; then
    record_item "${_section}" "${_rel_file}" "SKIPPED" "127" "${_note}"
  else
    _st="$(classify_error "${_tmp_err}")"
    record_item "${_section}" "${_rel_file}" "${_st}" "${_rc}" "${_note}"
  fi
  rm -f "${_tmp_err}" 2>/dev/null || true
}

export TARGET_HOME TARGET_USER LOG_WINDOW

# Run a read-only shell snippet safely (for multi-path listings or filtered views).
# Usage: collect_sh <section> <rel_file> <note> <shell_snippet>
collect_sh() {
  _section="$1"
  _rel_file="$2"
  _note="$3"
  _snippet="$4"

  _dest="${OUT_DIR}/${_rel_file}"
  _tmp_err="${OUT_DIR}/.tmp_stderr"

  {
    printf '# Section:   %s\n' "${_section}"
    printf '# Collected: %s\n' "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    printf '# Note:      %s\n' "${_note}"
    printf '# ------------------------------------------------------------------------------\n'
  } > "${_dest}"

  sh -c "${_snippet}" >> "${_dest}" 2> "${_tmp_err}"
  _rc=$?

  if [ -s "${_tmp_err}" ]; then
    printf '\n# --- stderr ---\n' >> "${_dest}"
    cat "${_tmp_err}" >> "${_dest}"
  fi

  if [ "${_rc}" -eq 0 ]; then
    record_item "${_section}" "${_rel_file}" "OK" "0" "${_note}"
  elif [ "${_rc}" -eq 127 ]; then
    record_item "${_section}" "${_rel_file}" "SKIPPED" "127" "${_note}"
  else
    _st="$(classify_error "${_tmp_err}")"
    record_item "${_section}" "${_rel_file}" "${_st}" "${_rc}" "${_note}"
  fi
  rm -f "${_tmp_err}" 2>/dev/null || true
}

# ==============================================================================
# 1. Hardware & OS Integrity
# ==============================================================================
printf '[1/6] Collecting Hardware & OS Integrity...\n'

collect_sh "01_integrity" "01_integrity/host_metadata.txt" "OS version, kernel, architecture, model" '
  echo "=== sw_vers ==="; sw_vers 2>&1 || true
  echo ""; echo "=== uname -a ==="; uname -a 2>&1 || true
  echo ""; echo "=== sysctl hardware ==="
  sysctl -n hw.model machdep.cpu.brand_string kern.osversion kern.boottime 2>&1 || true
  echo ""; echo "=== nvram boot-args (read-only) ==="
  nvram boot-args 2>&1 || true
'
collect_cmd "01_integrity" "01_integrity/csrutil_status.txt" "csrutil" \
  "System Integrity Protection (SIP)" -- csrutil status
collect_cmd "01_integrity" "01_integrity/csrutil_authenticated_root.txt" "csrutil" \
  "Signed System Volume (SSV)" -- csrutil authenticated-root status
collect_cmd "01_integrity" "01_integrity/spctl_status.txt" "spctl" \
  "Gatekeeper assessment state" -- spctl --status
collect_cmd "01_integrity" "01_integrity/fdesetup_status.txt" "fdesetup" \
  "FileVault disk encryption state" -- fdesetup status
collect_cmd "01_integrity" "01_integrity/bputil_policy.txt" "bputil" \
  "Apple Silicon LocalPolicy boot security (may need sudo; Apple Silicon only)" -- bputil -d
collect_cmd "01_integrity" "01_integrity/application_firewall.txt" \
  "/usr/libexec/ApplicationFirewall/socketfilterfw" \
  "macOS Application Firewall state and app exceptions" -- \
  /usr/libexec/ApplicationFirewall/socketfilterfw --getglobalstate --getstealthmode --listapps

# ==============================================================================
# 2. Built-In Sharing, Signed-Daemon Surveillance Surfaces & TCC
# ==============================================================================
printf '\n[2/6] Collecting Built-In Sharing, Signed Daemons & TCC Surfaces...\n'

collect_sh "02_sharing_and_tcc" "02_sharing_and_tcc/sharing_daemons_live.txt" \
  "Live screensharingd, ARDAgent, AirPlayXPCHelper processes & controlcenter AirPlay flag" '
  echo "=== Active sharing/capture daemon processes ==="
  ps -axo pid,ppid,user,lstart,command 2>&1 | grep -iE "screensharingd|ARDAgent|AirPlayXPCHelper|screencapture|RFBRegisterMDNS|AppleVNCServer" | grep -v grep || echo "(none active)"
  echo ""; echo "=== launchctl print system/com.apple.screensharing ==="
  launchctl print system/com.apple.screensharing 2>&1 | grep -E "state|active count|path|program" || true
  echo ""; echo "=== AirPlay Receiver setting ==="
  defaults read com.apple.controlcenter AirplayRecieverEnabled 2>&1 || true
  defaults read com.apple.controlcenter AirPlayReceiverEnabled 2>&1 || true
'
collect_cmd "02_sharing_and_tcc" "02_sharing_and_tcc/systemsetup_remote.txt" "systemsetup" \
  "Remote Login (SSH) and Remote Apple Events (benefits from sudo)" -- \
  systemsetup -getremotelogin -getremoteappleevents
collect_cmd "02_sharing_and_tcc" "02_sharing_and_tcc/ard_kickstart_status.txt" \
  "/System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Resources/kickstart" \
  "Apple Remote Desktop (ARD) status (benefits from sudo)" -- \
  /System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Resources/kickstart -status

collect_cmd "02_sharing_and_tcc" "02_sharing_and_tcc/unified_log_sharing_tcc.txt" "log" \
  "Unified Log (${LOG_WINDOW}) for screensharingd, ARDAgent, AirPlayXPCHelper, com.apple.TCC" -- \
  log show --last "${LOG_WINDOW}" --style compact --info \
  --predicate 'process == "screensharingd" OR process == "ARDAgent" OR process == "AirPlayXPCHelper" OR subsystem == "com.apple.TCC"'

collect_cmd "02_sharing_and_tcc" "02_sharing_and_tcc/unified_log_camera_mic.txt" "log" \
  "Unified Log (${LOG_WINDOW}) for camera/mic hardware activation (UVCExtension, cmio, coreaudiod)" -- \
  log show --last "${LOG_WINDOW}" --style compact --info \
  --predicate 'subsystem == "com.apple.UVCExtension" OR subsystem == "com.apple.cmio" OR (process == "coreaudiod" AND eventMessage CONTAINS[c] "input")'

USER_TCC_DB="${TARGET_HOME}/Library/Application Support/com.apple.TCC/TCC.db"
SYS_TCC_DB="/Library/Application Support/com.apple.TCC/TCC.db"
TCC_SQL="SELECT service, client, client_type, auth_value, auth_reason, datetime(last_modified,'unixepoch') AS last_modified_utc FROM access WHERE auth_value = 2 ORDER BY last_modified DESC;"

if [ -r "${USER_TCC_DB}" ]; then
  collect_cmd "02_sharing_and_tcc" "02_sharing_and_tcc/tcc_user_allowed.txt" "sqlite3" \
    "User TCC.db allowed grants (read-only; requires Full Disk Access)" -- \
    sqlite3 -readonly -header -column "${USER_TCC_DB}" "${TCC_SQL}"
else
  collect_sh "02_sharing_and_tcc" "02_sharing_and_tcc/tcc_user_allowed.txt" \
    "User TCC.db allowed grants (requires Full Disk Access)" \
    'printf "Permission denied or file missing: %s/Library/Application Support/com.apple.TCC/TCC.db (grant Terminal Full Disk Access to read)\n" "${TARGET_HOME}" >&2; exit 1'
fi

if [ -r "${SYS_TCC_DB}" ]; then
  collect_cmd "02_sharing_and_tcc" "02_sharing_and_tcc/tcc_system_allowed.txt" "sqlite3" \
    "System TCC.db allowed grants (read-only; requires sudo + Full Disk Access)" -- \
    sqlite3 -readonly -header -column "${SYS_TCC_DB}" "${TCC_SQL}"
else
  collect_sh "02_sharing_and_tcc" "02_sharing_and_tcc/tcc_system_allowed.txt" \
    "System TCC.db allowed grants (requires sudo + Full Disk Access)" \
    'printf "Permission denied or file missing: /Library/Application Support/com.apple.TCC/TCC.db (run with sudo + Full Disk Access to read)\n" >&2; exit 1'
fi

# ==============================================================================
# 3. Persistence, Extensions, Profiles & Trust Settings
# ==============================================================================
printf '\n[3/6] Collecting Persistence, Extensions, Profiles & Root Trust...\n'

collect_cmd "03_persistence_and_extensions" "03_persistence_and_extensions/sfltool_dumpbtm.txt" "sfltool" \
  "Background Task Management source of truth (benefits from sudo)" -- sfltool dumpbtm

collect_sh "03_persistence_and_extensions" "03_persistence_and_extensions/launch_agents_daemons.txt" \
  "User & System LaunchAgents/LaunchDaemons listings + disabled overrides" '
  for d in "${TARGET_HOME}/Library/LaunchAgents" "/Library/LaunchAgents" "/Library/LaunchDaemons" "/var/db/com.apple.xpc.launchd"; do
    echo "=== ${d} ==="
    if [ -d "${d}" ]; then
      ls -la "${d}" 2>&1 || true
    else
      echo "(directory does not exist)"
    fi
    echo ""
  done
  echo "=== launchctl list ==="
  launchctl list 2>&1 || true
'

collect_sh "03_persistence_and_extensions" "03_persistence_and_extensions/cron_loginhooks_plugins.txt" \
  "Crontabs, Login/Logout hooks, emond rules, SecurityAgentPlugins, virtual camera/audio DAL plugins" '
  echo "=== crontab -l ==="
  crontab -l 2>&1 || echo "(no user crontab)"
  echo ""; echo "=== /usr/lib/cron/tabs & /var/at/tabs ==="
  ls -la /usr/lib/cron/tabs /var/at/tabs 2>&1 || true
  echo ""; echo "=== LoginHook / LogoutHook ==="
  defaults read com.apple.loginwindow LoginHook 2>&1 || true
  defaults read com.apple.loginwindow LogoutHook 2>&1 || true
  echo ""; echo "=== /etc/emond.d/rules ==="
  ls -la /etc/emond.d/rules 2>&1 || true
  echo ""; echo "=== /Library/Security/SecurityAgentPlugins (Authorization Plugins) ==="
  ls -la /Library/Security/SecurityAgentPlugins 2>&1 || true
  echo ""; echo "=== Virtual Camera & Audio Plugins ==="
  ls -la /Library/CoreMediaIO/Plug-Ins/DAL /Library/Audio/Plug-Ins /Library/Audio/Plug-Ins/HAL 2>&1 || true
'

collect_cmd "03_persistence_and_extensions" "03_persistence_and_extensions/systemextensionsctl_list.txt" \
  "systemextensionsctl" "Registered System/EndpointSecurity/Network/DriverKit extensions" -- \
  systemextensionsctl list

collect_sh "03_persistence_and_extensions" "03_persistence_and_extensions/kmutil_inspect.txt" \
  "Loaded kernel extensions (non-Apple filter + full kmutil inspect)" '
  if command -v kmutil >/dev/null 2>&1; then
    echo "=== Non-Apple KEXTs (kmutil inspect) ==="
    kmutil inspect --no-header 2>&1 | grep -v "com.apple." || echo "(no non-Apple kexts)"
    echo ""; echo "=== Full kmutil inspect ==="
    kmutil inspect 2>&1 || true
  elif command -v kextstat >/dev/null 2>&1; then
    echo "=== Non-Apple KEXTs (kextstat fallback) ==="
    kextstat 2>&1 | grep -v "com.apple." || true
  else
    echo "[SKIPPED] Neither kmutil nor kextstat found" >&2
    exit 127
  fi
'

collect_cmd "03_persistence_and_extensions" "03_persistence_and_extensions/profiles_list_all.txt" "profiles" \
  "Installed MDM and Configuration Profiles (benefits from sudo)" -- profiles list -all
collect_cmd "03_persistence_and_extensions" "03_persistence_and_extensions/profiles_enrollment.txt" "profiles" \
  "MDM enrollment status" -- profiles status -type enrollment

collect_cmd "03_persistence_and_extensions" "03_persistence_and_extensions/trust_settings_admin.txt" "security" \
  "System Admin custom Root CA trust settings (HTTPS MITM audit)" -- security dump-trust-settings -d
collect_cmd "03_persistence_and_extensions" "03_persistence_and_extensions/trust_settings_user.txt" "security" \
  "Per-user custom Root CA trust settings" -- security dump-trust-settings

# ==============================================================================
# 4. Network & Egress State
# ==============================================================================
printf '\n[4/6] Collecting Network & Egress State...\n'

collect_cmd "04_network_and_egress" "04_network_and_egress/lsof_network.txt" "lsof" \
  "Active network sockets and owning processes (benefits from sudo for all UIDs)" -- lsof -i -n -P
collect_cmd "04_network_and_egress" "04_network_and_egress/nettop_snapshot.txt" "nettop" \
  "Per-process network byte counters snapshot" -- nettop -P -L 1 -J bytes_in,bytes_out
collect_cmd "04_network_and_egress" "04_network_and_egress/scutil_dns.txt" "scutil" \
  "Active DNS resolvers and scoped queries" -- scutil --dns
collect_cmd "04_network_and_egress" "04_network_and_egress/scutil_proxy.txt" "scutil" \
  "HTTP/HTTPS/SOCKS and PAC/WPAD proxy configuration" -- scutil --proxy
collect_cmd "04_network_and_egress" "04_network_and_egress/scutil_nwi.txt" "scutil" \
  "Network interfaces and utun/VPN topology" -- scutil --nwi
collect_cmd "04_network_and_egress" "04_network_and_egress/pfctl_rules.txt" "pfctl" \
  "Packet Filter (pf) filter rules (requires sudo)" -- pfctl -sr
collect_cmd "04_network_and_egress" "04_network_and_egress/pfctl_nat_rdr.txt" "pfctl" \
  "Packet Filter (pf) NAT/redirect rules (requires sudo)" -- pfctl -sn
collect_sh "04_network_and_egress" "04_network_and_egress/etc_hosts_and_netext.txt" \
  "/etc/hosts, network services, and NetworkExtension plist (read-only)" '
  echo "=== /etc/hosts ==="
  cat /etc/hosts 2>&1 || true
  echo ""; echo "=== networksetup -listallnetworkservices ==="
  networksetup -listallnetworkservices 2>&1 || true
  echo ""; echo "=== /Library/Preferences/com.apple.networkextension.plist ==="
  if [ -r /Library/Preferences/com.apple.networkextension.plist ]; then
    plutil -p /Library/Preferences/com.apple.networkextension.plist 2>&1 | head -n 400 || true
  else
    echo "(not readable without sudo or file absent)"
  fi
'

# ==============================================================================
# 5. Below-the-OS Display & Peripheral Boundary
# ==============================================================================
printf '\n[5/6] Collecting Below-the-OS Display & Peripheral Topology...\n'

collect_cmd "05_hardware_and_displays" "05_hardware_and_displays/displays_usb_thunderbolt.txt" \
  "system_profiler" \
  "Connected displays (mirroring/ghost EDID), USB & Thunderbolt devices" -- \
  system_profiler SPDisplaysDataType SPUSBDataType SPThunderboltDataType

# ==============================================================================
# 6. Zero-Click Crash Triage & Process Snapshot
# ==============================================================================
printf '\n[6/6] Collecting Zero-Click Crash Triage & Volatile Process Snapshot...\n'

collect_sh "06_zeroclick_and_crashes" "06_zeroclick_and_crashes/diagnostic_reports_filtered.txt" \
  "Filtered DiagnosticReports for zero-click targets (BlastDoor, IMTranscoderAgent, WebKit, ImageIO, CoreAudio)" '
  USER_DR="${TARGET_HOME}/Library/Logs/DiagnosticReports"
  SYS_DR="/Library/Logs/DiagnosticReports"
  PATTERN="BlastDoor|IMTranscoderAgent|imagent|WebKit|ImageIO|CoreAudio|CoreText|FontParser|mediaanalysisd|MobileSMS"

  echo "=== Filtered Zero-Click Target Crash Reports (newest first) ==="
  for d in "${USER_DR}" "${SYS_DR}"; do
    echo "--- ${d} ---"
    if [ -d "${d}" ]; then
      ls -lt "${d}" 2>&1 | grep -iE "${PATTERN}" || echo "(no matching crash reports)"
    else
      echo "(directory not found)"
    fi
  done

  echo ""; echo "=== All Recent DiagnosticReports (top 100 per directory) ==="
  for d in "${USER_DR}" "${SYS_DR}"; do
    echo "--- ${d} ---"
    if [ -d "${d}" ]; then
      ls -lt "${d}" 2>&1 | head -n 100 || true
    else
      echo "(directory not found)"
    fi
  done
'

collect_cmd "06_zeroclick_and_crashes" "06_zeroclick_and_crashes/xprotect_recent_logs.txt" "log" \
  "Recent XProtect / XProtect Remediator activity (${LOG_WINDOW})" -- \
  log show --last "${LOG_WINDOW}" --style compact --info \
  --predicate 'subsystem == "com.apple.XProtectFramework.PluginAPI" OR process CONTAINS "XProtect"'

collect_cmd "06_zeroclick_and_crashes" "06_zeroclick_and_crashes/ps_snapshot.txt" "ps" \
  "Volatile process list (paths and arguments; excludes raw env secrets)" -- \
  ps -axo pid,ppid,uid,user,lstart,command

# ==============================================================================
# Write Summary Manifest (MANIFEST.txt)
# ==============================================================================
{
  printf '==============================================================================\n'
  printf 'macOS Read-Only Counter-Surveillance Triage Manifest\n'
  printf '==============================================================================\n'
  printf 'Collector Version: %s\n' "${SCRIPT_VERSION}"
  printf 'Collected (UTC):   %s\n' "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  printf 'Host OS / Arch:    %s / %s\n' "${OS_NAME}" "${ARCH_NAME}"
  printf 'Target User:       %s\n' "${TARGET_USER}"
  printf 'Ran as Root:       %s\n' "$( [ "${IS_ROOT}" -eq 1 ] && printf 'yes' || printf 'no' )"
  printf 'Log Window:        %s\n' "${LOG_WINDOW}"
  printf 'Summary Counts:    OK=%d  NEEDS_PRIVILEGE=%d  SKIPPED=%d  PARTIAL_OR_WARN=%d\n' \
    "${COUNT_OK}" "${COUNT_PRIV}" "${COUNT_SKIP}" "${COUNT_WARN}"
  printf '%s\n' '------------------------------------------------------------------------------'
  printf '%-16s %-52s %-8s %s\n' "STATUS" "ARTIFACT" "BYTES" "DESCRIPTION"
  printf '%s\n' '------------------------------------------------------------------------------'
  while IFS="$(printf '\t')" read -r _sec _file _st _rc _bytes _note; do
    printf '%-16s %-52s %-8s %s\n' "${_st}" "${_file}" "${_bytes}" "${_note}"
  done < "${MANIFEST_TSV}"
  printf '%s\n' '------------------------------------------------------------------------------'
  printf 'Offline Audit Command:\n'
  printf '  python src/ml_harness.py --mode macos --no-network --audit-dir %q\n' "${OUT_DIR}"
  printf '==============================================================================\n'
} > "${MANIFEST_TXT}"

rm -f "${MANIFEST_TSV}" 2>/dev/null || true

printf '\n==============================================================================\n'
printf 'Collection complete: %s\n' "${OUT_DIR}"
printf '  OK: %d | Needs sudo/FDA: %d | Skipped: %d | Partial/Warn: %d\n' \
  "${COUNT_OK}" "${COUNT_PRIV}" "${COUNT_SKIP}" "${COUNT_WARN}"
printf '  Manifest: %s\n' "${MANIFEST_TXT}"
printf '\nInspect offline with:\n'
printf '  python src/ml_harness.py --mode macos --no-network --audit-dir %q\n' "${OUT_DIR}"
printf '==============================================================================\n'
