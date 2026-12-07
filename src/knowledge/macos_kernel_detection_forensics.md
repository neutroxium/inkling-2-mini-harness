# macOS Kernel Internals, Endpoint Detection & Counter-Surveillance Forensics (Defensive Auditing Reference)

This knowledge base covers defensive macOS security architecture (macOS 14 Sonoma / 15 Sequoia / 16+ on Apple Silicon & Intel), XNU kernel internals, Apple hardware mitigations, telemetry & detection frameworks, persistence enumeration, and forensic hunting methodologies for advanced persistent threats (APTs) and commercial/nation-state spyware implants.

---

## 1. XNU Kernel Architecture & Hardware Security Boundaries

### XNU Hybrid Kernel Layers (Mach, BSD, IOKit, libkern)
- **XNU ("X is Not Unix")** combines four core subsystems inside a single kernel address space (`kernelcache`):
  1. **Mach Microkernel Layer**: Handles low-level scheduling, virtual memory (`vm_map`, `pmap`), preemptive threads, tasks (`task_t`), IPC via **Mach ports** and **MIG (Mach Interface Generator)** messages, exception ports (`EXC_BAD_ACCESS`, `EXC_CRASH`), and host/processor control.
  2. **BSD Layer**: Provides POSIX semantics — PIDs (`proc_t`), VFS/APFS filesystem, UNIX permissions, `sysctl`, BSD sockets, `kqueue`, `OpenBSM` auditing, `ptrace` (including Apple's `PT_DENY_ATTACH`), and **MACF (Mandatory Access Control Framework)** hooks (`mac_policy_register`).
  3. **IOKit**: Object-oriented C++ driver subsystem (`IOService`, `IOUserClient`) mediating hardware and kernel-to-user external method calls (`IOConnectCallMethod`). Historically a major attack surface for privilege escalation; Apple restricts third-party drivers to user-space **DriverKit (DEXTs)** rather than kernel extensions (KEXTs).
  4. **libkern**: Kernel C++ runtime (`OSObject`, `OSDictionary`, `OSData`), cryptographic primitives (`corecrypto`), and dynamic linker support.

### Apple Silicon Hardware Security Mitigations (M1–M4+ Architecture)
Understanding what hardware guarantees exist tells a defender where an implant CAN and CANNOT hide:
- **Secure Boot & LocalPolicy**: Three boot security modes on Apple Silicon (`bputil -d` / Recovery `startupsecurityutility`):
  - **Full Security** (default): Cryptographically verifies OS against Apple-signed personalized tickets (`ApECID` + SEP). Third-party KEXTs cannot load.
  - **Reduced Security**: Allows user-approved third-party KEXTs or older signed macOS versions.
  - **Permissive Security**: Allows custom/unsigned XNU kernels (major red flag on a workstation unless actively doing kernel dev).
- **KTRR / CTRR (Kernel / Configurable Text Read-Only Region)**: Hardware memory controller lock marking kernel text (`__TEXT_EXEC`) and read-only data immutable at the silicon level before user space starts. Even arbitrary kernel write primitives cannot patch kernel code bytes directly.
- **PAC (Pointer Authentication Codes, ARMv8.3-A)**: Cryptographic MACs embedded in unused upper bits of code/data pointers (signed with per-boot keys). Defeats ROP/JOP/function-pointer hijacking unless an attacker finds a signing gadget or PAC bypass.
- **PPL (Page Protection Layer) & SPTM (Secure Page Table Monitor) + TXM (Trusted Execution Monitor)**:
  - On M1/M2, **PPL** isolated page-table manipulation and code-signature trust-cache checks inside a higher-privilege kernel compartment (`GL2`/APRR).
  - On M3/M4+ (and modern Apple Silicon macOS), **SPTM** moves page-table ownership and security monitors out of XNU into a hardware-enforced **GL2** layer beneath the kernel, while **TXM** enforces code-signing/entitlement validation (`trustcache`, CDHashes) independently of XNU.
- **Implication for Implant Hunting**: Persistent kernel rootkits on Apple Silicon with Full Security + SIP + SSV enabled are extraordinarily rare and expensive; the vast majority of real-world APTs and nation-state spyware operate in **user space**, abuse **persistence mechanisms**, hijack **dyld / Electron / browser / LaunchAgent execution**, or use **ephemeral in-memory exploits** (re-exploited across reboots, leaving crash/telemetry artifacts rather than modified `/System` binaries).

### System Integrity Protection (SIP), SSV, AMFI & Sandbox
- **SIP (`csrutil status`)**: Enforced by the `Sandbox.kext` / `AppleMobileFileIntegrity` (AMFI) MACF policy. Protects `/System`, `/usr` (except `/usr/local`), `/bin`, `/sbin`, NVRAM boot-args, kernel debugging, and `task_for_pid()` against platform binaries.
  - **Audit command**: `csrutil status && csrutil authenticated-root status && spctl --status`
  - **Red flags**: SIP disabled or partially disabled (`Allow Unrestricted FS`, `Debugging Restrictions: disabled`, `Kext Signing: disabled`, `NVRAM Protections: disabled`), or SSV (`authenticated-root`) disabled.
- **SSV (Signed System Volume)**: The entire macOS OS volume is sealed in an APFS snapshot authenticated by a SHA-256 Merkle tree whose root hash is verified at boot. Any tampered system file fails APFS seal verification and refuses to boot unless `authenticated-root` was explicitly weakened in Recovery Mode.
- **AMFI (`amfid` + kernel AMFI)**: Validates Mach-O code signatures (`LC_CODE_SIGNATURE`, `CDHash`), notarization tickets, Team IDs, entitlements, and library validation (`CS_REQUIRE_LV` / Hardened Runtime).
- **Seatbelt / App Sandbox (`Sandbox.kext`)**: MACF policy engine evaluating compiled SBPL (Sandbox Profile Language) profiles per process (e.g., `com.apple.imagent`, `BlastDoor`, Safari `WebContent`).

---

## 2. Code Signing, Dyld Injection & Runtime Tampering Detection

### Auditing Mach-O Signatures & Entitlements
Every suspicious binary, dylib, Mach-O executable, app bundle, or script interpreter invocation should be verified cryptographically:
```bash
# Deep strict signature verification + designated requirement + Team ID + CDHash
codesign -dvvv --entitlements :- /path/to/binary_or_app
codesign --verify --deep --strict --verbose=4 /path/to/app.app

# Check Gatekeeper & Notarization assessment
spctl -a -vvv -t exec /path/to/app.app
stapler validate /path/to/app.app

# Inspect Mach-O load commands (look for LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, @rpath, LC_REEXPORT_DYLIB)
otool -L /path/to/binary
otool -l /path/to/binary | grep -A 3 -E "LC_LOAD_DYLIB|LC_RPATH|LC_CODE_SIGNATURE"
```
- **High-Risk Entitlements to Flag**:
  - `com.apple.security.cs.disable-library-validation` (allows loading unsigned/third-party dylibs into a signed host process — prime living-off-the-land dylib-proxying vector).
  - `com.apple.security.cs.allow-dyld-environment-variables` (allows `DYLD_INSERT_LIBRARIES` injection).
  - `com.apple.security.cs.allow-unsigned-executable-memory` / `allow-jit` (allows RWX memory pages).
  - `com.apple.security.get-task-allow` (debug entitlement — should NEVER appear on production signed binaries).
  - `com.apple.private.tcc.allow` / `com.apple.private.security.storage.*` (Apple-private entitlements).
- **Suspicious Signature States**:
  - **Ad-hoc signed (`Signature=adhoc`)** or **Unsigned** Mach-O binaries running out of `/tmp`, `/private/var/tmp`, `/Users/Shared`, `~/Library/Application Support`, `~/Library/Containers`, or hidden dot-directories.
  - **Revoked or expired Developer ID certificates** (check OCSP/notarization status via `syspolicy_check distribution /path/to/app`).
  - **Signed Apple-looking binary outside `/System` or without `Authority=Apple Root CA`** (masquerading names like `mdworker`, `cloudd`, `launchd`, `WindowServer` located in `/Users/...` or `/tmp`).

### Runtime Dyld, Electron & Process Injection Indicators
- **Environment-variable injection**: Check launch plists and live process environments (`ps eww -axo pid,ppid,user,command`) for:
  - `DYLD_INSERT_LIBRARIES`, `DYLD_FRAMEWORK_PATH`, `DYLD_LIBRARY_PATH`, `DYLD_FORCE_FLAT_NAMESPACE`
  - `NODE_OPTIONS`, `ELECTRON_RUN_AS_NODE`, `PYTHONSTARTUP`, `PYTHONPATH`, `BASH_ENV`, `ZDOTDIR`, `LD_PRELOAD`
- **Dylib hijacking (`LC_LOAD_WEAK_DYLIB` / `@rpath`)**: Inspect loaded dylibs in live processes using `vmmap <pid>` or `lsof -p <pid> | grep '\.dylib'` (or Objective-See **TaskExplorer**). Flag any dylib loaded from user-writable paths inside a privileged or system-like process.
- **Process masquerading & memory-only payloads**:
  - Check `proc_pidpath` vs `argv[0]` mismatch (a process overwriting its `argv[0]` still exposes its true backing path in `lsof -p <pid> | grep txt` and EndpointSecurity `es_process_t->executable->path`).
  - Flag processes whose executable file has been deleted from disk after launch (fileless/unlinked execution: `es_file_t->path_truncated` or missing path on disk while PID is alive).

---

## 3. macOS Detection, Telemetry & Surveillance Subsystems

### Endpoint Security Framework (`ESF`) & `eslogger`
- **ESF (`libEndpointSecurity`)** is Apple's official kernel-backed security telemetry API replacing legacy `kauth` and MACF KEXTs. It streams authentic, tamper-resistant kernel events (`NOTIFY` and `AUTH`) with full audit tokens, signing IDs, Team IDs, CDHashes, and parent/responsible PIDs (`responsible_audit_token`).
- **Built-in CLI (`eslogger`, macOS 13+, requires root + Full Disk Access)**:
  ```bash
  # Stream high-signal process, persistence, TCC, and authentication events as JSON
  sudo eslogger exec fork btm_launch_item_add btm_launch_item_remove \
       tcc_modify xpc_connect cs_invalidated get_task uipc_connect \
       openssh_login su sudo authentication
  ```
- **Critical ESF Event Types for Counter-Surveillance**:
  - `ES_EVENT_TYPE_NOTIFY_EXEC` / `FORK`: Full process lineage + code-signing flags + `responsible_pid` (defeats LaunchAgent/XPC attribution laundering).
  - `ES_EVENT_TYPE_NOTIFY_BTM_LAUNCH_ITEM_ADD`: Fires immediately whenever ANY LaunchAgent, LaunchDaemon, or Login Item is registered.
  - `ES_EVENT_TYPE_NOTIFY_TCC_MODIFY`: Fires whenever camera, microphone, screen recording, accessibility, or Full Disk Access permissions change.
  - `ES_EVENT_TYPE_NOTIFY_GET_TASK` / `GET_TASK_READ` / `GET_TASK_INSPECT`: Detects `task_for_pid()` process injection or memory dumping.
  - `ES_EVENT_TYPE_NOTIFY_CS_INVALIDATED`: Fires when a process's code signature becomes invalid at runtime (memory tampering / unsigned page execution).
  - `ES_EVENT_TYPE_NOTIFY_PROC_SUSPEND_RESUME` / `REMOTE_THREAD_CREATE`: Detects classic thread-hijacking / remote injection.
  - `ES_EVENT_TYPE_NOTIFY_XP_MALWARE_DETECTED` / `XP_MALWARE_REMEDIATED`: XProtect / XProtect Remediator hits.

### TCC (Transparency, Consent, and Control) — Camera, Mic, Screen & File Surveillance Audit
TCC controls all privacy-sensitive hardware and data access (Microphone, Camera, Screen Recording, Accessibility/Keylogging, Input Monitoring, Full Disk Access, Contacts, Messages, Mail, Location).
- **Two SQLite databases**:
  1. System-wide (SIP-protected, requires FDA to read): `/Library/Application Support/com.apple.TCC/TCC.db`
  2. Per-user: `~/Library/Application Support/com.apple.TCC/TCC.db`
- **Forensic SQLite audit query** (read-only copy first to avoid lock contention):
  ```bash
  sqlite3 -readonly "$HOME/Library/Application Support/com.apple.TCC/TCC.db" \
    "SELECT service, client, client_type, auth_value, auth_reason, datetime(last_modified,'unixepoch') FROM access WHERE auth_value = 2 ORDER BY last_modified DESC;"
  ```
- **High-risk TCC services to scrutinize** (`auth_value = 2` means Allowed):
  - `kTCCServiceAccessibility` (can synthesize input, inspect UI trees, read keystrokes via CGEventTap)
  - `kTCCServiceListenEvent` (global keylogger permission / Input Monitoring)
  - `kTCCServiceScreenCapture` (silent screen recording)
  - `kTCCServiceMicrophone` & `kTCCServiceCamera` (audio/video surveillance)
  - `kTCCServiceSystemPolicyAllFiles` (Full Disk Access — can read Mail, iMessage `chat.db`, Safari, Keychain metadata, TCC.db)
  - `kTCCServiceAppleEvents` (automation hijacking of Finder, Terminal, Mail, Safari)
- **TCC Abuse / Bypass Indicators**:
  - Unknown CLI binaries (`client_type=1`, e.g., `/usr/local/bin/...`, `python3`, `osascript`, `sh`) granted Accessibility, ScreenCapture, Mic, or FDA.
  - **TCC.db timestamp anomalies** or unexpected MDM `PPPC` (Privacy Preferences Policy Control) payloads granting silent FDA/Accessibility (`profiles show -output stdout-xml`).
  - **Live hardware surveillance check**: Use Unified Logging to inspect actual camera/microphone activation history even if the orange/green indicator was missed:
    ```bash
    log show --last 7d --predicate 'subsystem == "com.apple.UVCExtension" OR subsystem == "com.apple.cmio" OR (process == "coreaudiod" AND eventMessage CONTAINS[c] "input") OR (process == "tccd" AND eventMessage CONTAINS[c] "kTCCService")' --info
    ```

### Unified Logging, OpenBSM, KnowledgeC, Biome & FSEvents
- **Unified Logging (`/var/db/diagnostics/`, `/var/db/uuidtext/`)**: High-volume binary trace logs (`tracev3`). Query with `log show --last 24h --predicate '...'` or collect a full bundle via `sudo sysdiagnose`.
  - Key subsystems: `com.apple.TCC`, `com.apple.xprotect`, `com.apple.securityd`, `com.apple.networkextension`, `com.apple.backgroundtaskmanagement`, `com.apple.imessage`, `com.apple.Sharing`.
- **XProtect & MRT / XProtect Remediator**:
  - YARA signatures live in `/Library/Apple/System/Library/CoreServices/XProtect.bundle/Contents/Resources/XProtect.yara`.
  - Check recent XProtect Remediator scan results:
    `log show --last 30d --predicate 'subsystem == "com.apple.XProtectFramework.PluginAPI" OR process CONTAINS "XProtect"'`
- **Quarantine Events Database**: `~/Library/Preferences/com.apple.LaunchServices.QuarantineEventsV2` (SQLite) records downloaded file URLs, timestamps, and agent bundles (browsers, curl/AirDrop if quarantined). Attackers strip `com.apple.quarantine` xattr via `xattr -d` to bypass Gatekeeper — an executable with no quarantine xattr in `~/Downloads` is an immediate forensic lead.
- **KnowledgeC & Biome (`~/Library/Application Support/Knowledge/knowledgeC.db`, `~/Library/Biome/streams/`)**: Records historical app focus, intents, Safari/Siri events, and device activity (useful for timeline reconstruction).
- **FSEvents (`/.fseventsd/`)**: Compressed filesystem event logs recording created/renamed/deleted files across reboots (detects self-deleting droppers and staged archives).
- **OpenBSM (`/var/audit/`)**: Legacy POSIX audit daemon (`auditd`, deprecated in favor of ESF but still inspectable if enabled).

---

## 4. Exhaustive macOS Persistence Enumeration Checklist

Every defensive sweep for implants or surveillance bugs MUST inspect ALL persistence surfaces, not just LaunchAgents:

1. **Background Task Management (`BTM`, macOS 13+ source of truth)**:
   ```bash
   sudo sfltool dumpbtm
   ```
   Lists every registered LaunchAgent, LaunchDaemon, Login Item, and `SMAppService` helper along with Team ID, disposition flags, and executable path.
2. **LaunchAgents & LaunchDaemons (5 standard locations)**:
   - `~/Library/LaunchAgents/` (user-level, runs as user on login)
   - `/Library/LaunchAgents/` (all users, runs on login)
   - `/Library/LaunchDaemons/` (runs as `root` at boot)
   - `/System/Library/LaunchAgents/` & `/System/Library/LaunchDaemons/` (Apple SIP/SSV-sealed — check for overrides in `/var/db/com.apple.xpc.launchd/disabled.*.plist` and compare against SSV)
   - **Audit**: Check every `Program`, `ProgramArguments`, `EnvironmentVariables` (look for `DYLD_INSERT_LIBRARIES`), `KeepAlive`, `RunAtLoad`, and `WatchPaths` entry; verify binary signature via `codesign`.
3. **System Extensions, DriverKit (DEXTs) & Kernel Extensions (KEXTs)**:
   ```bash
   systemextensionsctl list
   kmutil inspect --no-header | grep -v "com.apple."
   kextstat 2>/dev/null | grep -v "com.apple."
   ```
   Flag any unexpected EndpointSecurity, NetworkExtension (transparent proxy / content filter / VPN), or DriverKit extension — malicious or rogue MDM network extensions can perform full TLS/traffic interception.
4. **Configuration Profiles, MDM & Custom Root Certificates (Surveillance MITM Risk)**:
   ```bash
   profiles list -all
   profiles status -type enrollment
   security dump-trust-settings -d   # System admin trust settings (custom MITM CAs!)
   security dump-trust-settings      # User trust settings
   ```
   - **CRITICAL counter-surveillance check**: A rogue **Root CA certificate** trusted in the System Keychain (`security find-certificate -a -p /Library/Keychains/System.keychain` + `dump-trust-settings -d`) combined with a proxy/VPN/PAC file enables silent HTTPS decryption!
5. **Cron, Periodic, At, Emond & Login/Logout Hooks**:
   - `crontab -l` and `sudo ls -la /usr/lib/cron/tabs/ /var/at/tabs/`
   - `defaults read com.apple.loginwindow LoginHook LogoutHook 2>/dev/null`
   - `/etc/emond.d/rules/` (legacy Event Monitor Daemon — check for non-empty custom rules)
   - `/etc/periodic/{daily,weekly,monthly}/`
6. **Authorization Plugins, PAM & Directory Services**:
   - `/Library/Security/SecurityAgentPlugins/` (runs during login screen — can harvest plaintext passwords before FileVault/login completes!)
   - `/etc/pam.d/*` (check for unexpected `pam_*.so` modules)
   - `security authorizationdb read system.login.console`
7. **Shell Profiles, Git/SSH Configs, Browser Extensions & Spotlight/QuickLook Plugins**:
   - `~/.zshrc`, `~/.zprofile`, `~/.zshenv`, `~/.bashrc`, `~/.bash_profile`, `/etc/zshrc`, `/etc/profile`, `~/.ssh/authorized_keys`, `~/.ssh/config` (`ProxyCommand`!), `~/.gitconfig` (`core.fsmonitor` / `core.sshCommand`)
   - `/Library/Spotlight/`, `~/Library/Spotlight/`, `/Library/QuickLook/`, `~/Library/QuickLook/`, `/Library/Audio/Plug-Ins/`, `/Library/CoreMediaIO/Plug-Ins/DAL/` (virtual camera/audio plugins!)
   - Browser extensions (Safari, Chrome, Firefox, Brave, Arc) — inspect `manifest.json` host permissions (`<all_urls>`, `webRequest`, `cookies`, `nativeMessaging`).
8. **Folder Actions, Calendar/Mail Rules, & XPC Services**:
   - `~/Library/Workflows/Applications/Folder Actions/`
   - Third-party app-embedded `Contents/Library/LoginItems/` and `Contents/XPCServices/`.

---

## 5. Network, DNS & Traffic Surveillance Auditing

- **Active sockets & owning processes**:
  ```bash
  sudo lsof -i -n -P
  nettop -P -L 1 -J bytes_in,bytes_out
  ```
- **DNS, Proxies, VPNs, PAC files & `/etc/hosts`**:
  ```bash
  scutil --dns
  scutil --proxy
  scutil --nwi
  networksetup -listallnetworkservices
  cat /etc/hosts
  ```
  Flag unexpected HTTP/HTTPS/SOCKS proxies, `ProxyAutoConfigURLString` (WPAD/PAC hijacking), rogue DNS resolvers, or `utun` interfaces not tied to a known VPN.
- **Packet Filter (`pf`) & Application Firewall (`socketfilterfw`)**:
  ```bash
  sudo pfctl -sr && sudo pfctl -sn
  /usr/libexec/ApplicationFirewall/socketfilterfw --getglobalstate --getstealthmode --listapps
  ```
  Watch for hidden `pf` `rdr` (redirect) rules silently forwarding outbound traffic to a local MITM proxy.
- **NetworkExtension / Outbound Firewall Monitoring**:
  - Objective-See **LuLu** (open-source outbound firewall using Apple's `NEFilterDataProvider`) or **Little Snitch** alerts on every unsigned/new binary attempting an outbound connection.
  - Check `/Library/Preferences/com.apple.networkextension.plist` for registered VPN/proxy/filter providers.

---

## 6. Hunting Nation-State Spyware & Zero-Click Implants (Forensic Methodology)

Modern foreign-intelligence / commercial spyware targeting Apple ecosystems (e.g., NSO Group **Pegasus**, Intellexa **Predator**, QuaDream **Reign**, Operation **Triangulation**, **DazzleSpy**, **OSX/SilverSparrow**, **Lazarus/BlueNoroff**, **APT32/OceanLotus**, **UNC3944**, **TriangleDB**) leaves distinctive **behavioral and forensic footprints**, even when the payload itself is memory-resident or self-deleting:

### High-Value Zero-Click & Implant Forensic Artifacts
1. **Crash Reports (`~/Library/Logs/DiagnosticReports/` & `/Library/Logs/DiagnosticReports/`)**:
   - Zero-click exploits frequently crash parsers during heap grooming or post-exploitation cleanup.
   - **Hunt for repeated crashes (`EXC_BAD_ACCESS`, `EXC_CORPSE_NOTIFY`, `PAC failure`, `CODESIGNING`) in**:
     - `BlastDoor` / `IMTranscoderAgent` / `imagent` (iMessage zero-click attack surface — ForcedEntry, Triangulation, BlastPass)
     - `com.apple.WebKit.WebContent` / `com.apple.WebKit.GPU` (Safari / WebKit exploits)
     - `ImageIO` / `CoreText` / `CoreAudio` / `FontParser` / `mediaanalysisd` / `com.apple.MobileSMS`
     - `nsurlsessiond` / `apsd` / `identityservicesd` / `mds_stores`
2. **Anomalous Process Paths & Ephemeral Staging**:
   - Real spyware often executes from `/private/var/db/`, `/private/var/tmp/`, `/private/tmp/`, `/Users/Shared/`, or hidden folders inside `~/Library/Caches/` with short random or system-mimicking names (e.g., `bh`, `rolld`, `pcsd`, `com.apple.update.*` NOT signed by Apple).
3. **Power, Shutdown & Network Usage Logs (MVT / Kaspersky / Citizen Lab Indicators)**:
   - **`Shutdown.log` / `sysdiagnose` / `DataUsage.sqlite` / `netusage.sqlite`** (`/private/var/networkd/db/netusage.sqlite`):
     - Records per-process historical network byte counts (`ZPROCESS`, `ZLIVEUSAGE`) **even after a malicious binary has been deleted from disk!**
     - Query `netusage.sqlite` for unknown process names, one-letter process names, or suspicious bundle IDs with unexpected `ZWWANOUT` / `ZWIFIOUT` exfiltration bursts.
   - **Suspicious `launchd` / XPC / Mach-O anomalies**: Check `launchctl print system` and `launchctl print gui/$(id -u)` for services whose `path` points outside `/System` or `/Applications` or has `state = running` with no corresponding plist on disk.
4. **iOS Backup / Linked iPhone Cross-Device Checks (Amnesty Tech MVT)**:
   - Many foreign-intelligence operations target a user's **iPhone first** (via iMessage/WebKit zero-click) and pivot or sync via iCloud/Continuity/USB.
   - Run **Amnesty Tech's Mobile Verification Toolkit (`mvt-ios`)** on an encrypted local macOS Finder/iTunes backup of any linked iPhone (`mvt-ios decrypt-backup` -> `mvt-ios check-backup --iocs <stix2_iocs>`) and analyze `sysdiagnose` (`Shutdown.log`, `DataUsage.sqlite`, `Manifest.db`, `sms.db`, `InteractionC.db`).
   - Enable **Apple Lockdown Mode** (System Settings -> Privacy & Security -> Lockdown Mode) on both macOS and iOS for high-risk targets — disables JIT in WebKit, blocks most message attachment types, blocks incoming FaceTime from unknown contacts, blocks configuration profile installation, and hardens font/image parsing.

### Trusted Open-Source Defensive Auditing Tools for macOS
- **Objective-See Suite (Patrick Wardle — open source, free)**:
  - **KnockKnock**: Comprehensive persistence scanner + VirusTotal + code-signature verification across all macOS persistence categories.
  - **BlockBlock**: Real-time monitor alerting whenever anything installs persistence.
  - **OverSight**: Real-time camera & microphone activation monitor (flags hidden audio/video recording processes).
  - **LuLu**: Open-source outbound application firewall.
  - **TaskExplorer / ProcessMonitor / FileMonitor**: Deep process/dylib/signature inspection and ESF event streams.
  - **ReiKey**: Detects persistent keyboard event taps (`CGEventTap` keyloggers).
  - **Netiquette**: Active network sockets + process attribution.
- **osquery (`osqueryi`)**: SQL-queryable live macOS telemetry (`launchd`, `startup_items`, `kexts`, `system_extensions`, `tcc`, `certificates`, `process_open_sockets`, `process_memory_map`, `signature`, `sip_config`, `chrome_extensions`, `safari_extensions`, `alf_exceptions`).
- **Amnesty Tech MVT (`mvt-ios` / `mvt-android`)** + **Citizen Lab / Amnesty STIX2 IOC feeds**: Automated spyware IOC matching against backups, `sysdiagnose`, and logs.
- **Aftermath (Jamf Threat Labs)** & **mac_apt (Yogesh Khatri)**: Open-source macOS incident response & forensic triage artifact collectors.

---

## 7. Structured Triage Playbook (Read-Only Non-Destructive Audit Order)

When auditing a potentially compromised Mac, follow strict forensic order of volatility (collect volatile state BEFORE rebooting, since memory-resident implants vanish on reboot):
1. **Verify Hardware & OS Integrity First**: `csrutil status`, `csrutil authenticated-root status`, `spctl --status`, `bputil -d` (Apple Silicon), `fdesetup status` (FileVault), `profiles list -all`, `security dump-trust-settings -d`.
2. **Capture Volatile State**: Live process list with full paths & env (`ps auxeww`), open sockets (`sudo lsof -i -n -P`), loaded extensions (`systemextensionsctl list`, `kmutil inspect`), and a full `sudo sysdiagnose -u` archive to external read-only/clean media.
3. **Audit Persistence & Code Signatures**: `sudo sfltool dumpbtm`, KnockKnock / `osquery` persistence sweep, verify every non-Apple binary with `codesign --verify --deep --strict -vvv`.
4. **Audit Surveillance & Privacy Grants**: Dump System & User `TCC.db`, inspect `CoreMediaIO`/Audio plugins, check `CGEventTap` / Accessibility / Screen Recording / Mic / Camera grants, inspect Unified Logging for `tccd`/`coreaudiod`/`UVCExtension`.
5. **Hunt Historical & Zero-Click Traces**: Parse `DiagnosticReports` crashes (`BlastDoor`, `IMTranscoderAgent`, `WebKit`), `netusage.sqlite` (deleted-binary network history), `QuarantineEventsV2`, `XProtect` logs, and run `mvt-ios` against linked iOS device backups.
6. **Containment & Recovery (if compromise confirmed)**: Isolate from network immediately (disconnect Wi-Fi/Ethernet, do NOT trust local firewall alone), back up ONLY raw documents/code (never apps, LaunchAgents, or system settings), rotate all passwords, SSH keys, API/HF tokens, and Apple ID/iCloud keys from a **known-clean** device, inspect Apple ID trusted devices & Recovery Contacts, run **Erase All Content and Settings** or a full **DFU Restore** via Apple Configurator (reflashes firmware + SEP/iBoot + fresh SSV macOS), and enable **FileVault** + **macOS Firewall** + **Lockdown Mode** + hardware security keys (FIDO2).

---

## 8. Custom macOS Detection Engineering: Blind Spots, Screen-Mirroring Forensics & Below-OS Boundaries

Building or auditing custom macOS surveillance detectors requires closing four classic blind spots that naive unsigned-binary or process-name scanners routinely miss:

### Blind Spot 1: Living Off Signed Apple Daemons & Trusted Apps
- Detectors that only flag unsigned/unknown binaries miss **Apple-signed built-in remote/capture daemons** (`screensharingd`, `ARDAgent`, `AirPlayXPCHelper`, `screencapture`, `ScreenCaptureKit` / `CGWindowListCreateImage` callers) as well as legitimate signed apps (remote-support tools, Electron apps, browsers, conferencing clients) that already hold **TCC Screen & System Audio Recording** (`kTCCServiceScreenCapture`, `kTCCServiceAudioCapture`) or **Accessibility** (`kTCCServiceAccessibility`).
- **Audit commands for built-in sharing & screen-capture surfaces**:
  ```bash
  # Check Unified Logs for Screen Sharing, Apple Remote Desktop (ARD), AirPlay & TCC screen-capture events
  log show --last 24h --predicate 'process == "screensharingd" OR process == "ARDAgent" OR process == "AirPlayXPCHelper" OR subsystem == "com.apple.TCC"' --info

  # Verify Remote Login (SSH), Remote Apple Events, Screen Sharing, and ARD state
  sudo systemsetup -getremotelogin -getremoteappleevents
  sudo launchctl print system/com.apple.screensharing 2>/dev/null | grep -E "state|active count"
  sudo /System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Resources/kickstart -status 2>/dev/null
  defaults read com.apple.controlcenter AirplayRecieverEnabled 2>/dev/null
  ```
- **Hardening**: Confirm **Screen Sharing**, **Remote Management (ARD)**, **Remote Login (SSH)**, and **AirPlay Receiver** are OFF in System Settings -> General -> Sharing; prune every non-essential entry in **Screen & System Audio Recording**, **Accessibility**, and **Full Disk Access**.

### Blind Spot 2: Process-List Polling vs. Egress-Flow & Kernel-Event Detection
- Polling `ps` / `proc_listpids` misses short-lived captures (burst screenshots/audio clips), renamed/repacked binaries, and `launchd`-spawned helpers.
- **Physical law of remote surveillance**: Continuous screen mirroring or live audio exfiltration MUST either write to local disk (detectable via FSEvents / ESF `CREATE`/`WRITE` / sudden disk I/O) or sustain outbound network traffic (detectable at the **egress layer** even if the local binary is Apple-signed or disguised).
- **Detection engineering best practices**:
  1. **Kernel-backed event telemetry (ESF)** instead of polling: subscribe to `ES_EVENT_TYPE_NOTIFY_EXEC`, `BTM_LAUNCH_ITEM_ADD`, `TCC_MODIFY`, `GET_TASK`, and `CS_INVALIDATED`.
  2. **Application-layer + router-level egress monitoring**: combine an `NEFilterDataProvider` outbound firewall (**LuLu** [free/open-source] or **Little Snitch**) with **router/gateway flow inspection** (NetFlow/sFlow/Zeek/pfSense/OpenWrt) so sustained outbound UDP/TCP streams (WebRTC, QUIC, VNC/RFB 5900, ARD 3283, reverse HTTPS tunnels) surface even if host telemetry is bypassed.
  3. **Correlate process -> socket -> TCC grant**: flag any process holding `kTCCServiceScreenCapture` or `kTCCServiceMicrophone` that sustains outbound throughput (`nettop -P -L 2 -J bytes_out`) when the user is not in an active call.

### Blind Spot 3: MDM, Configuration Profiles & Account-Level Takeover
- A rogue MDM enrollment profile, silent `PPPC` (Privacy Preferences Policy Control) payload, enabled ARD/SSH service, or compromised Apple Account / iCloud / remote-access credential will not trigger traditional malware or YARA signatures.
- **Audit**: `profiles list -all`, `profiles status -type enrollment`, `profiles show -output stdout-xml` (inspect for `PrivacyPreferencesPolicyControl` payloads granting silent ScreenCapture/FDA/Accessibility), plus audit Apple Account trusted devices and active SSH authorized keys (`~/.ssh/authorized_keys`).

### Blind Spot 4: Below-the-OS Physical, Peripheral & Hypervisor Boundaries
- Hardware implants on external display paths (inline HDMI/DisplayPort/USB-C capture dongles, compromised docks/hubs) and **hypervisor host-side capture** (when macOS runs inside a VM) sit completely below the XNU kernel boundary and are invisible to user-space or ESF monitors.
- **Physical & display boundary audit**:
  ```bash
  # Enumerate all connected displays, resolution/mirroring flags, and USB/Thunderbolt topology
  system_profiler SPDisplaysDataType SPUSBDataType SPThunderboltDataType
  ```
  - Disconnect unfamiliar docks, hubs, and inline HDMI/USB-C adapters.
  - Verify `System Settings -> Displays` lists ONLY known physical displays with **Mirroring OFF** and no ghost/virtual EDID display attached.
  - On virtualized macOS, treat the hypervisor host as part of the Trusted Computing Base (TCB) — host-level screen/memory capture cannot be detected reliably from inside the guest.

