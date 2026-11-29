#!/usr/bin/env bash
# Prepare a connected Quest for unattended runs: it behaves as if worn,
# stays awake on USB power, and (optionally) listens for adb over Wi-Fi.
# Horizon OS will not start an OpenXR activity while the proximity sensor
# reports the headset off, so without this every run needs a person wearing
# it. Everything here resets on reboot; `--restore` undoes it sooner.
#
# Usage: tools/quest_setup.sh [--wifi] [--restore] [--user N]
# Set ANDROID_SERIAL when more than one device (or the same headset over USB
# and Wi-Fi) is attached. Permissions are granted per Android user, user 0
# (the headset's owner) unless `--user` says otherwise; an app launched in
# another account has none of them, and cannot open the camera or depth.
set -euo pipefail
export MSYS_NO_PATHCONV=1 # Git Bash on Windows would rewrite /sdcard paths

wifi=0
restore=0
user=0
while [ $# -gt 0 ]; do
    case "$1" in
        --wifi) wifi=1 ;;
        --restore) restore=1 ;;
        --user) user="$2"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

adb get-state >/dev/null
if [ "$restore" = 1 ]; then
    adb shell am broadcast -a com.oculus.vrpowermanager.automation_disable >/dev/null
    adb shell svc power stayon false
    echo "proximity sensor and sleep restored"
    exit 0
fi

echo "$(adb shell getprop ro.product.model) | Android $(adb shell getprop ro.build.version.release)" \
    "| Horizon OS $(adb shell getprop ro.vros.build.version) | $(adb shell getprop ro.soc.model)"

# Pretend the headset is on a head until automation_disable or reboot.
adb shell am broadcast -a com.oculus.vrpowermanager.prox_close >/dev/null
adb shell svc power stayon usb
echo "proximity: simulated worn; stays awake on USB"

# The default 256 KiB log ring loses the app's startup lines to Blade's
# per-pass descriptor-pool messages within seconds.
adb logcat -G 16M

# Each app's runtime permissions: the camera, the headset's depth, and for
# RedEye the microphone (voice).
grant() {
    local package="$1"; shift
    adb shell pm list packages --user "$user" | grep -q "$package" || return 0
    for permission in "$@"; do
        adb shell pm grant --user "$user" "$package" "$permission"
    done
    echo "granted $* to $package (user $user)"
}
grant rust.red_eye_xr horizonos.permission.HEADSET_CAMERA com.oculus.permission.USE_SCENE     android.permission.RECORD_AUDIO
grant rust.code_sight_xr horizonos.permission.HEADSET_CAMERA com.oculus.permission.USE_SCENE
current=$(adb shell am get-current-user | tr -d '')
if [ "$current" != "$user" ]; then
    echo "warning: the headset runs as user $current, not $user: apps launched now lack these grants" >&2
fi

if [ "$wifi" = 1 ]; then
    ip=$(adb shell ip -f inet addr show wlan0 | sed -n 's/.*inet \([0-9.]*\)\/.*/\1/p')
    adb tcpip 5555
    sleep 3
    adb connect "$ip:5555"
    echo "wireless adb at $ip:5555 (until reboot)"
fi

adb shell dumpsys battery | sed -n 's/^ *\(level\|temperature\): /\1 /p' | tr '\n' ' '
echo
