# Continuing MAR with a Quest

Both apps run on a Quest 3S (Horizon OS 210). This file is what you need
to pick the work up on a machine with a headset: setup, running, the
device's quirks, and where things stand. Read [AGENTS.md](AGENTS.md) for
the layout, commands and rules, and [TASKS.md](TASKS.md) for the backlog
and each idea's status.

## Where things stand

- **Branch `claude/kind-archimedes-8vh8rk`**, ahead of `main`; open a PR
  from it, or keep working on it.
- **Pins:** Blade `7569282` (also `blade-egui`, `blade-util`); Meganeura
  `07f2f51`, the head of its PR #400 (integer inputs and
  `InstanceNormalization`, which Moonshine needs). Move it to `main` once
  #400 merges; #397 (single-dispatch TopK) is open too. egui 0.34,
  openxr 0.21.
- **RedEye** (`red-eye`): the red grade on the compositor's passthrough;
  D-FINE-N detection and tracking; boxes, brackets and labels at each
  object's depth; the outlined object's surface as a world-space mesh with
  a world-anchored grid; named targets by voice, remembered in the world,
  pointed at when lost, with an assessment and an acquisition inset; boot,
  damage and shutdown effects; the T2-style HUD. About 50 Hz with D-FINE at
  5 Hz and Depth Anything at 2 Hz.
- **CodeSight** (`code-sight`): the passthrough dark green, and falling
  code fixed to the room's surfaces from the headset's depth, one density
  on screen near or far, people and things as dense code. 72 Hz with
  YOLOX-Nano at 10 Hz.
- **Tests:** `cargo test --release -- --include-ignored --test-threads=1`
  runs unit and GPU tests (lavapipe is enough). The model tests (YOLOX,
  D-FINE, Depth Anything, Moonshine against onnxruntime) need `ref/`; on
  some desktop GPUs they crash in Meganeura, so run them on the Quest
  (below).

## Set up the machine

Host:
```sh
rustup toolchain install stable && rustup target add aarch64-linux-android
cargo install cargo-apk
python3 -m venv .venv && . .venv/bin/activate && pip install -r tools/requirements.txt
tools/fetch_yolox.sh && tools/fetch_dfine.sh      # detectors and references into ref/
tools/fetch_depth.sh 224 168                      # Depth Anything V2 Small, for RedEye's outline
tools/fetch_moonshine.sh                          # Moonshine-tiny and the voice grammar
```

Android:
- Android SDK platform 34 and NDK r27. Set both `ANDROID_NDK_ROOT` and
  `ANDROID_NDK_HOME` to r27 for each command: cargo-apk prefers
  `ANDROID_NDK_ROOT`, and an older NDK there fails to link for API 34.
- **Clone Blade next to this repository** (`../blade`): the apps take the
  OpenXR loader from `../blade/examples-android/libs` and the debug
  keystore from `../blade/examples-android/keystore/`.
- A Quest in developer mode with USB debugging authorised.
- On Windows' Git Bash, `export MSYS_NO_PATHCONV=1`, or adb paths like
  `/data/local/tmp` get rewritten.

## Run

Models and the voice grammar go to the device once (see AGENTS.md for the
full list):
```sh
adb shell mkdir -p /data/local/tmp/red_eye/moonshine/encoder /data/local/tmp/red_eye/moonshine/decoder
adb push ref/dfine_nano_640x480/model.onnx /data/local/tmp/red_eye/dfine_nano.onnx
adb push ref/depth_small_224x168/model.onnx /data/local/tmp/red_eye/depth_small.onnx
adb push ref/moonshine_tiny_2s/commands.txt /data/local/tmp/red_eye/moonshine/   # and encoder/, decoder/
adb shell "mkdir -p /data/local/tmp/code_sight && cp /data/local/tmp/red_eye/yolox_nano.safetensors /data/local/tmp/code_sight/"
```

Then, each session:
```sh
cargo apk run --manifest-path red-eye/Cargo.toml --release --lib --no-logcat
cargo apk run --manifest-path code-sight/Cargo.toml --release --lib --no-logcat
tools/quest_setup.sh --wifi       # grants, simulated wearing, awake on USB, adb over Wi-Fi
adb logcat -v time | grep -E "red_eye|code_sight"
```

Every five seconds each app logs `render X Hz | detect Y Hz, latency Z ms
| ...` and its own state.

RedEye by voice: "track the teddy bear", "target person", "cancel"; "power
down", "power up", "glitch". Without voice:
```sh
adb shell "echo teddy bear > /data/local/tmp/red_eye/target"   # rm the file to stand down
adb shell "echo wobble > /data/local/tmp/red_eye/effect"       # boot, wobble, shutdown
```

Model tests on the Quest: cross-compile with the NDK's
`aarch64-linux-android34-clang` as linker (`CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER`,
`CC_aarch64_linux_android`), `adb push` the test or example binary,
`chmod 755` it, and run it from `adb shell` with the model paths on the
device. `mar-core/examples/voice.rs` this way checks recordings against
the grammar.

## The headset's quirks

- **Launches blocked by a dialog.** `Launch is blocked because: a
  Reprojected OS dialog is currently showing` in logcat. Plugging in USB
  raises one ("allow access to data"), and so does any app asking a
  permission. It does not show in screenshots, and adb's Back and
  close-dialogs do not clear it: someone has to put the headset on.
- **Several accounts.** Runtime permissions are granted per Android user.
  After a reboot the headset can come up in another account, where the
  apps run without camera or depth (`permission denied` opening the
  camera, `no environment depth`). `adb shell am get-current-user` tells;
  `tools/quest_setup.sh` grants for user 0 unless given `--user`, and
  warns when the headset runs as someone else.
- **Wearing it.** Horizon OS starts no OpenXR activity while the proximity
  sensor says the headset is off; the setup script simulates wearing it.
- **Wireless adb** is lost on every reboot; rerun the setup script over
  USB.
- **The red dot** at a fixed place in the view is the system's capture
  indicator, shown while the headset is cast or screenshotted.
- **Screenshots:** `adb shell screencap -p /sdcard/x.png` then `adb pull`
  is quicker than `exec-out` over Wi-Fi, for capturing moments. They show
  our layer over passthrough; the home environment captures black.

## What comes next

TASKS.md has the list and the reasoning. In short:
- RedEye's frame rate: D-FINE and Depth Anything share the GPU with the
  display (measurements in `docs/technology.md`); Meganeura's TopK and
  Adreno work raises it.
- RedEye's outline: the cut follows the detector's box, so a loose box
  takes in what is behind (TASKS.md items 4 and 6).
- CodeSight worn: how the code reads on surfaces, the seams on curved
  objects, the floors' flow; silhouettes for people.
- Voice and the jolt limit need tuning by someone wearing the headset.

Blade and Meganeura are ours. Missing ops and XR features go upstream, with
their tests, not into workarounds here (AGENTS.md).
