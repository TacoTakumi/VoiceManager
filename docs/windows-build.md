# Native Windows build / Windows 原生编译

This guide describes experimental Windows support for the audio.cpp sidecar transport. It is not yet validated on Windows by the upstream maintainer. VoiceManager is still a server that requires a compatible audio.cpp build; this change does not bundle audio.cpp, CUDA, model weights, or a ready-to-run binary.

本文介绍本 fork 为 audio.cpp sidecar transport 增加的 Windows 支持。VoiceManager 仍需配套兼容的 audio.cpp 编译产物；本改动不打包 audio.cpp、CUDA、模型权重或可直接运行的二进制文件。

## Supported path / 支持路径

- Windows x64, MSVC, CMake, Ninja, and a CUDA toolkit supported by the selected audio.cpp revision.
- Build the audio.cpp checkout first, then build VoiceManager's sidecar against its generated `.lib` files.
- On Windows the sidecar binds loopback TCP (`127.0.0.1`) to port 0 itself, then reports the selected port to VoiceManager over stdout; this avoids a parent-side probe/rebind race. On Unix-like systems the existing AF_UNIX transport remains in use.
- The framed HELLO/READY and streaming protocol remains the same across transports.

- Windows x64、MSVC、CMake、Ninja，以及所选 audio.cpp 版本支持的 CUDA Toolkit。
- 先编译 audio.cpp，再使用它生成的 `.lib` 编译 VoiceManager sidecar。
- Windows sidecar 自行将 loopback TCP（`127.0.0.1`）绑定到 port 0，再通过 stdout 将选定端口告知 VoiceManager，避免父进程探测端口后释放、子进程再绑定造成的竞争窗口；Unix-like 系统仍使用原有 AF_UNIX transport。
- 两种 transport 共用相同的 framed HELLO/READY 与 streaming protocol。

## Build audio.cpp / 编译 audio.cpp

Use the revision pinned by this VoiceManager checkout, and follow that revision's Windows instructions. Build the model families needed by your deployment (for VoxCPM2 TTS and Nemotron ASR, include `voxcpm2` and `nemotron_asr`). Keep the audio.cpp source and build output outside this repository if desired; pass their absolute paths to CMake below. Do not replace an existing installation in place.

使用当前 VoiceManager checkout pin 的 audio.cpp revision，并遵循该版本的 Windows 编译说明。按部署需要启用 model family（VoxCPM2 TTS 与 Nemotron ASR 需要 `voxcpm2`、`nemotron_asr`）。audio.cpp 源码和编译目录可放在本仓库之外；在下面的 CMake 命令中传入绝对路径。不要原位覆盖既有安装。

## Configure and build the sidecar / 配置并编译 sidecar

Run from a Visual Studio Developer Command Prompt for x64, with CMake, Ninja, and CUDA available on PATH. Replace the sample paths with your own checkout paths:

在已配置 x64 环境的 Visual Studio Developer Command Prompt 中执行，确保 PATH 中有 CMake、Ninja 和 CUDA。将示例路径替换为你自己的 checkout 路径：

```bat
cmake -S sidecar -B sidecar/build/windows-cuda-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DAUDIOCPP_ROOT="D:/src/audio.cpp" -DAUDIOCPP_BUILD="D:/src/audio.cpp/build/windows-cuda-release"
cmake --build sidecar/build/windows-cuda-release --target audiocpp_sidecar audiocpp_windows_tcp_test
ctest --test-dir sidecar/build/windows-cuda-release --output-on-failure
```

The sidecar executable is under `sidecar/build/windows-cuda-release/bin/`. The model-free CTest exercises the framed TCP transport and HELLO/READY exchange; it does not require model files or load a model.

Sidecar 可执行文件位于 `sidecar/build/windows-cuda-release/bin/`。无模型 CTest 会验证 framed TCP transport 与 HELLO/READY 交换，不需要模型文件，也不会加载模型。

## Configure VoiceManager / 配置 VoiceManager

Install the Python requirements for the engines you intend to use, then configure VoiceManager through its normal environment settings. Point `VM_AUDIOCPP_SIDECAR_BIN` at the Windows executable and set the ASR/TTS GGUF paths and model tasks as documented in the main README. For example, the task IDs are `nemotron-3.5-asr-streaming` and `voxcpm2-tts-streaming`. Keep credentials, voice-reference paths, and model files local; do not commit personal absolute paths or `.env` files.

安装目标 engine 所需的 Python requirements，再使用 VoiceManager 原有环境配置项。将 `VM_AUDIOCPP_SIDECAR_BIN` 指向 Windows 可执行文件，并按主 README 设置 ASR/TTS GGUF 路径及 model task。任务 ID 示例为 `nemotron-3.5-asr-streaming` 和 `voxcpm2-tts-streaming`。凭据、voice reference 路径和模型文件留在本机；不要提交个人绝对路径或 `.env` 文件。

## Verify / 验证

Run the model-free transport tests:

运行无模型 transport 测试：

```bat
ctest --test-dir sidecar/build/windows-cuda-release --output-on-failure
python -m pytest -q tests/test_audiocpp_tcp_transport.py
```

The Python tests mock Windows platform selection while using a loopback TCP peer, so they verify the Python client connection mode and unchanged HELLO payload without requiring a GPU. Then start VoiceManager and verify `/health`. Real ASR/TTS requires compatible model weights, CUDA runtime, and sufficient GPU memory. It is not covered by the model-free tests.

Python 测试通过 loopback TCP peer 模拟 Windows 平台分支，验证 Python client 的连接方式与 HELLO payload 不变，不需要 GPU。之后启动 VoiceManager 并检查 `/health`。真实 ASR/TTS 还需要兼容模型权重、CUDA runtime 和足够显存；无模型测试不涵盖这部分。

## Security and limits / 安全与限制

The TCP listener binds only to `127.0.0.1`; do not expose it on a LAN without adding an authenticated, reviewed transport design. The sidecar binds port 0 itself and reports the chosen port to its parent before model loading; stdout is reserved for this startup handshake and diagnostics remain on stderr. This Windows transport is intended for the local VoiceManager-to-sidecar connection, not a public service endpoint.

TCP listener 仅绑定 `127.0.0.1`；未经具备认证机制的 transport 设计审查，不要将其暴露到 LAN。sidecar 自行 bind port 0，并在加载模型前通过 stdout 报告选定端口；stdout 保留给启动握手，诊断信息写入 stderr。此 Windows transport 仅供本机 VoiceManager 与 sidecar 通信，不是公共服务 endpoint。
