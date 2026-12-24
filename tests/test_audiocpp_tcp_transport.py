"""Native-Windows loopback transport contract tests; no model or sidecar needed."""
from __future__ import annotations

import json
import socket
import struct
import threading
import sys
import types
from unittest import mock

# Pipeline package imports VADIterator at module import; transport tests do not use VAD.
silero_stub = types.ModuleType("silero_vad")
silero_stub.VADIterator = object
sys.modules.setdefault("silero_vad", silero_stub)
sys.modules.setdefault("soundfile", types.ModuleType("soundfile"))

from voicemanager.pipeline import audiocpp_stt, audiocpp_tts

HEADER = struct.Struct(">BI")


def _tcp_fake(reply: bytes):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    received: list[tuple[int, bytes]] = []

    def serve():
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(3)
            header = conn.recv(HEADER.size)
            kind, length = HEADER.unpack(header)
            payload = b""
            while len(payload) < length:
                payload += conn.recv(length - len(payload))
            received.append((kind, payload))
            conn.sendall(reply)
        listener.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return port, received, thread


def _frame(kind: int, obj: dict) -> bytes:
    payload = json.dumps(obj).encode()
    return HEADER.pack(kind, len(payload)) + payload


def test_stt_dials_loopback_tcp_and_preserves_hello_frame():
    port, received, thread = _tcp_fake(_frame(audiocpp_stt.READY, {"ok": True}))
    client = audiocpp_stt._SidecarClient({"model_task": "nemotron-3.5-asr-streaming"})
    try:
        with mock.patch.object(audiocpp_stt.os, "name", "nt"):
            client._sock = client._dial(port, deadline_s=1)
            client._handshake()
        thread.join(2)
        assert received[0][0] == audiocpp_stt.HELLO
        assert json.loads(received[0][1]) == {
            "protocol": audiocpp_stt.PROTOCOL_VERSION,
            "model_task": "nemotron-3.5-asr-streaming",
        }
        assert client._ready == {"ok": True}
    finally:
        client.close()


def test_tts_dials_loopback_tcp_and_preserves_hello_frame():
    port, received, thread = _tcp_fake(_frame(audiocpp_tts._READY,
                                               {"ok": True, "task": "tts", "sample_rate": 24000}))
    client = audiocpp_tts._TtsSidecarClient({"model_task": audiocpp_tts.DEFAULT_TTS_MODEL_TASK})
    try:
        with mock.patch.object(audiocpp_tts.os, "name", "nt"):
            client._sock = client._dial(port, deadline_s=1)
            client._handshake()
        thread.join(2)
        assert received[0][0] == audiocpp_tts._HELLO
        assert json.loads(received[0][1]) == {
            "protocol": audiocpp_tts._PROTOCOL_VERSION,
            "model_task": audiocpp_tts.DEFAULT_TTS_MODEL_TASK,
        }
        assert client.ready["task"] == "tts"
    finally:
        client.close()


def test_windows_spawn_uses_exact_tcp_port_cli_option():
    stt = audiocpp_stt._SidecarClient({})
    tts = audiocpp_tts._TtsSidecarClient({"model": "unused.gguf"})
    with mock.patch.object(audiocpp_stt.os, "name", "nt"), \
         mock.patch.object(audiocpp_stt.subprocess, "Popen") as popen:
        stt._spawn("fake.exe", 45678)
        assert popen.call_args.args[0][:3] == ["fake.exe", "--tcp-port", "45678"]
    with mock.patch.object(audiocpp_tts.os, "name", "nt"), \
         mock.patch.object(audiocpp_tts.subprocess, "Popen") as popen:
        tts._spawn("fake.exe", 45679)
        assert popen.call_args.args[0][:3] == ["fake.exe", "--tcp-port", "45679"]
