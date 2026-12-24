// Model-free Winsock TCP framing test. Does not load audio.cpp or a model.
#include "frame.h"

#include <cassert>
#include <cstring>
#include <thread>

int main() {
    WSADATA wsa{};
    assert(WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    SOCKET listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    assert(listener != INVALID_SOCKET);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
    assert(::listen(listener, 1) == 0);
    int addr_len = sizeof(addr);
    assert(::getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &addr_len) == 0);
    const auto port = ntohs(addr.sin_port);

    std::thread server([&]() {
        SOCKET peer = ::accept(listener, nullptr, nullptr);
        assert(peer != INVALID_SOCKET);
        sidecar::Frame hello;
        assert(sidecar::read_frame(peer, hello));
        assert(hello.type == sidecar::MsgType::Hello);
        assert(hello.payload == "{\"protocol\":1,\"model_task\":\"probe\"}");
        sidecar::write_frame(peer, sidecar::MsgType::Ready, "{\"ok\":true}");
        sidecar::close_socket(peer);
    });

    SOCKET client = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    assert(client != INVALID_SOCKET);
    sockaddr_in dest{};
    dest.sin_family = AF_INET;
    dest.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    dest.sin_port = htons(port);
    assert(::connect(client, reinterpret_cast<sockaddr *>(&dest), sizeof(dest)) == 0);
    sidecar::write_frame(client, sidecar::MsgType::Hello,
                         "{\"protocol\":1,\"model_task\":\"probe\"}");
    sidecar::Frame ready;
    assert(sidecar::read_frame(client, ready));
    assert(ready.type == sidecar::MsgType::Ready);
    assert(ready.payload == "{\"ok\":true}");
    sidecar::close_socket(client);
    server.join();
    sidecar::close_socket(listener);
    WSACleanup();
    return 0;
}
