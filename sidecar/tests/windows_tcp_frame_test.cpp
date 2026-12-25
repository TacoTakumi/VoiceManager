// Model-free Winsock TCP framing test. Does not load audio.cpp or a model.
#include "frame.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

[[noreturn]] static void fail(const char *what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}
#define CHECK(expr) do { if (!(expr)) fail(#expr); } while (false)

int main() {
    WSADATA wsa{};
    CHECK(WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    SOCKET listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    CHECK(listener != INVALID_SOCKET);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(::bind(listener, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
    CHECK(::listen(listener, 1) == 0);
    int addr_len = sizeof(addr);
    CHECK(::getsockname(listener, reinterpret_cast<sockaddr *>(&addr), &addr_len) == 0);
    const auto port = ntohs(addr.sin_port);

    std::thread server([&]() {
        SOCKET peer = ::accept(listener, nullptr, nullptr);
        CHECK(peer != INVALID_SOCKET);
        sidecar::Frame hello;
        CHECK(sidecar::read_frame(peer, hello));
        CHECK(hello.type == sidecar::MsgType::Hello);
        CHECK(hello.payload == "{\"protocol\":1,\"model_task\":\"probe\"}");
        sidecar::write_frame(peer, sidecar::MsgType::Ready, "{\"ok\":true}");
        sidecar::close_socket(peer);
    });

    SOCKET client = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    CHECK(client != INVALID_SOCKET);
    sockaddr_in dest{};
    dest.sin_family = AF_INET;
    dest.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    dest.sin_port = htons(port);
    CHECK(::connect(client, reinterpret_cast<sockaddr *>(&dest), sizeof(dest)) == 0);
    sidecar::write_frame(client, sidecar::MsgType::Hello,
                         "{\"protocol\":1,\"model_task\":\"probe\"}");
    sidecar::Frame ready;
    CHECK(sidecar::read_frame(client, ready));
    CHECK(ready.type == sidecar::MsgType::Ready);
    CHECK(ready.payload == "{\"ok\":true}");
    sidecar::close_socket(client);
    server.join();
    sidecar::close_socket(listener);
    WSACleanup();
    return 0;
}
