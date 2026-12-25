#pragma once

// Native socket handle and byte-I/O helpers shared by the sidecar's framed protocol.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace sidecar {
using Socket = SOCKET;
constexpr Socket kInvalidSocket = INVALID_SOCKET;
inline int socket_error() { return WSAGetLastError(); }
inline int socket_read(Socket s, void *p, int n) { return ::recv(s, static_cast<char *>(p), n, 0); }
inline int socket_write(Socket s, const void *p, int n) { return ::send(s, static_cast<const char *>(p), n, 0); }
inline void close_socket(Socket s) { if (s != kInvalidSocket) ::closesocket(s); }
inline void shutdown_socket(Socket s) { if (s != kInvalidSocket) ::shutdown(s, SD_BOTH); }
inline std::string socket_error_text(int e) { return "Winsock error " + std::to_string(e); }
}
#else
#include <sys/socket.h>
#include <cerrno>
#include <cstring>
#include <string>
#include <unistd.h>
namespace sidecar {
using Socket = int;
constexpr Socket kInvalidSocket = -1;
inline int socket_error() { return errno; }
inline ssize_t socket_read(Socket s, void *p, std::size_t n) { return ::read(s, p, n); }
inline ssize_t socket_write(Socket s, const void *p, std::size_t n) { return ::write(s, p, n); }
inline void close_socket(Socket s) { if (s != kInvalidSocket) ::close(s); }
inline void shutdown_socket(Socket s) { if (s != kInvalidSocket) ::shutdown(s, SHUT_RDWR); }
inline std::string socket_error_text(int e) { return std::strerror(e); }
}
#endif
