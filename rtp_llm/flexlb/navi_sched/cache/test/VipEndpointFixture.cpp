// Test-only endpoint virtualization for a VIP SDK with fixed ports 80/8080.
// It changes neither system permissions nor the production client library.
#include <arpa/inet.h>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sys/socket.h>

extern "C" int connect(int fd, const struct sockaddr *address, socklen_t length) {
    using Connect = int (*)(int, const struct sockaddr *, socklen_t);
    static auto realConnect = reinterpret_cast<Connect>(dlsym(RTLD_NEXT, "connect"));
    const char *configuredPort = std::getenv("NAVI_CACHE_TEST_VIP_PORT");
    if (configuredPort && address && address->sa_family == AF_INET && length >= sizeof(sockaddr_in)) {
        const auto *source = reinterpret_cast<const sockaddr_in *>(address);
        const auto port = ntohs(source->sin_port);
        if (ntohl(source->sin_addr.s_addr) == 0x7f0000fb && (port == 80 || port == 8080)) {
            char *end = nullptr;
            const long fixturePort = std::strtol(configuredPort, &end, 10);
            if (end && *end == '\0' && fixturePort > 1024 && fixturePort < 65536) {
                sockaddr_in redirected = *source;
                redirected.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                redirected.sin_port = htons(static_cast<uint16_t>(fixturePort));
                return realConnect(fd, reinterpret_cast<const sockaddr *>(&redirected), sizeof(redirected));
            }
        }
    }
    return realConnect(fd, address, length);
}
