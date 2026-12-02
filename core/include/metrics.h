// Minimal Pushgateway client (header only, POSIX sockets, no dependencies).
// Usage on each rank, every progress window:
//   nbody::pushMetrics("pushgateway", 9091, "nbody", rank, {
//       {"nbody_step_seconds", stepS}, {"nbody_compute_seconds", cS}, {"nbody_comm_seconds", mS},
//       {"nbody_particles_owned", (double)count}, {"nbody_interactions_per_second", ips},
//       {"nbody_imbalance", imb}, {"nbody_last_checkpoint_timestamp_seconds", ckptTs}});
// Failures are silent so monitoring can never stop a simulation.
#pragma once
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace nbody {

inline bool pushMetrics(const std::string& host, int port, const std::string& job, int rank,
                        const std::vector<std::pair<std::string, double>>& metrics)
{
    std::string body;
    char line[256];
    for(const auto& m : metrics)
    {
        snprintf(line, sizeof line, "# TYPE %s gauge\n%s %.9g\n", m.first.c_str(), m.first.c_str(), m.second);
        body += line;
    }
    std::string path = "/metrics/job/" + job + "/rank/" + std::to_string(rank);
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: " + host + "\r\nContent-Type: text/plain\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;

    addrinfo hints{}, *res = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    if(getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) return false;
    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    bool ok = false;
    if(fd >= 0)
    {
        timeval tv{1, 0};
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        if(connect(fd, res->ai_addr, res->ai_addrlen) == 0 &&
           send(fd, req.data(), req.size(), 0) == (ssize_t)req.size())
        {
            char buf[64];
            ok = recv(fd, buf, sizeof buf, 0) > 0;
        }
        close(fd);
    }
    freeaddrinfo(res);
    return ok;
}

} // namespace nbody
