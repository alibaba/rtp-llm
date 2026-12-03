#include "rtp_llm/cpp/media_network/ContentDecoder.h"
#include "rtp_llm/cpp/media_network/MediaAddressPolicy.h"

#include <arpa/inet.h>
#include <ares.h>
#include <cerrno>
#include <poll.h>
#include <curl/curl.h>
#include <charconv>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cctype>
#include <cstring>
#include <string_view>
#include <strings.h>
#include <deque>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;
namespace {
using Clock   = std::chrono::steady_clock;
using Headers = std::map<std::string, std::string>;
using Bytes   = std::shared_ptr<const std::string>;

std::string lower(std::string s) {
    for (char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
struct ProxyRetryTarget {
    std::string origin;
    std::string address;
};

struct Failure: std::runtime_error {
    using std::runtime_error::runtime_error;

    Failure(const char* reason, ProxyRetryTarget target): std::runtime_error(reason), proxy_retry(std::move(target)) {}

    ProxyRetryTarget proxy_retry;
};
struct Policy {
    std::unordered_set<std::string>         denied;
    Headers                                 group_hosts;
    rtp_llm::media_network::BlockedNetworks blocked_networks;
    void                                    set_networks(const std::vector<std::string>& cidrs) {
        blocked_networks.set(cidrs);
    }
    std::unordered_set<std::string> regions;
    bool                            region_list = false;
    bool                            internal    = false;
    bool                            rewrite_oss = false;
    std::string                     ca;
    size_t                          range_chunk_bytes = 0;
};
struct Endpoint {
    std::string origin, host;
    size_t      start, length;
};
Endpoint endpoint(const std::string& url, const Policy& policy, bool media) {
    if (url.find_first_of("\r\n\\") != std::string::npos || url.find('\0') != std::string::npos)
        throw Failure("invalid_url");
    auto start = url.find("://");
    if (start == std::string::npos || (lower(url.substr(0, start)) != "http" && lower(url.substr(0, start)) != "https"))
        throw Failure("invalid_url");
    start += 3;
    auto end       = url.find_first_of("/?#", start);
    auto authority = url.substr(start, end - start);
    if (authority.empty() || authority.find_first_of("@% \t") != std::string::npos)
        throw Failure("invalid_url");
    auto host_end = authority.find(':');
    if (authority.front() == '[') {
        auto bracket = authority.find(']');
        if (media || bracket == std::string::npos)
            throw Failure("invalid_url");
        host_end = bracket + 1;
    }
    auto spelling = authority.substr(0, host_end);
    auto host     = lower(spelling);
    while (!host.empty() && host.back() == '.')
        host.pop_back();
    if (host.empty() || std::any_of(host.begin(), host.end(), [](unsigned char c) { return c >= 128 || c < 33; }))
        throw Failure("invalid_url");
    if (media && policy.denied.count(host))
        throw Failure("blocked");
    in_addr ip{};
    if (media && policy.internal && inet_aton(host.c_str(), &ip) && policy.blocked_networks.contains(AF_INET, &ip))
        throw Failure("blocked");
    return {lower(url.substr(0, start) + authority), host, start, spelling.size()};
}
bool ends(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}
std::string rewrite(std::string url, const Policy& policy) {
    auto e = endpoint(url, policy, true);
    if (!policy.rewrite_oss)
        return url;
    if (policy.region_list) {
        const std::string suffix = "-internal.aliyuncs.com";
        if (!ends(e.host, suffix))
            return url;
        auto label    = e.host.rfind('.', e.host.size() - suffix.size() - 1);
        label         = label == std::string::npos ? 0 : label + 1;
        auto regional = e.host.substr(label, e.host.size() - suffix.size() - label);
        if (regional.rfind("oss-", 0) == 0 && regional.substr(4).find('-') != std::string::npos
            && !policy.regions.count(regional.substr(4)))
            url.erase(e.start + e.host.size() - suffix.size(), 9);
    } else {
        for (const auto& [domain, group] : policy.group_hosts) {
            if (e.host == domain || ends(e.host, "." + domain)) {
                url.replace(e.start + e.host.size() - domain.size(), domain.size(), group);
                break;
            }
        }
    }
    return url;
}
struct Request {
    std::string method = "GET", url, proxy, cache_key, body;
    Headers     headers, proxy_headers;
    size_t      limit      = 0;
    long        connect_ms = 3000, idle_ms = 20000, budget_ms = 30000;
    int         attempts = 1;
    bool        media    = true;
};
struct Job {
    Request           req;
    Clock::time_point deadline, started, finished;
    std::atomic<bool> canceled{false}, completed{false};
    std::string       error;
    Bytes             body;
    long              status  = 0;
    bool              hit     = false;
    int               retries = 0, connect_retries = 0, proxy_attempts = 0, fallbacks = 0;

    void finish() {
        finished = Clock::now();
        req      = Request{};
        completed.store(true);
    }
};
bool is_media_redirect(long status) {
    return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
}
struct RangeMetadata {
    std::string url, etag;
    curl_off_t  length         = -1;
    bool        strip_headers  = false;
    bool        accepts_ranges = true;
};

struct Transfer {
    Job&                                            job;
    std::string                                     body;
    Clock::time_point                               last_io           = Clock::now();
    bool                                            large             = false;
    bool                                            received_response = false;
    long                                            status            = 0;
    std::string                                     content_encoding;
    bool                                            has_encoding_header      = false;
    bool                                            headers_complete         = false;
    bool                                            has_redirect_location    = false;
    bool                                            stopped_at_final_headers = false;
    size_t                                          content_length           = 0;
    std::unique_ptr<rtp_llm::media::ContentDecoder> decoder;

    RangeMetadata*          probe       = nullptr;
    const std::atomic_bool* stop_ranges = nullptr;
    std::string             expected_range, content_range, etag;
    size_t                  range_length = 0;

    void append(std::string_view bytes) {
        if (range_length && bytes.size() > range_length - body.size())
            throw Failure("invalid_range");
        if (job.req.limit && bytes.size() > job.req.limit - body.size()) {
            large = true;
            throw Failure("too_large");
        }
        body.append(bytes);
    }

    bool canceled() const {
        return job.canceled.load() || (stop_ranges && stop_ranges->load());
    }
};
size_t write_body(char* data, size_t sz, size_t n, void* ptr) noexcept {
    auto&  t     = *static_cast<Transfer*>(ptr);
    size_t count = sz * n;
    t.last_io    = Clock::now();
    if (t.range_length && (t.status != 206 || t.stop_ranges->load()))
        return 0;
    if (t.job.req.media && !t.range_length && t.status != 200)
        return count;
    try {
        if (t.decoder)
            t.decoder->write({data, count});
        else
            t.append({data, count});
    } catch (...) {
        return 0;
    }
    return count;
}
size_t read_header(char* bytes, size_t size, size_t count, void* ptr) noexcept {
    auto& transfer          = *static_cast<Transfer*>(ptr);
    transfer.last_io        = Clock::now();
    const size_t     length = size * count;
    std::string_view line(bytes, length);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
        line.remove_suffix(1);
    try {
        if (line.substr(0, 5) == "HTTP/") {
            auto index = line.find(' ');
            if (index != line.npos) {
                std::from_chars(bytes + index + 1, bytes + line.size(), transfer.status);
                transfer.received_response = transfer.status >= 200;
            }
            transfer.content_encoding.clear();
            transfer.has_encoding_header   = false;
            transfer.headers_complete      = false;
            transfer.has_redirect_location = false;
            transfer.content_length        = 0;
            transfer.decoder.reset();
            transfer.etag.clear();
            transfer.content_range.clear();
            if (transfer.probe)
                transfer.probe->accepts_ranges = true;
        } else if (transfer.probe && !transfer.headers_complete && line.size() >= 14
                   && !strncasecmp(bytes, "Accept-Ranges:", 14)) {
            const auto start = line.find_first_not_of(" \t", 14);
            if (start != line.npos) {
                const auto end                 = line.find_last_not_of(" \t");
                transfer.probe->accepts_ranges = lower(std::string(line.substr(start, end - start + 1))) != "none";
            }
        } else if ((transfer.probe || transfer.range_length) && !transfer.headers_complete && line.size() >= 5
                   && !strncasecmp(bytes, "ETag:", 5)) {
            transfer.etag = line.substr(5);
            transfer.etag.erase(0, transfer.etag.find_first_not_of(" \t"));
            transfer.etag.erase(transfer.etag.find_last_not_of(" \t") + 1);
        } else if (transfer.range_length && !transfer.headers_complete) {
            if (line.empty() && transfer.status >= 200) {
                transfer.headers_complete = true;
                if (transfer.status != 206 || transfer.content_range != transfer.expected_range)
                    return 0;
            } else if (line.size() >= 14 && !strncasecmp(bytes, "Content-Range:", 14)) {
                auto pos = line.find_first_not_of(" \t", 14);
                if (pos != line.npos)
                    transfer.content_range.append(line.substr(pos));
            } else if (line.size() >= 17 && !strncasecmp(bytes, "Content-Encoding:", 17)) {
                auto pos = line.find_first_not_of(" \t", 17);
                if (pos != line.npos && lower(std::string(line.substr(pos))) != "identity")
                    return 0;
            }
        } else if (transfer.job.req.media && !transfer.headers_complete) {
            if (line.empty()) {
                transfer.headers_complete = true;
                if (transfer.status != 200) {
                    // Curl resolves Location for redirects that exchange() can follow.
                    if (transfer.status >= 200 && !transfer.has_redirect_location) {
                        transfer.stopped_at_final_headers = true;
                        return 0;
                    }
                    return length;
                }
                if (transfer.has_encoding_header) {
                    transfer.decoder = rtp_llm::media::ContentDecoder::create(
                        lower(transfer.content_encoding),
                        [&transfer](std::string_view decoded) { transfer.append(decoded); },
                        [&transfer] {
                            if (transfer.job.canceled.load() || Clock::now() >= transfer.job.deadline)
                                throw Failure("download stopped");
                        },
                        transfer.job.req.limit);
                }
                // A compressed Content-Length describes wire bytes. The media
                // limit is enforced on the output, including for chunked bodies.
                if (!transfer.decoder && transfer.job.req.limit && transfer.content_length > transfer.job.req.limit) {
                    transfer.large = true;
                    return 0;
                }
            } else if (transfer.status != 200) {
                if (is_media_redirect(transfer.status) && line.size() > 9 && !strncasecmp(bytes, "Location:", 9)
                    && line.find_first_not_of(" \t", 9) != line.npos)
                    transfer.has_redirect_location = true;
            } else if (line.size() >= 17 && !strncasecmp(bytes, "Content-Encoding:", 17)) {
                if (transfer.has_encoding_header)
                    transfer.content_encoding += ", ";
                transfer.has_encoding_header = true;
                auto value                   = line.find_first_not_of(" \t", 17);
                if (value != line.npos)
                    transfer.content_encoding.append(line.substr(value));
            } else if (transfer.job.req.limit && line.size() >= 15 && !strncasecmp(bytes, "Content-Length:", 15)) {
                auto pos = line.find_first_not_of(" \t", 15);
                if (pos != line.npos)
                    std::from_chars(bytes + pos, bytes + line.size(), transfer.content_length);
            }
        }
    } catch (...) {
        return 0;
    }
    return length;
}
int progress(void* ptr, curl_off_t, curl_off_t, curl_off_t, curl_off_t) noexcept {
    auto& t = *static_cast<Transfer*>(ptr);
    return t.canceled() || Clock::now() >= t.job.deadline
           || Clock::now() - t.last_io >= std::chrono::milliseconds(t.job.req.idle_ms);
}
struct HeaderList {
    curl_slist* head = nullptr;
    ~HeaderList() {
        curl_slist_free_all(head);
    }
    void append(const std::string& header) {
        auto* next = curl_slist_append(head, header.c_str());
        if (!next)
            throw std::bad_alloc();
        head = next;
    }
};
bool safe_on_redirect(const std::string& name) {
    auto n = lower(name);
    return n == "user-agent" || n == "accept" || n == "accept-encoding" || n == "accept-language";
}
// c-ares owns the result until the caller takes it. Keep the callback state
// alive while channel destruction delivers any outstanding cancellation.
struct Lookup {
    bool                                                         done = false;
    std::unique_ptr<ares_addrinfo, decltype(&ares_freeaddrinfo)> result{nullptr, ares_freeaddrinfo};
};

Clock::time_point check_connect_budget(const Job& job, Clock::time_point connect_deadline) {
    if (job.canceled.load())
        throw Failure("cancelled");
    const auto now = Clock::now();
    if (now >= job.deadline)
        throw Failure("timeout");
    if (now >= connect_deadline)
        throw Failure("connect_timeout");
    return now;
}

std::vector<std::string> resolve_media_addresses(const std::string& host,
                                                 const Policy&      policy,
                                                 const Job&         job,
                                                 Clock::time_point  connect_deadline) {
    check_connect_budget(job, connect_deadline);
    Lookup       lookup;
    ares_channel raw;
    if (ares_init(&raw) != ARES_SUCCESS)
        throw Failure("dns");
    std::unique_ptr<ares_channeldata, decltype(&ares_destroy)> channel(raw, ares_destroy);
    ares_addrinfo_hints                                        hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = ARES_AI_NOSORT;
    ares_getaddrinfo(
        raw,
        host.c_str(),
        nullptr,
        &hints,
        [](void* data, int status, int, ares_addrinfo* result) {
            auto& lookup = *static_cast<Lookup*>(data);
            lookup.result.reset(result);
            if (status != ARES_SUCCESS)
                lookup.result.reset();
            lookup.done = true;
        },
        &lookup);
    while (!lookup.done) {
        const auto    now       = check_connect_budget(job, connect_deadline);
        const auto    remaining = std::chrono::ceil<std::chrono::milliseconds>(connect_deadline - now).count();
        ares_socket_t sockets[ARES_GETSOCK_MAXNUM];
        pollfd        descriptors[ARES_GETSOCK_MAXNUM];
        int           bits  = ares_getsock(raw, sockets, ARES_GETSOCK_MAXNUM);
        int           count = 0;
        for (int i = 0; i < ARES_GETSOCK_MAXNUM; ++i) {
            short events = 0;
            if (ARES_GETSOCK_READABLE(bits, i))
                events |= POLLIN;
            if (ARES_GETSOCK_WRITABLE(bits, i))
                events |= POLLOUT;
            if (events)
                descriptors[count++] = {sockets[i], events, 0};
        }
        int ready = poll(descriptors, count, static_cast<int>(std::min<int64_t>(100, remaining)));
        if (ready < 0 && errno == EINTR)
            continue;
        if (ready < 0)
            throw Failure("dns");
        if (!ready)
            ares_process_fd(raw, ARES_SOCKET_BAD, ARES_SOCKET_BAD);
        for (int i = 0; i < count && !lookup.done; ++i) {
            const auto& fd = descriptors[i];
            if (fd.revents)
                ares_process_fd(raw,
                                fd.revents & (POLLIN | POLLERR | POLLHUP) ? fd.fd : ARES_SOCKET_BAD,
                                fd.revents & POLLOUT ? fd.fd : ARES_SOCKET_BAD);
        }
    }
    check_connect_budget(job, connect_deadline);
    std::vector<std::string> addresses;
    for (auto* node = lookup.result ? lookup.result->nodes : nullptr; node; node = node->ai_next) {
        const void* address;
        if (node->ai_family == AF_INET)
            address = &reinterpret_cast<const sockaddr_in*>(node->ai_addr)->sin_addr;
        else if (node->ai_family == AF_INET6)
            address = &reinterpret_cast<const sockaddr_in6*>(node->ai_addr)->sin6_addr;
        else
            throw Failure("dns");
        if (policy.blocked_networks.contains(node->ai_family, address))
            throw Failure("blocked");
        char text[INET6_ADDRSTRLEN];
        if (!inet_ntop(node->ai_family, address, text, sizeof(text)))
            throw Failure("dns");
        addresses.emplace_back(node->ai_family == AF_INET6 ? "[" + std::string(text) + "]" : text);
    }
    if (addresses.empty())
        throw Failure("dns");
    return addresses;
}

bool trusted_oss_endpoint(const std::string& host, const Policy& policy) {
    auto under = [&host](const std::string& domain) { return host == domain || ends(host, "." + domain); };
    if (!policy.rewrite_oss)
        return false;
    if (policy.region_list) {
        for (const auto& region : policy.regions)
            if (under("oss-" + region + "-internal.aliyuncs.com") || under(region + ".oss.aliyuncs.com"))
                return true;
    } else {
        for (const auto& entry : policy.group_hosts)
            if (under(entry.second))
                return true;
    }
    return false;
}

struct ConnectionState {
    const Policy* direct_policy       = nullptr;
    bool          ready_to_send       = false;
    bool          blocked             = false;
    bool          proxy_tunnel_pinned = false;
    bool          proxy_has_alternate = false;
    std::string   proxy_address;
};

int check_connected_peer(void* user, char* ip, char*, int, int) noexcept {
    auto& check = *static_cast<ConnectionState*>(user);
    // libcurl invokes this after the proxy tunnel and TLS handshake, just before
    // sending the origin request (also for reused connections).
    check.ready_to_send = true;
    if (!check.direct_policy)
        return CURL_PREREQFUNC_OK;
    in_addr  v4{};
    in6_addr v6{};
    if (ip && inet_pton(AF_INET, ip, &v4) == 1)
        check.blocked = check.direct_policy->blocked_networks.contains(AF_INET, &v4);
    else if (ip && inet_pton(AF_INET6, ip, &v6) == 1)
        check.blocked = check.direct_policy->blocked_networks.contains(AF_INET6, &v6);
    else
        check.blocked = true;
    return check.blocked ? CURL_PREREQFUNC_ABORT : CURL_PREREQFUNC_OK;
}

// Use libcurl's exact host and effective port for the DNS cache key. Keep the
// original URL for Host, TLS verification and signed OSS requests.
std::string url_part(CURLU* url, CURLUPart part) {
    char* value = nullptr;
    if (curl_url_get(url, part, &value, CURLU_DEFAULT_PORT) != CURLUE_OK)
        throw Failure("invalid_url");
    std::unique_ptr<char, decltype(&curl_free)> owned(value, curl_free);
    return owned.get();
}

void pin_media_origin(CURL*              curl,
                      const std::string& url,
                      const Endpoint&    dest,
                      const Policy&      policy,
                      Job&               job,
                      Clock::time_point  connect_deadline,
                      bool               proxied,
                      std::string_view   failed_address,
                      HeaderList&        pins,
                      ConnectionState&   peer) {
    std::unique_ptr<CURLU, decltype(&curl_url_cleanup)> parsed(curl_url(), curl_url_cleanup);
    if (!parsed || curl_url_set(parsed.get(), CURLUPART_URL, url.c_str(), 0) != CURLUE_OK)
        throw Failure("invalid_url");
    const auto host       = url_part(parsed.get(), CURLUPART_HOST);
    const auto port       = url_part(parsed.get(), CURLUPART_PORT);
    auto       normalized = lower(host);
    while (!normalized.empty() && normalized.back() == '.')
        normalized.pop_back();
    // Only operator-selected OSS endpoints on their standard port may use
    // private addresses. Authorize the actual curl host again on every hop.
    const auto standard_port = url_part(parsed.get(), CURLUPART_SCHEME) == "https" ? "443" : "80";
    if (normalized == dest.host && port == standard_port && trusted_oss_endpoint(normalized, policy))
        return;
    // The multi handle also caches connections made for service requests.
    // Check the peer even when curl reuses an already-open direct connection.
    if (!proxied)
        peer.direct_policy = &policy;
    in_addr literal{};
    if (inet_aton(host.c_str(), &literal)) {
        if (policy.blocked_networks.contains(AF_INET, &literal))
            throw Failure("blocked");
        return;
    }
    const auto addresses = resolve_media_addresses(host, policy, job, connect_deadline);
    if (proxied) {
        // RESOLVE cannot constrain a forward proxy's DNS. CONNECT to the
        // approved numeric origin while preserving the original HTTP/TLS host.
        const auto usable  = [failed_address](std::string_view address) { return address != failed_address; };
        auto       address = std::find_if(
            addresses.begin(), addresses.end(), [&](const auto& s) { return s.front() != '[' && usable(s); });
        if (address == addresses.end())
            address = std::find_if(addresses.begin(), addresses.end(), usable);
        if (address == addresses.end())
            throw Failure("transport");
        pins.append("::" + *address + ":");
        if (curl_easy_setopt(curl, CURLOPT_CONNECT_TO, pins.head) != CURLE_OK)
            throw Failure("transport");
        peer.proxy_tunnel_pinned = true;
        peer.proxy_address       = *address;
        peer.proxy_has_alternate = std::any_of(
            addresses.begin(), addresses.end(), [&](const auto& candidate) { return candidate != *address; });
    } else {
        std::string entry = "+" + host + ":" + port + ":";
        for (const auto& address : addresses)
            entry += address + ",";
        entry.pop_back();
        pins.append(entry);
        if (curl_easy_setopt(curl, CURLOPT_RESOLVE, pins.head) != CURLE_OK)
            throw Failure("transport");
    }
}
// Only the I/O thread drives the multi handle. Workers lend it their configured
// easy handles for one transfer; the multi handle retains connections between transfers.
class CurlConnectionPool {
public:
    explicit CurlConnectionPool(long capacity): capacity_(capacity), multi_(curl_multi_init(), curl_multi_cleanup) {
        if (!multi_ || curl_multi_setopt(multi_.get(), CURLMOPT_MAXCONNECTS, capacity) != CURLM_OK)
            throw Failure("curl connection pool initialization failed");
        io_ = std::thread([this] { drive(); });
    }
    ~CurlConnectionPool() {
        stop();
    }

    std::future<CURLcode> submit(CURL* easy, Transfer& transfer) {
        std::promise<CURLcode> done;
        auto                   result = done.get_future();
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_) {
                done.set_value(CURLE_FAILED_INIT);
                return result;
            }
            pending_.push_back({easy, transfer, std::move(done)});
        }
        curl_multi_wakeup(multi_.get());
        return result;
    }

    void stop() {
        if (!io_.joinable())
            return;
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
        }
        curl_multi_wakeup(multi_.get());
        io_.join();
    }

private:
    struct Pending {
        CURL*                  easy;
        Transfer&              transfer;
        std::promise<CURLcode> done;
    };
    using Transfers = std::map<CURL*, std::promise<CURLcode>>;
    void drive() {
        Transfers active;
        for (;;) {
            int poll_ms = 60000;
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (stopping_)
                    break;
                const auto now = Clock::now();
                for (auto it = pending_.begin(); it != pending_.end();) {
                    auto& [easy, transfer, done] = *it;
                    const auto remaining =
                        std::chrono::ceil<std::chrono::milliseconds>(transfer.job.deadline - now).count();
                    if (transfer.canceled()) {
                        done.set_value(CURLE_ABORTED_BY_CALLBACK);
                    } else if (remaining <= 0) {
                        done.set_value(CURLE_OPERATION_TIMEDOUT);
                    } else if (active.size() >= capacity_) {
                        // A queued fragment still consumes its parent request's deadline.
                        poll_ms = static_cast<int>(std::min<int64_t>(poll_ms, remaining));
                        ++it;
                        continue;
                    } else {
                        transfer.last_io = now;
                        curl_easy_setopt(easy, CURLOPT_TIMEOUT_MS, static_cast<long>(remaining));
                        if (curl_multi_add_handle(multi_.get(), easy) == CURLM_OK)
                            active.emplace(easy, std::move(done));
                        else
                            done.set_value(CURLE_FAILED_INIT);
                    }
                    it = pending_.erase(it);
                }
            }
            int running = 0;
            if (curl_multi_perform(multi_.get(), &running) != CURLM_OK)
                break;
            int  remaining = 0;
            bool completed = false;
            while (auto* msg = curl_multi_info_read(multi_.get(), &remaining)) {
                if (msg->msg == CURLMSG_DONE) {
                    completed     = true;
                    auto transfer = active.extract(msg->easy_handle);
                    auto result   = msg->data.result;
                    curl_multi_remove_handle(multi_.get(), transfer.key());
                    transfer.mapped().set_value(result);
                }
            }
            if (completed)
                continue;
            if (curl_multi_poll(multi_.get(), nullptr, 0, active.empty() ? poll_ms : std::min(poll_ms, 1000), nullptr)
                != CURLM_OK)
                break;
        }

        std::lock_guard<std::mutex> lock(mu_);
        stopping_ = true;
        for (auto& [easy, result] : active) {
            curl_multi_remove_handle(multi_.get(), easy);
            result.set_value(CURLE_FAILED_INIT);
        }
        for (auto& pending : pending_)
            pending.done.set_value(CURLE_FAILED_INIT);
        pending_.clear();
    }

    size_t                                                capacity_;
    std::unique_ptr<CURLM, decltype(&curl_multi_cleanup)> multi_;
    std::mutex                                            mu_;
    std::list<Pending>                                    pending_;
    bool                                                  stopping_ = false;
    std::thread                                           io_;
};

void configure_transfer(CURL*                   curl,
                        Transfer&               transfer,
                        HeaderList&             headers,
                        HeaderList&             pins,
                        ConnectionState&        peer,
                        const Policy&           policy,
                        const std::string&      url,
                        const Endpoint&         dest,
                        const std::string&      proxy,
                        bool                    strip,
                        bool                    forward_cookie = true,
                        const ProxyRetryTarget& proxy_retry    = {}) {
    auto&       job  = transfer.job;
    const auto& req  = job.req;
    const auto  now  = check_connect_budget(job, job.deadline);
    const auto  left = std::chrono::ceil<std::chrono::milliseconds>(job.deadline - now);
    const auto  connect_deadline =
        req.connect_ms < left.count() ? now + std::chrono::milliseconds(req.connect_ms) : job.deadline;
    curl_easy_reset(curl);
    if (curl_easy_setopt(curl, CURLOPT_PREREQFUNCTION, check_connected_peer) != CURLE_OK
        || curl_easy_setopt(curl, CURLOPT_PREREQDATA, &peer) != CURLE_OK)
        throw Failure("transport");
    if (req.media && policy.internal) {
        std::string_view failed_address;
        if (dest.origin == proxy_retry.origin)
            failed_address = proxy_retry.address;
        pin_media_origin(curl, url, dest, policy, job, connect_deadline, !proxy.empty(), failed_address, pins, peer);
    }
    for (const auto& [name, value] : (proxy.empty() ? req.headers : req.proxy_headers)) {
        if (name.empty() || name.find_first_of(" :\r\n\t") != std::string::npos || name.find('\0') != std::string::npos
            || value.find_first_of("\r\n") != std::string::npos || value.find('\0') != std::string::npos)
            throw Failure("invalid_header");
        if ((transfer.probe || transfer.range_length) && lower(name) == "accept-encoding")
            continue;
        if ((forward_cookie || lower(name) != "cookie") && (!strip || safe_on_redirect(name)))
            headers.append(name + ": " + value);
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    if (req.media) {
        curl_easy_setopt(curl, CURLOPT_HAPPY_EYEBALLS_TIMEOUT_MS, 150L);
        curl_easy_setopt(curl, CURLOPT_COOKIEFILE, "");
        // Let curl finish a redirect at the headers. Authorize every next hop here.
        if (curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 0L) != CURLE_OK
            || curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L) != CURLE_OK)
            throw Failure("transport");
    }
    curl_easy_setopt(curl, CURLOPT_PROXY, proxy.c_str());
    if (!proxy.empty()) {
        curl_easy_setopt(curl, CURLOPT_NOPROXY, "");
        if (curl_easy_setopt(curl, CURLOPT_SUPPRESS_CONNECT_HEADERS, 1L) != CURLE_OK)
            throw Failure("transport");
    }
    if (!policy.ca.empty())
        curl_easy_setopt(curl, CURLOPT_CAINFO, policy.ca.c_str());
    const auto before_transfer = check_connect_budget(job, connect_deadline);
    curl_easy_setopt(
        curl,
        CURLOPT_CONNECTTIMEOUT_MS,
        static_cast<long>(std::chrono::ceil<std::chrono::milliseconds>(connect_deadline - before_transfer).count()));
    curl_easy_setopt(
        curl,
        CURLOPT_TIMEOUT_MS,
        static_cast<long>(std::chrono::ceil<std::chrono::milliseconds>(job.deadline - before_transfer).count()));
    if (transfer.probe || transfer.range_length) {
        curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "identity");
    } else {
        curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, req.media ? "gzip, deflate, br, zstd" : "");
    }
    if (req.media)
        curl_easy_setopt(curl, CURLOPT_HTTP_CONTENT_DECODING, 0L);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers.head);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_body);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &transfer);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, read_header);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &transfer);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, progress);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &transfer);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    if (transfer.probe) {
        curl_easy_setopt(curl, CURLOPT_NOBODY, 1L);
    } else if (req.method != "GET") {
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(req.body.size()));
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, req.body.data());
        curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, req.method.c_str());
    }
}

void exchange(CurlConnectionPool&     connections,
              CURL*                   curl,
              Job&                    job,
              const Policy&           policy,
              const std::string&      proxy,
              const ProxyRetryTarget& proxy_retry,
              RangeMetadata*          probe = nullptr) {
    auto&       req   = job.req;
    std::string url   = req.media ? rewrite(req.url, policy) : req.url;
    const auto  first = endpoint(url, policy, req.media);
    bool        strip = false;
    for (int hop = 0; hop <= 30; ++hop) {
        auto dest = endpoint(url, policy, req.media);
        strip     = strip || dest.origin != first.origin;
        Transfer transfer{job};
        transfer.probe = probe;
        HeaderList      headers, pins;
        ConnectionState peer;
        configure_transfer(curl, transfer, headers, pins, peer, policy, url, dest, proxy, strip, hop == 0, proxy_retry);
        auto rc = connections.submit(curl, transfer).get();
        if (peer.blocked)
            throw Failure("blocked");
        if (job.canceled.load())
            throw Failure("cancelled");
        if (transfer.large)
            throw Failure("too_large");
        if (rc == CURLE_WRITE_ERROR && transfer.stopped_at_final_headers) {
            job.status = transfer.status;
            job.body.reset();
            return;
        }
        if (rc != CURLE_OK && !(req.media && rc == CURLE_TOO_MANY_REDIRECTS)) {
            const auto now = Clock::now();
            // Curl uses whole milliseconds. Do not start another transfer when
            // it times out with less than one millisecond of total budget left.
            if (job.deadline - now < std::chrono::milliseconds(1))
                throw Failure("timeout");
            long connect_status = 0;
            if (req.media && !proxy.empty())
                curl_easy_getinfo(curl, CURLINFO_HTTP_CONNECTCODE, &connect_status);
            const bool idle_timeout =
                rc == CURLE_ABORTED_BY_CALLBACK && now - transfer.last_io >= std::chrono::milliseconds(req.idle_ms);
            if (rc == CURLE_OPERATION_TIMEDOUT || idle_timeout) {
                if (peer.ready_to_send || transfer.received_response)
                    throw Failure("timeout");
                if (proxy.empty() && req.media) {
                    // Direct TLS stalls after TCP use the caller's explicit
                    // attempt count. Pre-TCP stalls keep the connect retry budget.
                    curl_off_t connected  = 0;
                    char*      primary_ip = nullptr;
                    curl_easy_getinfo(curl, CURLINFO_CONNECT_TIME_T, &connected);
                    curl_easy_getinfo(curl, CURLINFO_PRIMARY_IP, &primary_ip);
                    if (connected != 0 || (primary_ip && *primary_ip))
                        throw Failure("handshake_timeout");
                }
                // A timeout before the proxy accepts CONNECT is not evidence
                // that the selected origin is unreachable.
                if (peer.proxy_has_alternate && connect_status >= 200 && connect_status < 300)
                    throw Failure("connect_timeout", {dest.origin, peer.proxy_address});
                throw Failure("connect_timeout");
            }
            if (rc == CURLE_URL_MALFORMAT || rc == CURLE_UNSUPPORTED_PROTOCOL)
                throw Failure("invalid_url");
            if (rc == CURLE_COULDNT_RESOLVE_HOST && req.media && policy.internal)
                throw Failure("dns");
            const bool pending_pinned_origin =
                peer.proxy_tunnel_pinned && !peer.ready_to_send && !transfer.received_response;
            const bool origin_connect_failed =
                connect_status >= 200 && connect_status < 300
                && (rc == CURLE_COULDNT_CONNECT || rc == CURLE_SSL_CONNECT_ERROR || rc == CURLE_RECV_ERROR
                    || rc == CURLE_SEND_ERROR || rc == CURLE_GOT_NOTHING);
            if (pending_pinned_origin && (connect_status >= 300 || origin_connect_failed)) {
                if (peer.proxy_has_alternate
                    && (origin_connect_failed || connect_status == 502 || connect_status == 503
                        || connect_status == 504))
                    throw Failure("transport", {dest.origin, peer.proxy_address});
                // Direct fallback checks the address policy again before connecting.
                throw Failure("transport");
            }
            if (transfer.received_response || connect_status >= 200)
                throw Failure("body_transport");
            throw Failure("transport");
        }
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &job.status);
        if (req.media && is_media_redirect(job.status)) {
            char* redirect = nullptr;
            curl_easy_getinfo(curl, CURLINFO_REDIRECT_URL, &redirect);
            if (redirect) {
                url = redirect;
                continue;
            }
        }
        if (probe) {
            probe->url           = url;
            probe->strip_headers = strip;
            probe->etag          = std::move(transfer.etag);
            if (!transfer.has_encoding_header || lower(transfer.content_encoding) == "identity")
                curl_easy_getinfo(curl, CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &probe->length);
            return;
        }
        if (transfer.decoder) {
            try {
                transfer.decoder->finish();
            } catch (const std::exception&) {
                throw Failure("body_transport");
            }
        }
        job.body = std::make_shared<const std::string>(std::move(transfer.body));
        return;
    }
    throw Failure("redirect_limit");
}

// The I/O loop owns each easy handle until its completion future is ready.
struct RangePart {
    explicit RangePart(Job& job): transfer{job} {
        if (!curl)
            throw Failure("curl initialization failed");
    }
    ~RangePart() {
        if (done.valid())
            done.wait();
    }
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl{curl_easy_init(), curl_easy_cleanup};
    Transfer                                            transfer;
    HeaderList                                          headers, pins;
    ConnectionState                                     peer;
    std::future<CURLcode>                               done;
};

bool strong_etag(const std::string& tag) {
    return tag.size() >= 2 && tag.front() == '"' && tag.back() == '"'
           && std::all_of(
               tag.begin() + 1, tag.end() - 1, [](unsigned char c) { return c != '"' && c > 0x20 && c != 0x7f; });
}

class Network {
public:
    Network(int workers, size_t capacity, Policy policy): capacity_(capacity), policy_(std::move(policy)) {
        if (workers < 1)
            throw std::invalid_argument("expected at least one network worker");
        static const auto init = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (init != CURLE_OK)
            throw Failure("curl initialization failed");
        connections_ = std::make_unique<CurlConnectionPool>(workers);
        try {
            for (int i = 0; i < workers; ++i)
                workers_.emplace_back([this] { work(); });
        } catch (...) {
            close();
            throw;
        }
    }
    ~Network() {
        close();
    }
    std::shared_ptr<Job> submit(Request req) {
        if (req.attempts < 1 || req.attempts > 3 || req.connect_ms <= 0 || req.idle_ms <= 0
            || (req.media ? req.method != "GET" : (req.method != "GET" && req.method != "POST" && req.method != "PUT")))
            throw std::invalid_argument("invalid network request options");
        auto job      = std::make_shared<Job>();
        job->started  = Clock::now();
        job->deadline = job->started + std::chrono::milliseconds(req.budget_ms);
        job->req      = std::move(req);
        bool ready;
        try {
            if (Clock::now() >= job->deadline)
                throw Failure("timeout");
            if (job->req.media)
                endpoint(rewrite(job->req.url, policy_), policy_, true);
            ready = cached(*job);
        } catch (const Failure& e) {
            job->error = e.what();
            ready      = true;
        }
        if (ready)
            job->finish();
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (closed_)
                throw Failure("network is closed");
            if (ready) {
                done_.push_back(job);
                done_cv_.notify_one();
                return job;
            }
            if (queue_.size() >= 4096)
                throw Failure("network queue full");
            queue_.push_back(job);
        }
        cv_.notify_one();
        return job;
    }
    std::shared_ptr<Job> next() {
        std::unique_lock<std::mutex> lock(mu_);
        done_cv_.wait(lock, [this] { return !done_.empty() || (closed_ && active_ == 0 && queue_.empty()); });
        if (done_.empty())
            return {};
        auto job = done_.front();
        done_.pop_front();
        return job;
    }
    void close() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (closed_)
                return;
            closed_ = true;
            for (const auto& job : queue_)
                job->canceled = true;
            for (const auto& job : running_)
                job->canceled = true;
        }
        cv_.notify_all();
        backoff_cv_.notify_all();
        connections_->stop();
        for (auto& worker : workers_)
            if (worker.joinable())
                worker.join();
        connections_.reset();
        done_cv_.notify_all();
    }

private:
    using Entry = std::pair<std::string, Bytes>;
    bool cached(Job& job) {
        if (!capacity_ || job.req.cache_key.empty())
            return false;
        std::lock_guard<std::mutex> lock(cache_mu_);
        auto                        it = entries_.find(job.req.cache_key);
        if (it == entries_.end())
            return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        job.hit  = true;
        job.body = it->second->second;
        if (job.req.limit && job.body->size() > job.req.limit)
            throw Failure("too_large");
        job.status = 200;
        return true;
    }
    void remember(const Job& job) {
        if (!capacity_ || job.req.cache_key.empty() || job.status != 200)
            return;
        std::lock_guard<std::mutex> lock(cache_mu_);
        if (entries_.count(job.req.cache_key))
            return;
        lru_.emplace_front(job.req.cache_key, job.body);
        entries_.emplace(lru_.front().first, lru_.begin());
        if (entries_.size() > capacity_) {
            entries_.erase(lru_.back().first);
            lru_.pop_back();
        }
    }
    bool read_ranges(Job& job, const RangeMetadata& meta, const std::string& proxy) {
        const auto                             dest   = endpoint(meta.url, policy_, true);
        const size_t                           total  = static_cast<size_t>(meta.length);
        const size_t                           window = std::min<size_t>(8, workers_.size());
        std::atomic_bool                       stop{false};
        std::deque<std::unique_ptr<RangePart>> pending;
        std::string                            body;
        size_t                                 next = 0;
        try {
            while (next < total || !pending.empty()) {
                while (next < total && pending.size() < window) {
                    auto&        part            = *pending.emplace_back(std::make_unique<RangePart>(job));
                    const size_t length          = std::min(policy_.range_chunk_bytes, total - next);
                    const auto   interval        = std::to_string(next) + "-" + std::to_string(next + length - 1);
                    part.transfer.range_length   = length;
                    part.transfer.expected_range = "bytes " + interval + "/" + std::to_string(total);
                    part.transfer.stop_ranges    = &stop;
                    part.headers.append("Range: bytes=" + interval);
                    part.headers.append("If-Match: " + meta.etag);
                    // HEAD already authorized this exact URL. A range redirect triggers
                    // a normal GET, which validates every hop and filters its headers.
                    configure_transfer(part.curl.get(),
                                       part.transfer,
                                       part.headers,
                                       part.pins,
                                       part.peer,
                                       policy_,
                                       meta.url,
                                       dest,
                                       proxy,
                                       meta.strip_headers);
                    part.done = connections_->submit(part.curl.get(), part.transfer);
                    next += length;
                }
                auto&      part     = *pending.front();
                auto&      response = part.transfer;
                const auto rc       = part.done.get();
                if (part.peer.blocked)
                    throw Failure("blocked");
                if (rc != CURLE_OK || response.status != 206 || !response.headers_complete
                    || response.body.size() != response.range_length
                    || (!response.etag.empty() && response.etag != meta.etag)) {
                    stop = true;
                    return false;
                }
                body.append(response.body);
                pending.pop_front();
            }
        } catch (...) {
            stop = true;
            throw;
        }
        job.body   = std::make_shared<const std::string>(std::move(body));
        job.status = 200;
        return true;
    }

    void download(CURL* curl, Job& job, const std::string& proxy, const ProxyRetryTarget& proxy_retry) {
        if (job.req.media && policy_.range_chunk_bytes) {
            const auto& headers     = proxy.empty() ? job.req.headers : job.req.proxy_headers;
            const bool  conditional = std::any_of(headers.begin(), headers.end(), [](const auto& header) {
                auto name = lower(header.first);
                return name == "range" || name.rfind("if-", 0) == 0;
            });
            if (!conditional) {
                RangeMetadata meta;
                try {
                    exchange(*connections_, curl, job, policy_, proxy, proxy_retry, &meta);
                } catch (const Failure& e) {
                    const std::string reason = e.what();
                    if (reason != "transport" && reason != "body_transport" && reason != "timeout"
                        && reason != "connect_timeout")
                        throw;
                    // Some GET-only endpoints close a HEAD without a response.
                }
                if (job.status == 200 && meta.accepts_ranges && meta.length > 0
                    && static_cast<uint64_t>(meta.length) > policy_.range_chunk_bytes && strong_etag(meta.etag)) {
                    if (job.req.limit && static_cast<uint64_t>(meta.length) > job.req.limit)
                        throw Failure("too_large");
                    if (read_ranges(job, meta, proxy))
                        return;
                }
            }
        }
        exchange(*connections_, curl, job, policy_, proxy, proxy_retry);
    }

    void run(CURL* curl, Job& job) {
        const auto&      req       = job.req;
        bool             use_proxy = !req.proxy.empty();
        ProxyRetryTarget proxy_retry;
        // Generic media only retries connect timeouts by default. Proxy fallback
        // and status/transport retries all consume the same transfer budget.
        const int max_attempts = req.media ? 3 : std::max(req.attempts, use_proxy ? 2 : 1);
        for (int attempt = 1;; ++attempt) {
            if (job.canceled.load())
                throw Failure("cancelled");
            if (job.deadline - Clock::now() < std::chrono::milliseconds(1))
                throw Failure("timeout");
            // Another worker may have populated the LRU after submit().
            if (attempt == 1 && cached(job))
                return;
            try {
                if (use_proxy)
                    ++job.proxy_attempts;
                download(curl, job, use_proxy ? req.proxy : "", proxy_retry);
                const bool transient = req.media
                                       && (job.status == 408 || job.status == 429 || job.status == 500
                                           || job.status == 502 || job.status == 503 || job.status == 504);
                if (!transient || attempt >= req.attempts) {
                    remember(job);
                    return;
                }
            } catch (const Failure& e) {
                const std::string_view reason          = e.what();
                const bool             connect_timeout = reason == "connect_timeout";
                if (use_proxy && attempt < max_attempts && (reason == "transport" || connect_timeout)) {
                    if (attempt + 1 < max_attempts && !e.proxy_retry.address.empty()) {
                        proxy_retry = e.proxy_retry;
                    } else {
                        use_proxy   = false;
                        proxy_retry = {};
                        ++job.fallbacks;
                    }
                    if (connect_timeout)
                        ++job.connect_retries;
                    continue;
                }
                if (req.media && (connect_timeout || reason == "handshake_timeout")) {
                    const int limit = connect_timeout ? max_attempts : req.attempts;
                    if (attempt >= limit)
                        throw Failure("timeout");
                    ++job.connect_retries;
                    continue;
                }
                if (connect_timeout && attempt >= req.attempts)
                    throw Failure("timeout");
                if (attempt >= req.attempts
                    || !(connect_timeout || reason == "transport" || reason == "timeout" || reason == "body_transport"
                         || reason == "dns"))
                    throw;
            }
            if (job.deadline - Clock::now() < std::chrono::milliseconds(1))
                throw Failure("timeout");
            ++job.retries;
            std::unique_lock<std::mutex> lock(mu_);
            backoff_cv_.wait_until(
                lock,
                std::min(job.deadline, Clock::now() + std::chrono::milliseconds(200 * (1 << (attempt - 1)))),
                [&job] { return job.canceled.load(); });
        }
    }
    void work() {
        std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), curl_easy_cleanup);
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this] { return closed_ || !queue_.empty(); });
                if (queue_.empty())
                    return;
                job = std::move(queue_.front());
                queue_.pop_front();
                running_.insert(job);
                ++active_;
            }
            try {
                if (!curl)
                    throw Failure("curl initialization failed");
                // easy_reset preserves cookies. A worker reuses the handle, so
                // start each independent request with a fresh cookie jar.
                curl_easy_setopt(curl.get(), CURLOPT_COOKIELIST, "ALL");
                run(curl.get(), *job);
            } catch (const std::exception& e) {
                job->error = e.what();
            }
            job->finish();
            {
                std::lock_guard<std::mutex> lock(mu_);
                running_.erase(job);
                --active_;
                done_.push_back(std::move(job));
            }
            done_cv_.notify_one();
        }
    }
    size_t                                                      capacity_, active_ = 0;
    Policy                                                      policy_;
    bool                                                        closed_ = false;
    std::mutex                                                  mu_, cache_mu_;
    std::condition_variable                                     cv_, done_cv_, backoff_cv_;
    std::deque<std::shared_ptr<Job>>                            queue_, done_;
    std::unordered_set<std::shared_ptr<Job>>                    running_;
    std::unique_ptr<CurlConnectionPool>                         connections_;
    std::vector<std::thread>                                    workers_;
    std::list<Entry>                                            lru_;
    std::unordered_map<std::string, std::list<Entry>::iterator> entries_;
};
}  // namespace

PYBIND11_MODULE(_media_network, m) {
    py::class_<Policy>(m, "Policy")
        .def(py::init<>())
        .def("set_networks", &Policy::set_networks)
        .def_readwrite("denied", &Policy::denied)
        .def_readwrite("group_hosts", &Policy::group_hosts)
        .def_readwrite("regions", &Policy::regions)
        .def_readwrite("region_list", &Policy::region_list)
        .def_readwrite("internal", &Policy::internal)
        .def_readwrite("rewrite_oss", &Policy::rewrite_oss)
        .def_readwrite("ca", &Policy::ca)
        .def_readwrite("range_chunk_bytes", &Policy::range_chunk_bytes);
    py::class_<Request>(m, "Request")
        .def(py::init<>())
        .def_readwrite("url", &Request::url)
        .def_readwrite("method", &Request::method)
        .def_readwrite("headers", &Request::headers)
        .def_readwrite("proxy", &Request::proxy)
        .def_readwrite("proxy_headers", &Request::proxy_headers)
        .def_readwrite("cache_key", &Request::cache_key)
        .def("set_body",
             [](Request& req, py::bytes bytes) {
                 char*      data;
                 Py_ssize_t length;
                 if (PyBytes_AsStringAndSize(bytes.ptr(), &data, &length))
                     throw py::error_already_set();
                 std::string owned;
                 {
                     py::gil_scoped_release unlocked;
                     owned.assign(data, length);
                 }
                 req.body = std::move(owned);
             })
        .def_readwrite("limit", &Request::limit)
        .def_readwrite("connect_ms", &Request::connect_ms)
        .def_readwrite("idle_ms", &Request::idle_ms)
        .def_readwrite("budget_ms", &Request::budget_ms)
        .def_readwrite("attempts", &Request::attempts)
        .def_readwrite("media", &Request::media);
    py::class_<Job, std::shared_ptr<Job>>(m, "Job")
        .def("cancel", [](Job& j) { j.canceled = true; })
        .def("result", [](const Job& j) {
            if (!j.completed.load())
                throw std::logic_error("transfer still in progress");
            size_t size   = j.body && j.error.empty() ? j.body->size() : 0;
            auto*  buffer = PyBytes_FromStringAndSize(nullptr, size);
            if (!buffer)
                throw py::error_already_set();
            auto bytes = py::reinterpret_steal<py::bytes>(buffer);
            if (size) {
                char* destination = PyBytes_AS_STRING(buffer);
                if (size >= 65536) {
                    py::gil_scoped_release unlock;
                    std::memcpy(destination, j.body->data(), size);
                } else {
                    std::memcpy(destination, j.body->data(), size);
                }
            }
            return py::make_tuple(j.status,
                                  j.error,
                                  std::move(bytes),
                                  j.hit,
                                  j.retries,
                                  py::make_tuple(j.proxy_attempts, j.fallbacks, j.connect_retries),
                                  std::chrono::duration<double, std::milli>(j.finished - j.started).count());
        });
    py::class_<Network>(m, "Network")
        .def(py::init<int, size_t, Policy>())
        .def("submit", [](Network& net, Request& req) { return net.submit(std::move(req)); })
        .def("next", &Network::next, py::call_guard<py::gil_scoped_release>())
        .def("close", &Network::close, py::call_guard<py::gil_scoped_release>());
}
