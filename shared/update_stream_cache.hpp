#pragma once
#include <zlib.h>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cstdio>
#include <cerrno>
#include <sys/stat.h>
#include <unistd.h>

namespace orion_stream_cache {
template<class Vector> uint64_t fingerprint(const Vector& edges) {
    uint64_t hash = 14695981039346656037ull;
    for (const auto& edge : edges) {
        uint64_t key = (uint64_t(edge.source) << 32) | uint64_t(edge.end);
        for (unsigned b=0; b<8; ++b) {
            hash ^= (key >> (8*b)) & 255;
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

inline void transfer(gzFile file, void* data, size_t bytes, bool write) {
    char* p = static_cast<char*>(data);
    while (bytes) {
        unsigned chunk = static_cast<unsigned>(std::min<size_t>(bytes, 16u<<20));
        int done = write ? gzwrite(file, p, chunk) : gzread(file, p, chunk);
        if (done <= 0) throw std::runtime_error("Update cache I/O failed or truncated");
        p += done;
        bytes -= static_cast<size_t>(done);
    }
}

inline std::string path(const std::string& directory, uint64_t n,
                        uint64_t batch, uint64_t seed) {
    // Names encode the fixed default R-MAT parameters, ordering protocol,
    // candidate-period repair, native 32-bit endpoints, and file version.
    return directory + "/rmat-v2-period1-a57-b19-c19-le32-v1-n" +
        std::to_string(n) + "-b" + std::to_string(batch) + "-s" +
        std::to_string(seed) + ".edges.gz";
}

template<class Vector> bool load(const std::string& name, uint64_t n,
                                uint64_t batch, uint64_t seed, Vector& edges,
                                uint64_t& hash) {
    using Edge = typename Vector::value_type;
    static_assert(sizeof(Edge)==8, "Cache requires two 32-bit endpoints");
    struct stat st;
    if (stat(name.c_str(), &st)) {
        if (errno == ENOENT) return false;
        throw std::runtime_error("Cannot inspect update cache: " + name);
    }
    gzFile f = gzopen(name.c_str(), "rb");
    if (!f) throw std::runtime_error("Cannot open update cache: " + name);
    try {
        uint64_t header[6];
        transfer(f, header, sizeof(header), false);
        if (header[0]!=0x4f52494f4e555031ull || header[1]!=n || header[2]!=batch ||
            header[3]!=seed || header[4]!=sizeof(Edge))
            throw std::runtime_error("Update cache header mismatch: " + name);
        edges.resize(batch);
        transfer(f, edges.data(), batch*sizeof(Edge), false);
        char extra;
        if (gzread(f, &extra, 1)!=0)
            throw std::runtime_error("Update cache trailing data or CRC error: " + name);
        hash = fingerprint(edges);
        if (hash!=header[5]) throw std::runtime_error("Update cache hash mismatch: " + name);
    } catch (...) { gzclose(f); throw; }
    if (gzclose(f)!=Z_OK) throw std::runtime_error("Update cache close failed: " + name);
    return true;
}

template<class Vector> void save(const std::string& name, uint64_t n,
                                uint64_t seed, const Vector& edges) {
    using Edge = typename Vector::value_type;
    static_assert(sizeof(Edge)==8, "Cache requires two 32-bit endpoints");
    const std::string temporary = name + ".tmp." + std::to_string(getpid());
    gzFile f = gzopen(temporary.c_str(), "wb1");
    if (!f) throw std::runtime_error("Cannot create update cache: " + temporary);
    try {
        uint64_t header[6] = {0x4f52494f4e555031ull, n, uint64_t(edges.size()),
                             seed, sizeof(Edge), fingerprint(edges)};
        transfer(f, header, sizeof(header), true);
        transfer(f, const_cast<Edge*>(edges.data()), edges.size()*sizeof(Edge), true);
    } catch (...) { gzclose(f); std::remove(temporary.c_str()); throw; }
    if (gzclose(f)!=Z_OK) {
        std::remove(temporary.c_str());
        throw std::runtime_error("Cannot finish update cache: " + temporary);
    }
    if (std::rename(temporary.c_str(), name.c_str())) {
        std::remove(temporary.c_str());
        throw std::runtime_error("Cannot publish update cache: " + name);
    }
}
} // namespace orion_stream_cache
