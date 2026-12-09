// Warm in-memory codec timing harness for upstream libmisa77.a.
// Emits the exact same JSON schema as `misa77 bench-raw`.

#include "misa77/misa77.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "bench_raw: failed to open %s\n", path);
        std::exit(2);
    }
    const auto sz = f.tellg();
    if (sz < 0) {
        std::fprintf(stderr, "bench_raw: failed to stat %s\n", path);
        std::exit(2);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        std::fprintf(stderr, "bench_raw: failed to read %s\n", path);
        std::exit(2);
    }
    return buf;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <impl_name> <raw> <plain> [passes] [min_pass_ms] [encode_level]\n", argv[0]);
        return 2;
    }
    const char* impl_name = argv[1];
    const bool encode = argc >= 7;
    misa77::config cfg;
    if (encode) {
        char* end = nullptr;
        const auto level = std::strtol(argv[6], &end, 10);
        if (end == argv[6] || *end != '\0' || level < 1 || level > 13 ||
            !misa77::config::valid_level(static_cast<int>(level))) {
            std::fprintf(stderr, "bench_raw: invalid encode level\n");
            return 2;
        }
        cfg.level = static_cast<int8_t>(level);
    }
    const auto plain = read_file(argv[3]);
    auto raw = encode ? std::vector<uint8_t>(misa77::compress_bound(plain.size(), cfg), 0xA5)
                      : read_file(argv[2]);
    const size_t passes = argc >= 5 ? std::max<size_t>(1, std::strtoull(argv[4], nullptr, 10)) : 5;
    const uint64_t min_pass_ms = argc >= 6 ? std::max<uint64_t>(1, std::strtoull(argv[5], nullptr, 10)) : 25;

    const auto compress = [&] {
        return misa77::compress(plain.data(), plain.size(), raw.data(), raw.size(), cfg);
    };
    const uint64_t compressed_bytes = encode ? compress() : raw.size();
    if (compressed_bytes < 8 || compressed_bytes > raw.size()) {
        std::fprintf(stderr, "bench_raw: invalid raw stream length\n");
        return 2;
    }
    const uint64_t n = misa77::decompressed_size(raw.data());
    if (n != static_cast<uint64_t>(plain.size())) {
        std::fprintf(stderr, "bench_raw: header len mismatch\n");
        return 2;
    }
    // misa77::decompress returns 0 both for empty-stream success and on failure,
    // so validate the bare 8-byte empty-stream shape explicitly when n == 0.
    if (n == 0 && compressed_bytes != 8) {
        std::fprintf(stderr, "bench_raw: invalid empty stream length\n");
        return 2;
    }

    const uint64_t bound = misa77::decompressed_buffer_bound(n);
    std::vector<uint8_t> dst(static_cast<size_t>(std::max<uint64_t>(1, bound)), 0xA5);
    const auto decompress = [&] {
        return misa77::decompress(raw.data(), compressed_bytes, dst.data(), bound);
    };
    const uint64_t written = decompress();
    if (written != n || (n > 0 && std::memcmp(dst.data(), plain.data(), static_cast<size_t>(n)) != 0)) {
        std::fprintf(stderr, "bench_raw: pre-timing verification failed\n");
        return 1;
    }

    bool has_ref_match = false;
    bool matches_reference = false;
    if (encode) {
        std::ifstream ref_f(argv[2], std::ios::binary | std::ios::ate);
        if (ref_f) {
            const auto ref_sz = ref_f.tellg();
            if (ref_sz >= 0) {
                std::vector<uint8_t> ref_raw(static_cast<size_t>(ref_sz));
                ref_f.seekg(0);
                if (ref_sz == 0 || ref_f.read(reinterpret_cast<char*>(ref_raw.data()), ref_sz)) {
                    has_ref_match = true;
                    matches_reference =
                        (compressed_bytes == ref_raw.size()) &&
                        (compressed_bytes == 0 ||
                         std::memcmp(raw.data(), ref_raw.data(), static_cast<size_t>(compressed_bytes)) == 0);
                }
            }
        }
    }

    const auto run_once = [&] {
        return encode ? (compress() ^ compressed_bytes) : (decompress() ^ n);
    };
    using clock = std::chrono::steady_clock;
    const uint64_t target_ns = min_pass_ms * 1000000ULL;
    size_t reps = 1;
    volatile uint64_t sink = 0;

    while (true) {
        const auto t0 = clock::now();
        uint64_t mismatch = 0;
        for (size_t i = 0; i < reps; ++i) {
            mismatch |= run_once();
        }
        const uint64_t elapsed =
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t0).count());
        sink ^= mismatch;
        if (mismatch != 0) {
            std::fprintf(stderr, "bench_raw: codec return mismatch during calibration\n");
            return 1;
        }
        if (elapsed >= target_ns || reps >= 1000000) {
            break;
        }
        if (elapsed == 0) {
            reps = std::min<size_t>(1000000, reps * 8);
        } else {
            const double scaled_d =
                (static_cast<double>(reps) * static_cast<double>(target_ns)) / static_cast<double>(elapsed);
            const size_t scaled = scaled_d >= 1000000.0 ? 1000000 : static_cast<size_t>(scaled_d);
            reps = std::min<size_t>(1000000, std::min(reps * 8, std::max(reps + 1, scaled)));
        }
    }

    std::vector<uint64_t> pass_ns;
    pass_ns.reserve(passes);
    for (size_t p = 0; p < passes; ++p) {
        const auto t0 = clock::now();
        uint64_t mismatch = 0;
        for (size_t i = 0; i < reps; ++i) {
            mismatch |= run_once();
        }
        const uint64_t elapsed =
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t0).count());
        sink ^= mismatch;
        if (mismatch != 0) {
            std::fprintf(stderr, "bench_raw: codec return mismatch during timing\n");
            return 1;
        }
        pass_ns.push_back(std::max<uint64_t>(1, elapsed / reps));
    }

    auto sorted = pass_ns;
    std::sort(sorted.begin(), sorted.end());
    const uint64_t median_ns = sorted[sorted.size() / 2];
    const uint64_t min_ns = sorted.front();
    const uint64_t max_ns = sorted.back();
    const double median_mb_s =
        plain.empty() ? 0.0 : (static_cast<double>(plain.size()) / static_cast<double>(median_ns)) * 1000.0;

    std::printf("{\"impl_name\":\"%s\",\"plain_bytes\":%zu,\"compressed_bytes\":%zu",
                impl_name, plain.size(), static_cast<size_t>(compressed_bytes));
    if (has_ref_match) {
        std::printf(",\"matches_reference\":%s", matches_reference ? "true" : "false");
    }
    std::printf(",\"reps_per_pass\":%zu,\"pass_ns\":[", reps);
    for (size_t i = 0; i < pass_ns.size(); ++i) {
        std::printf("%s%llu", i ? "," : "", static_cast<unsigned long long>(pass_ns[i]));
    }
    std::printf("],\"median_ns\":%llu,\"min_ns\":%llu,\"max_ns\":%llu,\"median_mb_s\":%.3f}\n",
                static_cast<unsigned long long>(median_ns),
                static_cast<unsigned long long>(min_ns),
                static_cast<unsigned long long>(max_ns),
                median_mb_s);
    (void)sink;
    return 0;
}
