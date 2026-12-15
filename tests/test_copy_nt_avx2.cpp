// Host unit test for llama_copy_nt_avx2 / llama_copy_nt_avx2_raw (patches/0050).
// Covers aligned and misaligned destination offsets, sizes < 4096 and >= 4096,
// and non-multiple-of-32/128 tails against std::memcpy reference.
#include "llama-impl.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    const size_t max_len = 70000;
    std::vector<uint8_t> src(max_len + 128);
    std::vector<uint8_t> dst(max_len + 256);
    std::vector<uint8_t> ref(max_len + 256);

    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t) ((i * 131u + 17u) & 0xffu);
    }

    const size_t sizes[]   = { 0, 1, 7, 31, 32, 33, 127, 128, 129, 4095, 4096, 4097, 8199, 65537 };
    const size_t dst_mis[] = { 0, 1, 7, 15, 16, 31, 32, 63 };
    const size_t src_mis[] = { 0, 3, 17, 31 };

    size_t cases = 0;
    for (size_t dm : dst_mis) {
        for (size_t sm : src_mis) {
            for (size_t len : sizes) {
                std::memset(dst.data(), 0xA5, dst.size());
                std::memset(ref.data(), 0xA5, ref.size());

                const size_t guard = 64;
                llama_copy_nt_avx2(dst.data() + guard + dm, src.data() + sm, len);
                std::memcpy(ref.data() + guard + dm, src.data() + sm, len);

                assert(std::memcmp(dst.data(), ref.data(), guard + dm + len + 64) == 0);

                // Also test raw + explicit sfence with nt=true and nt=false
                std::memset(dst.data(), 0x5A, dst.size());
                std::memset(ref.data(), 0x5A, ref.size());
                llama_copy_nt_avx2_raw(dst.data() + guard + dm, src.data() + sm, len, (cases & 1u) != 0);
                llama_sfence();
                std::memcpy(ref.data() + guard + dm, src.data() + sm, len);
                assert(std::memcmp(dst.data(), ref.data(), guard + dm + len + 64) == 0);
                ++cases;
            }
        }
    }

    std::printf("test_copy_nt_avx2: %zu cases passed\n", cases);
    return 0;
}
