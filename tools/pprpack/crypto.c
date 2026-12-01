#include "crypto.h"

#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <wmmintrin.h>
#include <nmmintrin.h>
#endif

static inline uint64_t rotl64(uint64_t x, unsigned n) {
    return (x << n) | (x >> (64u - n));
}

static inline uint64_t rotr64(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64u - n));
}

static inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint32_t load_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static inline void store_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v);
}

static inline uint64_t load_le64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline void store_le64(uint8_t *p, uint64_t v) {
    memcpy(p, &v, 8);
}

/* ================================================================ SHA3-256 */

static const uint64_t KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

static const unsigned KECCAK_ROTC[24] = {
    1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
    27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44
};

static const unsigned KECCAK_PILN[24] = {
    10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
    15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1
};

static void keccak_f1600(uint64_t st[25]) {
    uint64_t bc[5];
    for (int r = 0; r < 24; r++) {
        for (int i = 0; i < 5; i++) {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for (int i = 0; i < 5; i++) {
            uint64_t t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) {
                st[j + i] ^= t;
            }
        }
        uint64_t t = st[1];
        for (int i = 0; i < 24; i++) {
            unsigned j = KECCAK_PILN[i];
            bc[0] = st[j];
            st[j] = rotl64(t, KECCAK_ROTC[i]);
            t = bc[0];
        }
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; i++) bc[i] = st[j + i];
            for (int i = 0; i < 5; i++) {
                st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
        }
        st[0] ^= KECCAK_RC[r];
    }
}

void ppr_sha3_init(ppr_sha3_ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
}

void ppr_sha3_update(ppr_sha3_ctx *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint8_t *stb = (uint8_t *)ctx->st;
    const size_t rate = 136;

    if (ctx->pos > 0) {
        size_t take = rate - ctx->pos;
        if (take > len) take = len;
        for (size_t i = 0; i < take; i++) stb[ctx->pos + i] ^= p[i];
        ctx->pos += take;
        p += take;
        len -= take;
        if (ctx->pos == rate) {
            keccak_f1600(ctx->st);
            ctx->pos = 0;
        }
    }
    while (len >= rate) {
        for (size_t i = 0; i < 17; i++) {
            ctx->st[i] ^= load_le64(p + i * 8);
        }
        keccak_f1600(ctx->st);
        p += rate;
        len -= rate;
    }
    for (size_t i = 0; i < len; i++) {
        stb[ctx->pos + i] ^= p[i];
    }
    ctx->pos += len;
}

void ppr_sha3_final(ppr_sha3_ctx *ctx, uint8_t out[32]) {
    uint8_t *stb = (uint8_t *)ctx->st;
    stb[ctx->pos] ^= 0x06;
    stb[135] ^= 0x80;
    keccak_f1600(ctx->st);
    memcpy(out, ctx->st, 32);
}

void ppr_sha3_256(const void *data, size_t len, uint8_t out[32]) {
    ppr_sha3_ctx ctx;
    ppr_sha3_init(&ctx);
    ppr_sha3_update(&ctx, data, len);
    ppr_sha3_final(&ctx, out);
}

/* ================================================================ SHA-256 */

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void sha256_block(ppr_sha256_ctx *ctx, const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = load_be32(b + i * 4);
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->h[0], b0 = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b0; b0 = a; a = t1 + t2;
    }
    ctx->h[0] += a; ctx->h[1] += b0; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f;  ctx->h[6] += g; ctx->h[7] += h;
}

void ppr_sha256_init(ppr_sha256_ctx *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u; ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu; ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->total = 0;
    ctx->buflen = 0;
}

void ppr_sha256_update(ppr_sha256_ctx *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    ctx->total += len;
    if (ctx->buflen > 0) {
        size_t take = 64 - ctx->buflen;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buflen, p, take);
        ctx->buflen += take;
        p += take;
        len -= take;
        if (ctx->buflen == 64) {
            sha256_block(ctx, ctx->buf);
            ctx->buflen = 0;
        }
    }
    while (len >= 64) {
        sha256_block(ctx, p);
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        memcpy(ctx->buf, p, len);
        ctx->buflen = len;
    }
}

void ppr_sha256_final(ppr_sha256_ctx *ctx, uint8_t out[32]) {
    uint64_t bits = ctx->total * 8;
    uint8_t pad = 0x80;
    ppr_sha256_update(ctx, &pad, 1);
    uint8_t zero = 0;
    while (ctx->buflen != 56) ppr_sha256_update(ctx, &zero, 1);
    uint8_t lenb[8];
    store_be32(lenb, (uint32_t)(bits >> 32));
    store_be32(lenb + 4, (uint32_t)bits);
    ppr_sha256_update(ctx, lenb, 8);
    for (int i = 0; i < 8; i++) store_be32(out + i * 4, ctx->h[i]);
}

void ppr_sha256(const void *data, size_t len, uint8_t out[32]) {
    ppr_sha256_ctx ctx;
    ppr_sha256_init(&ctx);
    ppr_sha256_update(&ctx, data, len);
    ppr_sha256_final(&ctx, out);
}

void ppr_hmac_sha256(const void *key, size_t key_len,
                     const void *data, size_t data_len, uint8_t out[32]) {
    uint8_t k[64];
    memset(k, 0, sizeof(k));
    if (key_len > 64) {
        ppr_sha256(key, key_len, k);
    } else {
        memcpy(k, key, key_len);
    }
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; i++) {
        ipad[i] = k[i] ^ 0x36;
        opad[i] = k[i] ^ 0x5c;
    }
    uint8_t inner[32];
    ppr_sha256_ctx ctx;
    ppr_sha256_init(&ctx);
    ppr_sha256_update(&ctx, ipad, 64);
    ppr_sha256_update(&ctx, data, data_len);
    ppr_sha256_final(&ctx, inner);

    ppr_sha256_init(&ctx);
    ppr_sha256_update(&ctx, opad, 64);
    ppr_sha256_update(&ctx, inner, 32);
    ppr_sha256_final(&ctx, out);
}

/* ================================================================ CRC-32C / CRC-32 */

static uint32_t crc32_ieee_tab[256];
static int crc32_ieee_ready = 0;

static void init_crc32_ieee(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
        crc32_ieee_tab[i] = c;
    }
    crc32_ieee_ready = 1;
}

uint32_t ppr_crc32_ieee(const void *data, size_t len) {
    if (!crc32_ieee_ready) init_crc32_ieee();
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = crc32_ieee_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

#if defined(__SSE4_2__)
uint32_t ppr_crc32c(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t c = 0xFFFFFFFFULL;
    while (len >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        c = _mm_crc32_u64(c, v);
        p += 8;
        len -= 8;
    }
    while (len--) {
        c = _mm_crc32_u8((uint32_t)c, *p++);
    }
    return (uint32_t)c ^ 0xFFFFFFFFu;
}
#else
static uint32_t crc32c_tab[256];
static int crc32c_ready = 0;

static void init_crc32c(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        crc32c_tab[i] = c;
    }
    crc32c_ready = 1;
}

uint32_t ppr_crc32c(const void *data, size_t len) {
    if (!crc32c_ready) init_crc32c();
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = crc32c_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}
#endif

/* ================================================================ AES-128-XTS */

#if defined(__AES__)
static inline __m128i aes128_expand_step(__m128i key, __m128i keygened) {
    keygened = _mm_shuffle_epi32(keygened, _MM_SHUFFLE(3, 3, 3, 3));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
    return _mm_xor_si128(key, keygened);
}

static void aes128_expand_enc(const uint8_t key[16], uint8_t rk_out[176]) {
    __m128i rk[11];
    rk[0]  = _mm_loadu_si128((const __m128i *)key);
    rk[1]  = aes128_expand_step(rk[0], _mm_aeskeygenassist_si128(rk[0], 0x01));
    rk[2]  = aes128_expand_step(rk[1], _mm_aeskeygenassist_si128(rk[1], 0x02));
    rk[3]  = aes128_expand_step(rk[2], _mm_aeskeygenassist_si128(rk[2], 0x04));
    rk[4]  = aes128_expand_step(rk[3], _mm_aeskeygenassist_si128(rk[3], 0x08));
    rk[5]  = aes128_expand_step(rk[4], _mm_aeskeygenassist_si128(rk[4], 0x10));
    rk[6]  = aes128_expand_step(rk[5], _mm_aeskeygenassist_si128(rk[5], 0x20));
    rk[7]  = aes128_expand_step(rk[6], _mm_aeskeygenassist_si128(rk[6], 0x40));
    rk[8]  = aes128_expand_step(rk[7], _mm_aeskeygenassist_si128(rk[7], 0x80));
    rk[9]  = aes128_expand_step(rk[8], _mm_aeskeygenassist_si128(rk[8], 0x1b));
    rk[10] = aes128_expand_step(rk[9], _mm_aeskeygenassist_si128(rk[9], 0x36));
    memcpy(rk_out, rk, 176);
}

static void aes128_expand_dec(const uint8_t rk_enc[176], uint8_t rk_dec[176]) {
    __m128i e[11], d[11];
    memcpy(e, rk_enc, 176);
    d[0] = e[10];
    for (int i = 1; i < 10; i++) d[i] = _mm_aesimc_si128(e[10 - i]);
    d[10] = e[0];
    memcpy(rk_dec, d, 176);
}

static inline __m128i aes128_enc_block(const __m128i rk[11], __m128i x) {
    x = _mm_xor_si128(x, rk[0]);
    x = _mm_aesenc_si128(x, rk[1]);
    x = _mm_aesenc_si128(x, rk[2]);
    x = _mm_aesenc_si128(x, rk[3]);
    x = _mm_aesenc_si128(x, rk[4]);
    x = _mm_aesenc_si128(x, rk[5]);
    x = _mm_aesenc_si128(x, rk[6]);
    x = _mm_aesenc_si128(x, rk[7]);
    x = _mm_aesenc_si128(x, rk[8]);
    x = _mm_aesenc_si128(x, rk[9]);
    return _mm_aesenclast_si128(x, rk[10]);
}

static inline __m128i aes128_dec_block(const __m128i rk[11], __m128i x) {
    x = _mm_xor_si128(x, rk[0]);
    x = _mm_aesdec_si128(x, rk[1]);
    x = _mm_aesdec_si128(x, rk[2]);
    x = _mm_aesdec_si128(x, rk[3]);
    x = _mm_aesdec_si128(x, rk[4]);
    x = _mm_aesdec_si128(x, rk[5]);
    x = _mm_aesdec_si128(x, rk[6]);
    x = _mm_aesdec_si128(x, rk[7]);
    x = _mm_aesdec_si128(x, rk[8]);
    x = _mm_aesdec_si128(x, rk[9]);
    return _mm_aesdeclast_si128(x, rk[10]);
}

static inline __m128i xts_gf_mul2(__m128i t) {
    /* Multiply 128-bit little-endian polynomial by x mod (x^128 + x^7 + x^2 + x + 1) */
    __m128i carry = _mm_srai_epi32(t, 31);
    __m128i mask  = _mm_shuffle_epi32(carry, _MM_SHUFFLE(3, 3, 3, 3));
    __m128i hi_lo = _mm_slli_epi64(t, 1);
    __m128i c64   = _mm_srli_epi64(t, 63);
    __m128i shifted = _mm_or_si128(hi_lo, _mm_slli_si128(c64, 8));
    __m128i poly = _mm_set_epi64x(0, 0x87);
    return _mm_xor_si128(shifted, _mm_and_si128(mask, poly));
}

void ppr_xts_init(ppr_xts_ctx *ctx, const uint8_t data_key[16], const uint8_t tweak_key[16]) {
    aes128_expand_enc(data_key, ctx->rk_data);
    aes128_expand_enc(tweak_key, ctx->rk_tweak);
    aes128_expand_dec(ctx->rk_data, ctx->rk_data_dec);
}

void ppr_xts_encrypt(const ppr_xts_ctx *ctx, const uint8_t tweak16[16],
                     const uint8_t *in, uint8_t *out, size_t len) {
    __m128i rkd[11], rkt[11];
    memcpy(rkd, ctx->rk_data, 176);
    memcpy(rkt, ctx->rk_tweak, 176);
    __m128i t = aes128_enc_block(rkt, _mm_loadu_si128((const __m128i *)tweak16));
    for (size_t i = 0; i < len; i += 16) {
        __m128i x = _mm_loadu_si128((const __m128i *)(in + i));
        __m128i y = _mm_xor_si128(aes128_enc_block(rkd, _mm_xor_si128(x, t)), t);
        _mm_storeu_si128((__m128i *)(out + i), y);
        t = xts_gf_mul2(t);
    }
}

void ppr_xts_decrypt(const ppr_xts_ctx *ctx, const uint8_t tweak16[16],
                     const uint8_t *in, uint8_t *out, size_t len) {
    __m128i rkd[11], rkt[11];
    memcpy(rkd, ctx->rk_data_dec, 176);
    memcpy(rkt, ctx->rk_tweak, 176);
    __m128i t = aes128_enc_block(rkt, _mm_loadu_si128((const __m128i *)tweak16));
    for (size_t i = 0; i < len; i += 16) {
        __m128i x = _mm_loadu_si128((const __m128i *)(in + i));
        __m128i y = _mm_xor_si128(aes128_dec_block(rkd, _mm_xor_si128(x, t)), t);
        _mm_storeu_si128((__m128i *)(out + i), y);
        t = xts_gf_mul2(t);
    }
}

uint32_t ppr_obcc_block(const ppr_xts_ctx *ctx, uint64_t sector_idx,
                        const uint8_t *block64k) {
    __m128i rkd[11], rkt[11];
    memcpy(rkd, ctx->rk_data, 176);
    memcpy(rkt, ctx->rk_tweak, 176);

    uint8_t tweak16[16];
    store_le64(tweak16, sector_idx);
    store_le64(tweak16 + 8, 0);
    __m128i t0 = aes128_enc_block(rkt, _mm_loadu_si128((const __m128i *)tweak16));

    uint64_t crc = 0xFFFFFFFFULL;
    for (size_t i = 0; i < 65536; i += 64) {
        __m128i t1 = xts_gf_mul2(t0);
        __m128i t2 = xts_gf_mul2(t1);
        __m128i t3 = xts_gf_mul2(t2);
        __m128i next_t = xts_gf_mul2(t3);

        __m128i x0 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(block64k + i + 0)),  t0);
        __m128i x1 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(block64k + i + 16)), t1);
        __m128i x2 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(block64k + i + 32)), t2);
        __m128i x3 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(block64k + i + 48)), t3);

        x0 = _mm_xor_si128(x0, rkd[0]);
        x1 = _mm_xor_si128(x1, rkd[0]);
        x2 = _mm_xor_si128(x2, rkd[0]);
        x3 = _mm_xor_si128(x3, rkd[0]);
        for (int r = 1; r < 10; r++) {
            x0 = _mm_aesenc_si128(x0, rkd[r]);
            x1 = _mm_aesenc_si128(x1, rkd[r]);
            x2 = _mm_aesenc_si128(x2, rkd[r]);
            x3 = _mm_aesenc_si128(x3, rkd[r]);
        }
        x0 = _mm_xor_si128(_mm_aesenclast_si128(x0, rkd[10]), t0);
        x1 = _mm_xor_si128(_mm_aesenclast_si128(x1, rkd[10]), t1);
        x2 = _mm_xor_si128(_mm_aesenclast_si128(x2, rkd[10]), t2);
        x3 = _mm_xor_si128(_mm_aesenclast_si128(x3, rkd[10]), t3);

        uint64_t tmp[8];
        _mm_storeu_si128((__m128i *)(tmp + 0), x0);
        _mm_storeu_si128((__m128i *)(tmp + 2), x1);
        _mm_storeu_si128((__m128i *)(tmp + 4), x2);
        _mm_storeu_si128((__m128i *)(tmp + 6), x3);
#if defined(__SSE4_2__)
        for (int k = 0; k < 8; k++) crc = _mm_crc32_u64(crc, tmp[k]);
#else
        (void)crc;
#endif
        t0 = next_t;
    }
#if defined(__SSE4_2__)
    return (uint32_t)crc ^ 0xFFFFFFFFu;
#else
    uint8_t cbuf[65536];
    ppr_xts_encrypt(ctx, tweak16, block64k, cbuf, 65536);
    return ppr_crc32c(cbuf, 65536);
#endif
}
#else
#error "Build with -maes -msse4.2 on x86_64"
#endif

/* ================================================================ FLT 3-lane hash */

static const uint64_t FLT_SEED = 0x92CA8AAB26A24F51ULL;
static const uint64_t FLT_KEY  = 0x09BBB761A41BC44DULL;

uint64_t ppr_flt_hash_path(const char *path) {
    /* Normalize: strip leading '/', replace '\' with '/', uppercase ASCII */
    uint8_t norm[1024];
    while (*path == '/' || *path == '\\') path++;
    size_t n = 0;
    while (path[n] && n < sizeof(norm) - 1) {
        uint8_t c = (uint8_t)path[n];
        if (c == '\\') c = '/';
        if (c >= 'a' && c <= 'z') c = (uint8_t)(c - 32);
        norm[n++] = c;
    }

    uint64_t s0 = FLT_SEED;
    uint64_t s1 = rotl64(FLT_SEED, 11);
    uint64_t s2 = rotl64(FLT_SEED, 23);
    uint64_t tail = 0;
    if (n > 0) {
        size_t n_full = (n - 1) >> 3;
        uint64_t a = s0, b = s1, c = s2;
        size_t pos = 0;
        for (size_t i = 0; i < n_full; i++) {
            uint64_t w = load_le64(norm + pos);
            pos += 8;
            a ^= w;
            uint64_t t0 = rotr64(rotl64(c ^ b, 5) ^ a, 11);
            uint64_t t1 = rotl64(rotl64(c ^ a, 17) ^ b, 11);
            c = rotr64(rotl64(b ^ a, 1) ^ c, 5);
            a = ((~t1) & c) ^ t0 ^ 0x8000000080008081ULL;
            b = ((~c) & t0) ^ t1;
            c = ((~t0) & t1) ^ c;
        }
        s0 = a; s1 = b; s2 = c;
        size_t rem = ((n - 1) & 7) + 1;
        for (size_t i = 0; i < rem; i++) {
            tail |= ((uint64_t)norm[pos + i]) << (8 * i);
        }
    }
    uint64_t u = s1;
    uint64_t v = s2;
    uint64_t w = tail ^ s0 ^ FLT_KEY;
    uint64_t x = rotl64(v ^ u, 5) ^ w;
    uint64_t y = rotl64(v ^ w, 17) ^ u;
    v = rotl64(u ^ w, 1) ^ v;
    return ((~rotl64(y, 11)) & rotr64(v, 5)) ^ rotr64(x, 11) ^ 0x8000000080008081ULL;
}

/* ================================================================ NAPS plaintext reductions */

void ppr_naps_reductions(const uint8_t *data, size_t len,
                         uint64_t *out_check, uint64_t *out_rolling) {
    size_t first = len < 65536 ? len : 65536;
    uint64_t s1 = 0, w1 = 0;
    for (size_t i = 0; i < first; i++) {
        s1 += data[i];
        w1 += s1;
    }
    uint64_t rolling = s1 ^ ((w1 + (65536 - first) * s1) << 25);
    uint64_t s = s1, w = w1;
    for (size_t i = first; i < len; i++) {
        s += data[i];
        w += s;
    }
    uint64_t check = (s & 0xFFFFFFFFULL) | ((((uint64_t)len + w) & 0xFFFFFFFFULL) << 32);
    *out_check = check;
    *out_rolling = rolling;
}

/* ================================================================ MT19937 + RSA-3072 (e = 65537) */

typedef struct {
    uint32_t mt[624];
    int idx;
} mt19937_ctx;

static void mt19937_init_by_array(mt19937_ctx *m, const uint32_t *key, int key_len) {
    m->mt[0] = 19650218u;
    for (int i = 1; i < 624; i++) {
        m->mt[i] = 1812433253u * (m->mt[i - 1] ^ (m->mt[i - 1] >> 30)) + (uint32_t)i;
    }
    int i = 1, j = 0;
    int k = 624 > key_len ? 624 : key_len;
    for (; k; k--) {
        m->mt[i] = (m->mt[i] ^ ((m->mt[i - 1] ^ (m->mt[i - 1] >> 30)) * 1664525u)) + key[j] + (uint32_t)j;
        i++; j++;
        if (i >= 624) { m->mt[0] = m->mt[623]; i = 1; }
        if (j >= key_len) j = 0;
    }
    for (k = 623; k; k--) {
        m->mt[i] = (m->mt[i] ^ ((m->mt[i - 1] ^ (m->mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
        i++;
        if (i >= 624) { m->mt[0] = m->mt[623]; i = 1; }
    }
    m->mt[0] = 0x80000000u;
    m->idx = 624;
}

static uint32_t mt19937_u32(mt19937_ctx *m) {
    if (m->idx >= 624) {
        for (int k = 0; k < 624; k++) {
            uint32_t y = (m->mt[k] & 0x80000000u) | (m->mt[(k + 1) % 624] & 0x7FFFFFFFu);
            m->mt[k] = m->mt[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908B0DFu : 0u);
        }
        m->idx = 0;
    }
    uint32_t y = m->mt[m->idx++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9D2C5680u;
    y ^= (y << 15) & 0xEFC60000u;
    y ^= (y >> 18);
    return y;
}

/* 3072-bit modular arithmetic using 48 x 64-bit limbs (Montgomery multiplication) */
#define NLIMBS 48

static uint64_t mont_n0inv(uint64_t n0) {
    uint64_t inv = 1;
    for (int i = 0; i < 6; i++) inv *= 2 - n0 * inv;
    return ~inv + 1; /* -n0^-1 mod 2^64 */
}

static int bn_cmp(const uint64_t a[NLIMBS], const uint64_t b[NLIMBS]) {
    for (int i = NLIMBS - 1; i >= 0; i--) {
        if (a[i] != b[i]) return a[i] > b[i] ? 1 : -1;
    }
    return 0;
}

static void bn_sub(uint64_t a[NLIMBS], const uint64_t b[NLIMBS]) {
    unsigned __int128 borrow = 0;
    for (int i = 0; i < NLIMBS; i++) {
        unsigned __int128 diff = (unsigned __int128)a[i] - b[i] - borrow;
        a[i] = (uint64_t)diff;
        borrow = (diff >> 127) & 1;
    }
}

static void mont_mul(uint64_t r[NLIMBS], const uint64_t a[NLIMBS], const uint64_t b[NLIMBS],
                     const uint64_t mod[NLIMBS], uint64_t n0inv) {
    uint64_t t[NLIMBS + 2];
    memset(t, 0, sizeof(t));
    for (int i = 0; i < NLIMBS; i++) {
        unsigned __int128 carry = 0;
        uint64_t ai = a[i];
        for (int j = 0; j < NLIMBS; j++) {
            unsigned __int128 p = (unsigned __int128)ai * b[j] + t[j] + carry;
            t[j] = (uint64_t)p;
            carry = p >> 64;
        }
        unsigned __int128 s = (unsigned __int128)t[NLIMBS] + carry;
        t[NLIMBS] = (uint64_t)s;
        t[NLIMBS + 1] = (uint64_t)(s >> 64);

        uint64_t m = t[0] * n0inv;
        carry = ((unsigned __int128)m * mod[0] + t[0]) >> 64;
        for (int j = 1; j < NLIMBS; j++) {
            unsigned __int128 p = (unsigned __int128)m * mod[j] + t[j] + carry;
            t[j - 1] = (uint64_t)p;
            carry = p >> 64;
        }
        s = (unsigned __int128)t[NLIMBS] + carry;
        t[NLIMBS - 1] = (uint64_t)s;
        t[NLIMBS] = t[NLIMBS + 1] + (uint64_t)(s >> 64);
    }
    memcpy(r, t, NLIMBS * sizeof(uint64_t));
    if (t[NLIMBS] || bn_cmp(r, mod) >= 0) {
        bn_sub(r, mod);
    }
}

static void bn_from_be(uint64_t out[NLIMBS], const uint8_t in[384]) {
    for (int i = 0; i < NLIMBS; i++) {
        const uint8_t *p = in + (NLIMBS - 1 - i) * 8;
        out[i] = ((uint64_t)load_be32(p) << 32) | (uint64_t)load_be32(p + 4);
    }
}

static void bn_to_be(uint8_t out[384], const uint64_t in[NLIMBS]) {
    for (int i = 0; i < NLIMBS; i++) {
        uint8_t *p = out + (NLIMBS - 1 - i) * 8;
        store_be32(p, (uint32_t)(in[i] >> 32));
        store_be32(p + 4, (uint32_t)in[i]);
    }
}

static void compute_r2(uint64_t r2[NLIMBS], const uint64_t mod[NLIMBS]) {
    /* R = 2^3072; compute R^2 mod N via 6144 doublings starting from 1 */
    memset(r2, 0, NLIMBS * sizeof(uint64_t));
    r2[0] = 1;
    for (int bit = 0; bit < NLIMBS * 64 * 2; bit++) {
        uint64_t carry = 0;
        for (int i = 0; i < NLIMBS; i++) {
            uint64_t next_c = r2[i] >> 63;
            r2[i] = (r2[i] << 1) | carry;
            carry = next_c;
        }
        if (carry || bn_cmp(r2, mod) >= 0) {
            bn_sub(r2, mod);
        }
    }
}

int ppr_rsa3072_wrap(const uint8_t modulus[384], const uint8_t *data, size_t data_len,
                     uint8_t out[384]) {
    if (data_len + 11 > 384) return -1;
    uint8_t em[384];
    memset(em, 0, sizeof(em));
    em[1] = 2;
    size_t ps = 384 - data_len - 3;

    /* Seed MT19937 with SHA256(SHA256(modulus || data)) */
    ppr_sha256_ctx sc;
    uint8_t h1[32], h2[32];
    ppr_sha256_init(&sc);
    ppr_sha256_update(&sc, modulus, 384);
    ppr_sha256_update(&sc, data, data_len);
    ppr_sha256_final(&sc, h1);
    ppr_sha256(h1, 32, h2);

    uint32_t seed[8];
    for (int i = 0; i < 8; i++) seed[i] = load_be32(h2 + i * 4);
    mt19937_ctx mt;
    mt19937_init_by_array(&mt, seed, 8);

    size_t pos = 2;
    while (pos < 2 + ps) {
        uint8_t buf[48], d[32];
        for (int i = 0; i < 12; i++) store_be32(buf + i * 4, mt19937_u32(&mt));
        ppr_sha256(buf, 48, d);
        for (int i = 0; i < 32 && pos < 2 + ps; i++) {
            if (d[i]) em[pos++] = d[i];
        }
    }
    memcpy(em + 3 + ps, data, data_len);

    uint64_t mod[NLIMBS], base[NLIMBS], r2[NLIMBS], base_m[NLIMBS], acc[NLIMBS], one[NLIMBS];
    bn_from_be(mod, modulus);
    bn_from_be(base, em);
    uint64_t n0inv = mont_n0inv(mod[0]);
    compute_r2(r2, mod);
    mont_mul(base_m, base, r2, mod, n0inv);

    /* base^65537 = base^(2^16 + 1) */
    memcpy(acc, base_m, sizeof(acc));
    for (int i = 0; i < 16; i++) {
        mont_mul(acc, acc, acc, mod, n0inv);
    }
    mont_mul(acc, acc, base_m, mod, n0inv);

    memset(one, 0, sizeof(one));
    one[0] = 1;
    mont_mul(acc, acc, one, mod, n0inv);
    bn_to_be(out, acc);
    return 0;
}
