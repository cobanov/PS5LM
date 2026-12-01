#ifndef PPR_CRYPTO_H
#define PPR_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SHA3-256 (Keccak-f[1600], pad 0x06, rate 136) */
typedef struct {
    uint64_t st[25];
    size_t   pos;
} ppr_sha3_ctx;

void ppr_sha3_init(ppr_sha3_ctx *ctx);
void ppr_sha3_update(ppr_sha3_ctx *ctx, const void *data, size_t len);
void ppr_sha3_final(ppr_sha3_ctx *ctx, uint8_t out[32]);
void ppr_sha3_256(const void *data, size_t len, uint8_t out[32]);

/* SHA-256 and HMAC-SHA256 */
typedef struct {
    uint32_t h[8];
    uint64_t total;
    uint8_t  buf[64];
    size_t   buflen;
} ppr_sha256_ctx;

void ppr_sha256_init(ppr_sha256_ctx *ctx);
void ppr_sha256_update(ppr_sha256_ctx *ctx, const void *data, size_t len);
void ppr_sha256_final(ppr_sha256_ctx *ctx, uint8_t out[32]);
void ppr_sha256(const void *data, size_t len, uint8_t out[32]);
void ppr_hmac_sha256(const void *key, size_t key_len,
                     const void *data, size_t data_len, uint8_t out[32]);

/* CRC-32C (Castagnoli) and CRC-32 (IEEE, for ZIP) */
uint32_t ppr_crc32c(const void *data, size_t len);
uint32_t ppr_crc32_ieee(const void *data, size_t len);

/* AES-128-XTS (encrypt and decrypt) */
typedef struct {
    uint8_t rk_data[176];
    uint8_t rk_tweak[176];
    uint8_t rk_data_dec[176];
} ppr_xts_ctx;

void ppr_xts_init(ppr_xts_ctx *ctx, const uint8_t data_key[16], const uint8_t tweak_key[16]);
void ppr_xts_encrypt(const ppr_xts_ctx *ctx, const uint8_t tweak16[16],
                     const uint8_t *in, uint8_t *out, size_t len);
void ppr_xts_decrypt(const ppr_xts_ctx *ctx, const uint8_t tweak16[16],
                     const uint8_t *in, uint8_t *out, size_t len);

/* Combined AES-XTS encrypt + CRC-32C for 64 KiB outer block check codes */
uint32_t ppr_obcc_block(const ppr_xts_ctx *ctx, uint64_t sector_idx,
                        const uint8_t *block64k);

/* Flat-path table 3-lane 64-bit sponge hash */
#define PPR_FLT_SEED 0x92CA8AAB26A24F51ULL
#define PPR_FLT_KEY  0x09BBB761A41BC44DULL
uint64_t ppr_flt_hash_path(const char *path);

/* NAPS plaintext reductions (input checksum + rolling hash) */
void ppr_naps_reductions(const uint8_t *data, size_t len,
                         uint64_t *out_check, uint64_t *out_rolling);

/* Deterministic RSA-3072 PKCS#1 v1.5 wrap (e = 65537) */
int ppr_rsa3072_wrap(const uint8_t modulus[384], const uint8_t *data, size_t data_len,
                     uint8_t out[384]);

#ifdef __cplusplus
}
#endif

#endif /* PPR_CRYPTO_H */
