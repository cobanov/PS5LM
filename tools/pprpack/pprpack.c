#define _GNU_SOURCE
#include "crypto.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define BLOCK_SZ       0x10000u   /* 64 KiB */
#define NAPS_BLOCK_SZ  0x40000u   /* 256 KiB */
#define DINODE_OUTER   0x2C8u
#define DINODE_INNER   0xA8u
#define SLOT_SZ        36u
#define PER_INDIRECT   (BLOCK_SZ / SLOT_SZ) /* 1820 */

/* ================================================================ Helpers */

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

static inline uint16_t rd_le16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd_le32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd_le64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline void wr_le16(uint8_t *p, uint16_t v) { memcpy(p, &v, 2); }
static inline void wr_le32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void wr_le64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static inline uint32_t rd_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}
static inline uint64_t rd_be64(const uint8_t *p) {
    return ((uint64_t)rd_be32(p) << 32) | (uint64_t)rd_be32(p + 4);
}
static inline void wr_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v);
}
static inline void wr_be64(uint8_t *p, uint64_t v) {
    wr_be32(p, (uint32_t)(v >> 32));
    wr_be32(p + 4, (uint32_t)v);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "OOM allocating %zu bytes\n", n); exit(1); }
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) { fprintf(stderr, "OOM allocating %zu x %zu bytes\n", n, sz); exit(1); }
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)xmalloc(n);
    memcpy(p, s, n);
    return p;
}

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} bytebuf_t;

static void bb_init(bytebuf_t *b, size_t cap) {
    b->cap = cap ? cap : 256;
    b->data = (uint8_t *)xmalloc(b->cap);
    b->len = 0;
}

static void bb_reserve(bytebuf_t *b, size_t extra) {
    if (b->len + extra <= b->cap) return;
    size_t ncap = b->cap;
    while (ncap < b->len + extra) ncap *= 2;
    b->data = (uint8_t *)realloc(b->data, ncap);
    if (!b->data) { fprintf(stderr, "OOM growing buffer to %zu\n", ncap); exit(1); }
    b->cap = ncap;
}

static void bb_append(bytebuf_t *b, const void *src, size_t n) {
    bb_reserve(b, n);
    if (n) memcpy(b->data + b->len, src, n);
    b->len += n;
}

static void bb_append_zeros(bytebuf_t *b, size_t n) {
    bb_reserve(b, n);
    if (n) memset(b->data + b->len, 0, n);
    b->len += n;
}

static void bb_free(bytebuf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static int pread_all(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t r = pread(fd, p, len, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        p += r; off += (uint64_t)r; len -= (size_t)r;
    }
    return 0;
}

static int pwrite_all(int fd, const void *buf, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = pwrite(fd, p, len, (off_t)off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += w; off += (uint64_t)w; len -= (size_t)w;
    }
    return 0;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "Failed to open %s: %s\n", path, strerror(errno)); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)xmalloc(sz);
    if (sz > 0 && pread_all(fd, buf, sz, 0) != 0) {
        free(buf); close(fd); return NULL;
    }
    close(fd);
    *out_len = sz;
    return buf;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int load_modulus_hex(const char *path, uint8_t out[384]) {
    size_t len = 0;
    uint8_t *raw = read_entire_file(path, &len);
    if (!raw) return -1;
    size_t out_i = 0;
    int hi = -1;
    for (size_t i = 0; i < len && out_i < 384; i++) {
        int v = hex_val((char)raw[i]);
        if (v < 0) continue;
        if (hi < 0) hi = v;
        else { out[out_i++] = (uint8_t)((hi << 4) | v); hi = -1; }
    }
    free(raw);
    if (out_i != 384) {
        fprintf(stderr, "Modulus file %s did not contain 384 bytes (got %zu)\n", path, out_i);
        return -1;
    }
    return 0;
}

/* ================================================================ Keys & Meta18 Crypto */

static const uint8_t M18_DATA_KEY[16]  = { 0x02,0x2D,0xCA,0xF6,0xD1,0x11,0xE5,0x8F,0x25,0x93,0x6E,0xF5,0x46,0x93,0x45,0xAB };
static const uint8_t M18_TWEAK_KEY[16] = { 0xAD,0xAC,0x16,0x37,0x60,0xDA,0x51,0x46,0x98,0xC2,0x45,0xAB,0x4C,0x9C,0x42,0x6C };
static const uint8_t M18_TWEAK_VAL[16] = { 0x3C,0xBA,0x10,0x7D, 0,0,0,0, 0,0,0,0, 0,0,0,0 };

static void derive_obcc_keys(const char *content_id, const char *passcode, ppr_xts_ctx *out_ctx) {
    /* ekpfs = sha3(sha3(be32(1)) + sha3(cid_padded_48) + passcode) */
    uint8_t one_be[4] = {0, 0, 0, 1};
    uint8_t h_one[32], h_cid[32], cid48[48], ekpfs[32];
    ppr_sha3_256(one_be, 4, h_one);
    memset(cid48, 0, sizeof(cid48));
    size_t clen = strlen(content_id);
    if (clen > 48) clen = 48;
    memcpy(cid48, content_id, clen);
    ppr_sha3_256(cid48, 48, h_cid);

    ppr_sha3_ctx sc;
    ppr_sha3_init(&sc);
    ppr_sha3_update(&sc, h_one, 32);
    ppr_sha3_update(&sc, h_cid, 32);
    ppr_sha3_update(&sc, passcode, strlen(passcode));
    ppr_sha3_final(&sc, ekpfs);

    /* deterministic outer seed = sha3("LibProsperoPkg deterministic outer seed\0" + cid + "\0" + passcode)[:16] */
    static const char prefix[] = "LibProsperoPkg deterministic outer seed";
    uint8_t seed_full[32], seed[16];
    ppr_sha3_init(&sc);
    ppr_sha3_update(&sc, prefix, sizeof(prefix)); /* includes NUL */
    ppr_sha3_update(&sc, content_id, strlen(content_id) + 1);
    ppr_sha3_update(&sc, passcode, strlen(passcode));
    ppr_sha3_final(&sc, seed_full);
    memcpy(seed, seed_full, 16);

    uint8_t image_key[32], k[32], msg[20];
    ppr_hmac_sha256(ekpfs, 32, seed, 16, image_key);
    wr_le32(msg, 1);
    memcpy(msg + 4, seed, 16);
    ppr_hmac_sha256(image_key, 32, msg, 20, k);
    ppr_xts_init(out_ctx, k + 16, k);
}

/* ================================================================ TLV & Stored ZIP */

typedef struct {
    char     tag[5];
    uint8_t  ver;
    uint8_t *data;
    size_t   len;
} tlv_rec_t;

static void tlv_append(bytebuf_t *out, const char tag[4], uint8_t ver, const void *payload, size_t len) {
    uint8_t hdr[16];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = (uint8_t)tag[3];
    hdr[1] = (uint8_t)tag[2];
    hdr[2] = (uint8_t)tag[1];
    hdr[3] = (uint8_t)tag[0];
    hdr[4] = ver;
    wr_le64(hdr + 8, (uint64_t)len);
    bb_append(out, hdr, 16);
    if (len) bb_append(out, payload, len);
}

static tlv_rec_t *tlv_parse_all(const uint8_t *plain, size_t len, size_t *out_count) {
    size_t cap = 32, cnt = 0;
    tlv_rec_t *arr = (tlv_rec_t *)xmalloc(cap * sizeof(tlv_rec_t));
    size_t o = 0;
    while (o + 16 <= len) {
        if (cnt == cap) { cap *= 2; arr = (tlv_rec_t *)realloc(arr, cap * sizeof(tlv_rec_t)); }
        tlv_rec_t *r = &arr[cnt++];
        r->tag[0] = (char)plain[o + 3];
        r->tag[1] = (char)plain[o + 2];
        r->tag[2] = (char)plain[o + 1];
        r->tag[3] = (char)plain[o + 0];
        r->tag[4] = '\0';
        r->ver = plain[o + 4];
        r->len = (size_t)rd_le64(plain + o + 8);
        if (o + 16 + r->len > len) { fprintf(stderr, "Truncated TLV %s\n", r->tag); exit(1); }
        r->data = (uint8_t *)xmalloc(r->len);
        if (r->len) memcpy(r->data, plain + o + 16, r->len);
        o += 16 + r->len;
    }
    *out_count = cnt;
    return arr;
}

static const tlv_rec_t *tlv_find(const tlv_rec_t *recs, size_t cnt, const char *tag, size_t nth) {
    size_t seen = 0;
    for (size_t i = 0; i < cnt; i++) {
        if (strcmp(recs[i].tag, tag) == 0) {
            if (seen == nth) return &recs[i];
            seen++;
        }
    }
    return NULL;
}

static void tlv_free_all(tlv_rec_t *recs, size_t cnt) {
    for (size_t i = 0; i < cnt; i++) free(recs[i].data);
    free(recs);
}

static int zip_find_member(const uint8_t *zip, size_t zlen, const char *suffix,
                           const uint8_t **out_ptr, size_t *out_sz) {
    /* Walk local file headers sequentially (stored-only ZIP) */
    size_t o = 0;
    size_t slen = strlen(suffix);
    while (o + 30 <= zlen && rd_le32(zip + o) == 0x04034B50u) {
        uint32_t csz = rd_le32(zip + o + 18);
        uint16_t nlen = rd_le16(zip + o + 26);
        uint16_t elen = rd_le16(zip + o + 28);
        if (o + 30 + nlen + elen + csz > zlen) break;
        const char *name = (const char *)(zip + o + 30);
        if (nlen >= slen && memcmp(name + nlen - slen, suffix, slen) == 0) {
            *out_ptr = zip + o + 30 + nlen + elen;
            *out_sz = csz;
            return 0;
        }
        o += 30 + nlen + elen + csz;
    }
    return -1;
}

typedef struct {
    const char    *name;
    const uint8_t *data;
    size_t         len;
} zip_entry_t;

static void build_stored_zip(const zip_entry_t *entries, size_t n, bytebuf_t *out) {
    bytebuf_t cd;
    bb_init(&cd, 1024);
    for (size_t i = 0; i < n; i++) {
        size_t nlen = strlen(entries[i].name);
        uint32_t crc = ppr_crc32_ieee(entries[i].data, entries[i].len);
        uint32_t sz = (uint32_t)entries[i].len;
        uint32_t loff = (uint32_t)out->len;

        uint8_t lfh[30];
        wr_le32(lfh + 0,  0x04034B50u);
        wr_le16(lfh + 4,  20);
        wr_le16(lfh + 6,  0);
        wr_le16(lfh + 8,  0);
        wr_le16(lfh + 10, 0);
        wr_le16(lfh + 12, 0x0021);
        wr_le32(lfh + 14, crc);
        wr_le32(lfh + 18, sz);
        wr_le32(lfh + 22, sz);
        wr_le16(lfh + 26, (uint16_t)nlen);
        wr_le16(lfh + 28, 0);
        bb_append(out, lfh, 30);
        bb_append(out, entries[i].name, nlen);
        bb_append(out, entries[i].data, entries[i].len);

        uint8_t cdh[46];
        wr_le32(cdh + 0,  0x02014B50u);
        wr_le16(cdh + 4,  0);   /* version_made_by = 0 (matches LibProsperoPkg) */
        wr_le16(cdh + 6,  20);
        wr_le16(cdh + 8,  0);
        wr_le16(cdh + 10, 0);
        wr_le16(cdh + 12, 0);
        wr_le16(cdh + 14, 0x0021);
        wr_le32(cdh + 16, crc);
        wr_le32(cdh + 20, sz);
        wr_le32(cdh + 24, sz);
        wr_le16(cdh + 28, (uint16_t)nlen);
        wr_le16(cdh + 30, 0);
        wr_le16(cdh + 32, 0);
        wr_le16(cdh + 34, 0);
        wr_le16(cdh + 36, 0);
        wr_le32(cdh + 38, 0);
        wr_le32(cdh + 42, loff);
        bb_append(&cd, cdh, 46);
        bb_append(&cd, entries[i].name, nlen);
    }
    uint32_t cd_off = (uint32_t)out->len;
    uint32_t cd_sz  = (uint32_t)cd.len;
    bb_append(out, cd.data, cd.len);
    bb_free(&cd);

    uint8_t eocd[22];
    wr_le32(eocd + 0,  0x06054B50u);
    wr_le16(eocd + 4,  0);
    wr_le16(eocd + 6,  0);
    wr_le16(eocd + 8,  (uint16_t)n);
    wr_le16(eocd + 10, (uint16_t)n);
    wr_le32(eocd + 12, cd_sz);
    wr_le32(eocd + 16, cd_off);
    wr_le16(eocd + 20, 0);
    bb_append(out, eocd, 22);
}

/* ================================================================ Donor Loader */

typedef struct {
    char     content_id[37];
    uint8_t *cnt_0010; size_t sz_0010;
    uint8_t *cnt_0020; size_t sz_0020;
    uint8_t  cnt_0080_hdr[0x20];
    uint8_t *cnt_1001; size_t sz_1001;
    uint8_t *cnt_1200; size_t sz_1200;
    uint8_t *cnt_1280; size_t sz_1280;
    uint8_t *cnt_2000; size_t sz_2000;
    uint8_t *cnt_3000; size_t sz_3000;
    uint8_t  cnt_hdr_000_040[0x40];
    uint8_t  cnt_hdr_070_090[0x20];
    uint8_t  cnt_hdr_400_410[0x10];
    uint32_t fih_09c;
    uint8_t *keystone;    size_t sz_keystone;
    uint8_t *right_sprx;  size_t sz_right_sprx;
    uint8_t *pfs_version; size_t sz_pfs_version;
    uint8_t *gitt;        size_t sz_gitt;
    uint8_t *gith;        size_t sz_gith;
} donor_t;

static void donor_free(donor_t *d) {
    free(d->cnt_0010); free(d->cnt_0020); free(d->cnt_1001);
    free(d->cnt_1200); free(d->cnt_1280); free(d->cnt_2000); free(d->cnt_3000);
    free(d->keystone); free(d->right_sprx); free(d->pfs_version);
    free(d->gitt); free(d->gith);
}

static int load_donor_from_fd(int fd, uint64_t file_size, donor_t *d,
                              tlv_rec_t **out_m18_recs, size_t *out_m18_cnt,
                              uint8_t **out_crc_buf, size_t *out_crc_len) {
    memset(d, 0, sizeof(*d));
    uint8_t fih[BLOCK_SZ];
    if (pread_all(fd, fih, BLOCK_SZ, 0) != 0) return -1;
    if (memcmp(fih, "\x7f" "FIH", 4) != 0) {
        fprintf(stderr, "Donor is not a finalized FIH PKG\n");
        return -1;
    }
    uint64_t pfs_off = rd_le64(fih + 0x10);
    uint64_t cnt_off = rd_le64(fih + 0x58);
    d->fih_09c = rd_le32(fih + 0x9C);

    uint8_t cnt_hdr[0x560];
    if (pread_all(fd, cnt_hdr, sizeof(cnt_hdr), cnt_off) != 0) return -1;
    uint32_t entry_cnt = rd_be32(cnt_hdr + 0x10);
    uint32_t table_off = rd_be32(cnt_hdr + 0x18);
    uint32_t cnt_size  = rd_be32(cnt_hdr + 0x7C);
    memcpy(d->content_id, cnt_hdr + 0x40, 36);
    d->content_id[36] = '\0';
    memcpy(d->cnt_hdr_000_040, cnt_hdr + 0x000, 0x40);
    memcpy(d->cnt_hdr_070_090, cnt_hdr + 0x070, 0x20);
    memcpy(d->cnt_hdr_400_410, cnt_hdr + 0x400, 0x10);

    uint8_t *tbl = (uint8_t *)xmalloc((size_t)entry_cnt * 32);
    if (pread_all(fd, tbl, (size_t)entry_cnt * 32, cnt_off + table_off) != 0) {
        free(tbl); return -1;
    }
    for (uint32_t i = 0; i < entry_cnt; i++) {
        const uint8_t *row = tbl + i * 32;
        uint32_t eid = rd_be32(row + 0);
        uint32_t off = rd_be32(row + 16);
        uint32_t sz  = rd_be32(row + 20);
        uint8_t **dst = NULL; size_t *dsz = NULL;
        if (eid == 0x0010) { dst = &d->cnt_0010; dsz = &d->sz_0010; }
        else if (eid == 0x0020) { dst = &d->cnt_0020; dsz = &d->sz_0020; }
        else if (eid == 0x0080) {
            if (sz >= 0x20 && pread_all(fd, d->cnt_0080_hdr, 0x20, cnt_off + off) != 0) {
                free(tbl); return -1;
            }
            continue;
        }
        else if (eid == 0x1001) { dst = &d->cnt_1001; dsz = &d->sz_1001; }
        else if (eid == 0x1200) { dst = &d->cnt_1200; dsz = &d->sz_1200; }
        else if (eid == 0x1280) { dst = &d->cnt_1280; dsz = &d->sz_1280; }
        else if (eid == 0x2000) { dst = &d->cnt_2000; dsz = &d->sz_2000; }
        else if (eid == 0x3000) { dst = &d->cnt_3000; dsz = &d->sz_3000; }
        if (dst) {
            *dst = (uint8_t *)xmalloc(sz);
            *dsz = sz;
            if (pread_all(fd, *dst, sz, cnt_off + off) != 0) { free(tbl); return -1; }
        }
    }
    free(tbl);

    /* Read SI ZIP */
    uint64_t si_off = cnt_off + cnt_size;
    if (si_off >= file_size) { fprintf(stderr, "Missing SI ZIP\n"); return -1; }
    size_t si_len = (size_t)(file_size - si_off);
    uint8_t *si_buf = (uint8_t *)xmalloc(si_len);
    if (pread_all(fd, si_buf, si_len, si_off) != 0) { free(si_buf); return -1; }

    const uint8_t *m18_enc = NULL; size_t m18_len = 0;
    if (zip_find_member(si_buf, si_len, "naps_meta_18.dat", &m18_enc, &m18_len) != 0) {
        fprintf(stderr, "naps_meta_18.dat not found in SI ZIP\n");
        free(si_buf); return -1;
    }
    uint8_t *m18_plain = (uint8_t *)xmalloc(m18_len);
    ppr_xts_ctx m18_ctx;
    ppr_xts_init(&m18_ctx, M18_DATA_KEY, M18_TWEAK_KEY);
    ppr_xts_decrypt(&m18_ctx, M18_TWEAK_VAL, m18_enc, m18_plain, m18_len);

    size_t rcnt = 0;
    tlv_rec_t *recs = tlv_parse_all(m18_plain, m18_len, &rcnt);
    free(m18_plain);

    const tlv_rec_t *r_file = tlv_find(recs, rcnt, "file", 0);
    const tlv_rec_t *r_gitt = tlv_find(recs, rcnt, "gitt", 0);
    const tlv_rec_t *r_gith = tlv_find(recs, rcnt, "gith", 0);
    if (!r_file || r_file->len < 72 || !r_gitt || !r_gith) {
        fprintf(stderr, "Malformed naps_meta_18.dat\n");
        tlv_free_all(recs, rcnt); free(si_buf); return -1;
    }

    d->sz_keystone    = (size_t)rd_le64(r_file->data + 0);
    d->sz_right_sprx  = (size_t)rd_le64(r_file->data + 24);
    d->sz_pfs_version = (size_t)rd_le64(r_file->data + 48);
    d->keystone    = (uint8_t *)xmalloc(d->sz_keystone);
    d->right_sprx  = (uint8_t *)xmalloc(d->sz_right_sprx);
    d->pfs_version = (uint8_t *)xmalloc(d->sz_pfs_version);
    if (pread_all(fd, d->keystone,    d->sz_keystone,    pfs_off + 0 * BLOCK_SZ) != 0 ||
        pread_all(fd, d->right_sprx,  d->sz_right_sprx,  pfs_off + 1 * BLOCK_SZ) != 0 ||
        pread_all(fd, d->pfs_version, d->sz_pfs_version, pfs_off + 2 * BLOCK_SZ) != 0) {
        tlv_free_all(recs, rcnt); free(si_buf); return -1;
    }

    d->sz_gitt = r_gitt->len; d->gitt = (uint8_t *)xmalloc(d->sz_gitt);
    memcpy(d->gitt, r_gitt->data, d->sz_gitt);
    d->sz_gith = r_gith->len; d->gith = (uint8_t *)xmalloc(d->sz_gith);
    memcpy(d->gith, r_gith->data, d->sz_gith);

    if (out_crc_buf && out_crc_len) {
        const uint8_t *cp = NULL; size_t cl = 0;
        if (zip_find_member(si_buf, si_len, "playgo-chunk.crc", &cp, &cl) != 0) {
            tlv_free_all(recs, rcnt); free(si_buf); return -1;
        }
        *out_crc_buf = (uint8_t *)xmalloc(cl);
        memcpy(*out_crc_buf, cp, cl);
        *out_crc_len = cl;
    }

    free(si_buf);
    if (out_m18_recs && out_m18_cnt) {
        *out_m18_recs = recs;
        *out_m18_cnt = rcnt;
    } else {
        tlv_free_all(recs, rcnt);
    }
    return 0;
}

/* ================================================================ File Tree & PFS Metadata */

static int str_ends_ci(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    if (ls < lf) return 0;
    const char *p = s + ls - lf;
    for (size_t i = 0; i < lf; i++) {
        if (tolower((unsigned char)p[i]) != tolower((unsigned char)suf[i])) return 0;
    }
    return 1;
}

static int is_sce_sys(const char *rel) {
    return (strcmp(rel, "sce_sys") == 0 || strncmp(rel, "sce_sys/", 8) == 0);
}

static int is_exec_file(const char *rel) {
    return (strcasecmp(rel, "eboot.bin") == 0 ||
            str_ends_ci(rel, ".prx") ||
            str_ends_ci(rel, ".sprx") ||
            str_ends_ci(rel, ".elf"));
}

static int g_eboot_last = 0;

static int system_afid_rank(const char *rel) {
    if (strcasecmp(rel, "sce_sys/keystone") == 0)         return 0;
    if (strcasecmp(rel, "sce_sys/about/right.sprx") == 0) return 1;
    if (strcasecmp(rel, "sce_sys/pfs-version.dat") == 0)  return 2;
    if (strcasecmp(rel, "eboot.bin") == 0)                return g_eboot_last ? 999 : 3;
    if (strcasecmp(rel, "sce_module/libc.prx") == 0)      return 4;
    if (strncasecmp(rel, "sce_module/", 11) == 0)         return 5;
    if (strncasecmp(rel, "sce_sys/", 8) == 0)             return 6;
    return 100;
}

typedef struct dir_node dir_node_t;

typedef struct {
    char       *rel;
    char       *name;
    char       *src_path;   /* NULL if inline data or kept from existing pkg */
    uint8_t    *inline_data;
    uint64_t    size;
    uint32_t    ino;
    uint32_t    afid;
    uint32_t    parent_ino;
    uint32_t    dirent_off;
    uint64_t    logical_off;
    uint32_t    first_blk;
    uint32_t    num_blks;
    uint32_t    first_row;
    uint32_t    num_rows;
    int         keep_existing; /* 1 during patch-eboot for unchanged prefix files */
    dir_node_t *dir;
} file_node_t;

struct dir_node {
    char         *rel;
    char         *name;
    dir_node_t   *parent;
    dir_node_t  **dirs;
    size_t        n_dirs, cap_dirs;
    file_node_t **files;
    size_t        n_files, cap_files;
    uint32_t      ino;
    uint32_t      parent_ino;
    uint32_t      dirent_off;
    bytebuf_t     payload;
};

static dir_node_t *dir_new(const char *rel, const char *name, dir_node_t *parent) {
    dir_node_t *d = (dir_node_t *)xcalloc(1, sizeof(*d));
    d->rel = xstrdup(rel);
    d->name = xstrdup(name);
    d->parent = parent;
    d->dirent_off = 0xFFFFFFFFu;
    bb_init(&d->payload, 256);
    return d;
}

static dir_node_t *dir_get_or_add(dir_node_t *parent, const char *name) {
    for (size_t i = 0; i < parent->n_dirs; i++) {
        if (strcmp(parent->dirs[i]->name, name) == 0) return parent->dirs[i];
    }
    char rel[1024];
    if (parent->rel[0]) snprintf(rel, sizeof(rel), "%s/%s", parent->rel, name);
    else snprintf(rel, sizeof(rel), "%s", name);
    dir_node_t *sub = dir_new(rel, name, parent);
    if (parent->n_dirs == parent->cap_dirs) {
        parent->cap_dirs = parent->cap_dirs ? parent->cap_dirs * 2 : 8;
        parent->dirs = (dir_node_t **)realloc(parent->dirs, parent->cap_dirs * sizeof(dir_node_t *));
    }
    parent->dirs[parent->n_dirs++] = sub;
    return sub;
}

static void dir_add_file(dir_node_t *d, file_node_t *f) {
    if (d->n_files == d->cap_files) {
        d->cap_files = d->cap_files ? d->cap_files * 2 : 8;
        d->files = (file_node_t **)realloc(d->files, d->cap_files * sizeof(file_node_t *));
    }
    d->files[d->n_files++] = f;
    f->dir = d;
}

static int cmp_dir_name(const void *a, const void *b) {
    const dir_node_t *da = *(const dir_node_t *const *)a;
    const dir_node_t *db = *(const dir_node_t *const *)b;
    return strcmp(da->name, db->name);
}

static int cmp_file_name(const void *a, const void *b) {
    const file_node_t *fa = *(const file_node_t *const *)a;
    const file_node_t *fb = *(const file_node_t *const *)b;
    return strcmp(fa->name, fb->name);
}

static int cmp_file_rel(const void *a, const void *b) {
    const file_node_t *fa = *(const file_node_t *const *)a;
    const file_node_t *fb = *(const file_node_t *const *)b;
    return strcmp(fa->rel, fb->rel);
}

static int cmp_file_afid(const void *a, const void *b) {
    const file_node_t *fa = *(const file_node_t *const *)a;
    const file_node_t *fb = *(const file_node_t *const *)b;
    int ra = system_afid_rank(fa->rel);
    int rb = system_afid_rank(fb->rel);
    if (ra != rb) return (ra < rb) ? -1 : 1;
    return strcmp(fa->rel, fb->rel);
}

static void pack_dirent(bytebuf_t *out, uint32_t ino, uint32_t dtype, const char *name) {
    size_t nlen = strlen(name);
    size_t rec_len = (size_t)align_up(16 + nlen + 1, 8);
    uint8_t hdr[16];
    wr_le32(hdr + 0,  ino);
    wr_le32(hdr + 4,  dtype);
    wr_le32(hdr + 8,  (uint32_t)nlen);
    wr_le32(hdr + 12, (uint32_t)rec_len);
    bb_append(out, hdr, 16);
    bb_append(out, name, nlen);
    bb_append_zeros(out, rec_len - 16 - nlen);
}

typedef struct {
    uint64_t hash;
    uint64_t val;
} flt_entry_t;

static int cmp_flt(const void *a, const void *b) {
    const flt_entry_t *fa = (const flt_entry_t *)a;
    const flt_entry_t *fb = (const flt_entry_t *)b;
    if (fa->hash != fb->hash) return (fa->hash < fb->hash) ? -1 : 1;
    if (fa->val != fb->val)   return (fa->val < fb->val) ? -1 : 1;
    return 0;
}

static void build_flt(flt_entry_t *entries, size_t n, bytebuf_t *out) {
    qsort(entries, n, sizeof(flt_entry_t), cmp_flt);
    uint8_t hdr[64];
    memset(hdr, 0, sizeof(hdr));
    wr_le32(hdr + 0,  1);
    wr_le32(hdr + 4,  16);
    wr_le32(hdr + 8,  64);
    memcpy(hdr + 32, "\x7f""FLT", 4);
    wr_le32(hdr + 44, (uint32_t)n);
    wr_le64(hdr + 48, PPR_FLT_SEED);
    wr_le64(hdr + 56, PPR_FLT_KEY);
    bb_append(out, hdr, 64);
    for (size_t i = 0; i < n; i++) {
        uint8_t row[16];
        wr_le64(row + 0, entries[i].hash);
        wr_le64(row + 8, entries[i].val);
        bb_append(out, row, 16);
    }
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static void build_playgo_hash_table(file_node_t **afid_files, size_t n, bytebuf_t *out) {
    uint64_t *hashes = (uint64_t *)xmalloc(n * sizeof(uint64_t));
    for (size_t i = 0; i < n; i++) hashes[i] = ppr_flt_hash_path(afid_files[i]->rel);
    qsort(hashes, n, sizeof(uint64_t), cmp_u64);
    uint8_t hdr[56];
    memset(hdr, 0, sizeof(hdr));
    wr_le32(hdr + 0,  1);
    wr_le32(hdr + 4,  0x08000000u);
    wr_le32(hdr + 8,  56);
    wr_le32(hdr + 12, (uint32_t)(n * 8));
    memcpy(hdr + 24, "\x7f""FLT", 4);
    wr_le32(hdr + 36, (uint32_t)n);
    wr_le64(hdr + 40, PPR_FLT_SEED);
    wr_le64(hdr + 48, PPR_FLT_KEY);
    bb_append(out, hdr, 56);
    for (size_t i = 0; i < n; i++) {
        uint8_t row[8];
        wr_le64(row, hashes[i]);
        bb_append(out, row, 8);
    }
    free(hashes);
}

static void build_playgo_ficm(size_t n_files, bytebuf_t *out) {
    uint32_t sz = (uint32_t)(n_files * 2);
    uint8_t hdr[16];
    wr_le32(hdr + 0,  1);
    wr_le32(hdr + 4,  0);
    wr_le32(hdr + 8,  16);
    wr_le32(hdr + 12, sz);
    bb_append(out, hdr, 16);
    bb_append_zeros(out, sz);
}

static void build_block_info_table(uint64_t afid_data_end, uint8_t out[BLOCK_SZ]) {
    memset(out, 0, BLOCK_SZ);
    uint32_t rem = (uint32_t)((afid_data_end & 0xFFFFu) * 4u);
    uint32_t v = (0x27FFFCu - rem) & 0xFFFFFFu;
    uint32_t last = ((v & 0xFFu) << 16) | (v & 0xFF00u) | ((v >> 16) & 0xFFu);
    for (int i = 0; i < 31; i++) {
        wr_le32(out + i * 8,     0xFCFF27u);
        wr_le32(out + i * 8 + 4, 0x400003u);
    }
    wr_le32(out + 248, last);
    wr_le32(out + 252, 0x400003u);
}

/* ================================================================ NAPS Layout Builder */

typedef struct {
    int      start_run;
    int      terminator;
    uint64_t on_disk_off;
    uint64_t logical_off;
    uint32_t even_len;
    uint32_t stream_len;
    uint8_t  even;
    uint8_t  odd;
} plan_block_t;

typedef struct {
    uint64_t co;
    uint32_t cs;
    uint32_t ps;
    uint32_t c0;
    uint32_t c1;
    uint32_t blk;
    uint32_t flag;
    uint8_t  ibcl;
} meta18_row_t;

typedef struct {
    uint64_t loff;
    uint8_t  ftype;
} file_off_t;

static int needs_cursor_preserving_run(const plan_block_t *blks, size_t n, size_t idx, size_t entry_count) {
    size_t c = entry_count;
    for (size_t i = idx; i < n; i++) {
        if ((c & 15u) == 0) return 0;
        if (blks[i].start_run) c++;
        if ((c & 15u) == 0) return 1;
        c++;
    }
    return 0;
}

static void encode_cblock_run(uint8_t out[9], uint32_t end_mod, uint32_t tweak, uint32_t key_idx, uint32_t start256k) {
    unsigned __int128 v =
        ((unsigned __int128)(end_mod & 0x3FFFFu)) |
        ((unsigned __int128)1u << 18) |
        ((unsigned __int128)(tweak & 0xFFFFFFFu) << 20) |
        ((unsigned __int128)(key_idx & 3u) << 48) |
        ((unsigned __int128)(start256k & 0x3FFFFFu) << 50);
    for (int i = 0; i < 9; i++) out[i] = (uint8_t)(v >> (i * 8));
}

static void encode_cblock_std(uint8_t out[9], uint32_t start_mod, uint32_t bit19,
                              uint32_t uoff, uint32_t clen_even_m1, uint8_t even, uint8_t odd) {
    unsigned __int128 v =
        ((unsigned __int128)(start_mod & 0x3FFFFu)) |
        ((unsigned __int128)(bit19 & 1u) << 19) |
        ((unsigned __int128)(uoff & 0x3FFFFu) << 20) |
        ((unsigned __int128)(clen_even_m1 & 0x1FFFFu) << 38) |
        ((unsigned __int128)(even & 7u) << 55) |
        ((unsigned __int128)(odd & 7u) << 58);
    for (int i = 0; i < 9; i++) out[i] = (uint8_t)(v >> (i * 8));
}

typedef struct {
    uint32_t cb_idx;
    uint64_t loff;
} std_log_t;

static int cmp_std_log(const void *a, const void *b) {
    const std_log_t *sa = (const std_log_t *)a;
    const std_log_t *sb = (const std_log_t *)b;
    if (sa->loff != sb->loff) return (sa->loff < sb->loff) ? -1 : 1;
    return (sa->cb_idx < sb->cb_idx) ? -1 : (sa->cb_idx > sb->cb_idx ? 1 : 0);
}

static void build_naps_pkg_layout(
    uint32_t num_ublks,
    uint32_t num_outer_blks,
    const file_off_t *file_offs, size_t n_file_offs,
    const plan_block_t *plan_blks, size_t n_plan,
    bytebuf_t *out)
{
    size_t max_entries = n_plan * 2 + 16;
    uint8_t *cb_raw = (uint8_t *)xmalloc(max_entries * 9);
    uint8_t *cb_is_run = (uint8_t *)xmalloc(max_entries);
    std_log_t *std_log = (std_log_t *)xmalloc(n_plan * sizeof(std_log_t));
    size_t n_entries = 0, n_std = 0;
    uint64_t cursor = 0;

    for (size_t i = 0; i < n_plan; i++) {
        const plan_block_t *blk = &plan_blks[i];
        if (!blk->start_run && needs_cursor_preserving_run(plan_blks, n_plan, i, n_entries)) {
            encode_cblock_run(cb_raw + n_entries * 9, (uint32_t)(cursor & 0x3FFFFu),
                              (uint32_t)(cursor >> 16), 0, (uint32_t)(cursor / NAPS_BLOCK_SZ));
            cb_is_run[n_entries++] = 1;
        }
        if (blk->start_run || (n_entries % 16 == 0)) {
            uint32_t end_mod = (uint32_t)(cursor & 0x3FFFFu);
            uint64_t new_cursor = blk->start_run ? blk->on_disk_off : cursor;
            cursor = new_cursor;
            uint32_t tweak = blk->terminator ? 0u : (uint32_t)(new_cursor >> 16);
            encode_cblock_run(cb_raw + n_entries * 9, end_mod, tweak, 0,
                              (uint32_t)(new_cursor / NAPS_BLOCK_SZ));
            cb_is_run[n_entries++] = 1;
        }
        uint32_t start_mod = (uint32_t)(cursor & 0x3FFFFu);
        uint32_t uoff = (uint32_t)(blk->logical_off & 0x3FFFFu);
        uint32_t clen_m1 = blk->terminator ? 0u : (blk->even_len - 1u);
        if (clen_m1 > 0x1FFFFu) clen_m1 = 0x1FFFFu;
        uint32_t cb_idx = (uint32_t)n_entries;
        encode_cblock_std(cb_raw + n_entries * 9, start_mod, blk->terminator ? 1u : 0u,
                          uoff, clen_m1, blk->even, blk->odd);
        cb_is_run[n_entries++] = 0;
        std_log[n_std].cb_idx = cb_idx;
        std_log[n_std].loff   = blk->logical_off;
        n_std++;
        cursor += blk->stream_len;
    }

    uint32_t num_cblk = (uint32_t)n_entries;
    for (uint32_t i = 0; i < num_cblk; i += 16) {
        if (!cb_is_run[i]) { fprintf(stderr, "NAPS window %u missing RUN\n", i); exit(1); }
    }
    for (uint32_t i = 1; i < num_cblk; i++) {
        if (cb_is_run[i - 1] && cb_is_run[i]) { fprintf(stderr, "Adjacent NAPS RUN at %u\n", i); exit(1); }
    }

    qsort(std_log, n_std, sizeof(std_log_t), cmp_std_log);
    uint32_t *first = (uint32_t *)xmalloc(num_ublks * sizeof(uint32_t));
    size_t p = 0;
    for (uint32_t u = 0; u < num_ublks; u++) {
        uint64_t target = (uint64_t)u * NAPS_BLOCK_SZ;
        while (p < n_std && std_log[p].cb_idx != num_cblk - 1 && std_log[p].loff < target) p++;
        if (p >= n_std || std_log[p].cb_idx == num_cblk - 1 || std_log[p].loff < target) {
            first[u] = num_cblk - 1;
        } else {
            first[u] = std_log[p].cb_idx;
        }
    }

    uint32_t num_u2c = (num_ublks + 8u) >> 3;
    uint8_t *u2c = (uint8_t *)xcalloc(num_u2c, 10);
    for (uint32_t g = 0; g < num_u2c; g++) {
        uint32_t base_u = g * 8u;
        uint32_t base_idx = (base_u < num_ublks) ? first[base_u] : (num_cblk - 1);
        u2c[g * 10 + 0] = (uint8_t)(base_idx & 0xFFu);
        u2c[g * 10 + 1] = (uint8_t)((base_idx >> 8) & 0xFFu);
        u2c[g * 10 + 2] = (uint8_t)((base_idx >> 16) & 0xFFu);
        for (uint32_t k = 0; k < 7; k++) {
            uint32_t uu = base_u + 1u + k;
            uint32_t val = (uu < num_ublks) ? first[uu] : (num_cblk - 1u);
            uint32_t delta = val - base_idx;
            if (delta > 255u) { fprintf(stderr, "u2c delta overflow: %u\n", delta); exit(1); }
            u2c[g * 10 + 3 + k] = (uint8_t)delta;
        }
    }

    uint64_t w0 = ((uint64_t)(n_file_offs - 1) & 0xFFFFFFULL) | (2ULL << 24) | ((uint64_t)(num_ublks & 0x7FFFFFu) << 32);
    uint64_t w1 = ((uint64_t)(num_outer_blks & 0xFFFFFFu)) | ((uint64_t)((num_cblk - 2u) & 0xFFFFFFu) << 24);
    uint8_t hdr[16];
    wr_le64(hdr + 0, w0);
    wr_le64(hdr + 8, w1);
    bb_append(out, hdr, 16);
    bb_append_zeros(out, (size_t)num_outer_blks * 8);
    for (size_t i = 0; i < n_file_offs; i++) {
        uint64_t v = (file_offs[i].loff & ((1ULL << 40) - 1)) | ((uint64_t)file_offs[i].ftype << 40);
        uint8_t b6[6];
        for (int k = 0; k < 6; k++) b6[k] = (uint8_t)(v >> (k * 8));
        bb_append(out, b6, 6);
    }
    bb_append(out, u2c, (size_t)num_u2c * 10);
    while (out->len & 7u) bb_append_zeros(out, 1);
    bb_append(out, cb_raw, n_entries * 9);
    while (out->len & 15u) bb_append_zeros(out, 1);

    free(u2c);
    free(first);
    free(std_log);
    free(cb_is_run);
    free(cb_raw);
}

/* ================================================================ Outer Indirect Tree */

typedef struct {
    uint32_t ib[5];
    int      has_l1;
    uint32_t l1_blk, l1_first, l1_cnt;
    int      has_l2;
    uint32_t l2_root, l2_first, l2_cnt;
    uint32_t l2_leaf_start, l2_num_leaves;
    uint32_t total_blks;
} ind_plan_t;

static void plan_indirect(uint32_t nblk, uint32_t start_meta_blk, ind_plan_t *p) {
    memset(p, 0, sizeof(*p));
    if (nblk <= 12) return;
    uint32_t cur = start_meta_blk;
    uint32_t rest = nblk - 12;

    uint32_t n1 = rest < PER_INDIRECT ? rest : PER_INDIRECT;
    p->has_l1 = 1;
    p->ib[0] = cur;
    p->l1_blk = cur++;
    p->l1_first = 12;
    p->l1_cnt = n1;
    rest -= n1;

    if (rest > 0) {
        uint64_t cap2 = (uint64_t)PER_INDIRECT * PER_INDIRECT;
        if (rest > cap2) { fprintf(stderr, "Image exceeds 202 GiB limit\n"); exit(1); }
        p->has_l2 = 1;
        p->ib[1] = cur;
        p->l2_root = cur++;
        p->l2_first = 12 + n1;
        p->l2_cnt = rest;
        p->l2_leaf_start = cur;
        p->l2_num_leaves = (rest + PER_INDIRECT - 1) / PER_INDIRECT;
        cur += p->l2_num_leaves;
    }
    p->total_blks = cur - start_meta_blk;
}

static int emit_indirect_blocks(int out_fd, uint64_t pfs_off, uint32_t file_first_blk,
                                const ind_plan_t *p, uint8_t *digests, uint32_t *crcs_outer) {
    uint8_t *buf = (uint8_t *)xmalloc(BLOCK_SZ);
    if (p->has_l1) {
        memset(buf, 0, BLOCK_SZ);
        for (uint32_t k = 0; k < p->l1_cnt; k++) {
            uint32_t b = file_first_blk + p->l1_first + k;
            memcpy(buf + k * SLOT_SZ, digests + (size_t)b * 32, 32);
            wr_le32(buf + k * SLOT_SZ + 32, b);
        }
        ppr_sha3_256(buf, BLOCK_SZ, digests + (size_t)p->l1_blk * 32);
        crcs_outer[p->l1_blk] = ppr_crc32c(buf, BLOCK_SZ);
        if (pwrite_all(out_fd, buf, BLOCK_SZ, pfs_off + (uint64_t)p->l1_blk * BLOCK_SZ) != 0) {
            free(buf); return -1;
        }
    }
    if (p->has_l2) {
        uint8_t *rbuf = (uint8_t *)xcalloc(1, BLOCK_SZ);
        uint32_t pos = p->l2_first;
        uint32_t rem = p->l2_cnt;
        for (uint32_t li = 0; li < p->l2_num_leaves; li++) {
            uint32_t leaf_blk = p->l2_leaf_start + li;
            uint32_t take = rem < PER_INDIRECT ? rem : PER_INDIRECT;
            memset(buf, 0, BLOCK_SZ);
            for (uint32_t k = 0; k < take; k++) {
                uint32_t b = file_first_blk + pos + k;
                memcpy(buf + k * SLOT_SZ, digests + (size_t)b * 32, 32);
                wr_le32(buf + k * SLOT_SZ + 32, b);
            }
            ppr_sha3_256(buf, BLOCK_SZ, digests + (size_t)leaf_blk * 32);
            crcs_outer[leaf_blk] = ppr_crc32c(buf, BLOCK_SZ);
            if (pwrite_all(out_fd, buf, BLOCK_SZ, pfs_off + (uint64_t)leaf_blk * BLOCK_SZ) != 0) {
                free(rbuf); free(buf); return -1;
            }
            memcpy(rbuf + li * SLOT_SZ, digests + (size_t)leaf_blk * 32, 32);
            wr_le32(rbuf + li * SLOT_SZ + 32, leaf_blk);
            pos += take;
            rem -= take;
        }
        ppr_sha3_256(rbuf, BLOCK_SZ, digests + (size_t)p->l2_root * 32);
        crcs_outer[p->l2_root] = ppr_crc32c(rbuf, BLOCK_SZ);
        if (pwrite_all(out_fd, rbuf, BLOCK_SZ, pfs_off + (uint64_t)p->l2_root * BLOCK_SZ) != 0) {
            free(rbuf); free(buf); return -1;
        }
        free(rbuf);
    }
    free(buf);
    return 0;
}

/* ================================================================ Parallel Row Hashing */

typedef struct {
    uint32_t       row_idx;
    uint32_t       blk_idx;
    uint32_t       take;      /* 1..256 KiB */
    const uint8_t *buf;       /* padded to ceil(take/64K)*64K with zeros */
} row_job_t;

typedef struct {
    const row_job_t   *jobs;
    size_t             n_jobs;
    size_t             next_job;
    pthread_mutex_t    mtx;
    const ppr_xts_ctx *obcc_ctx;
    uint8_t           *digests;
    uint32_t          *crcs_outer;
    uint32_t          *obcc_arr;
    uint8_t           *ihsh_arr;
    uint8_t           *rhsh_arr;
    int                out_fd;
    uint64_t           pfs_off;
    int                err;
} batch_ctx_t;

static void process_one_row(const batch_ctx_t *bc, const row_job_t *j) {
    /* 1. Per-256KiB row ihsh + rhsh */
    uint64_t chk = 0, rol = 0;
    ppr_naps_reductions(j->buf, j->take, &chk, &rol);
    uint8_t row_h[32];
    ppr_sha3_256(j->buf, j->take, row_h);
    uint8_t *ih = bc->ihsh_arr + (size_t)j->row_idx * 48;
    wr_le64(ih + 0, chk);
    memcpy(ih + 8, row_h, 32);
    wr_le64(ih + 40, 0); /* file row tail = 0 */
    wr_le64(bc->rhsh_arr + (size_t)j->row_idx * 8, rol);

    /* 2. Per-64KiB outer block sha3 + crc32c + obcc */
    uint32_t n_sub = (j->take + BLOCK_SZ - 1) / BLOCK_SZ;
    for (uint32_t s = 0; s < n_sub; s++) {
        uint32_t b = j->blk_idx + s;
        const uint8_t *blk = j->buf + (size_t)s * BLOCK_SZ;
        ppr_sha3_256(blk, BLOCK_SZ, bc->digests + (size_t)b * 32);
        bc->crcs_outer[b] = ppr_crc32c(blk, BLOCK_SZ);
        bc->obcc_arr[b]   = ppr_obcc_block(bc->obcc_ctx, b, blk);
    }
}

static void *batch_worker(void *arg) {
    batch_ctx_t *bc = (batch_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&bc->mtx);
        size_t idx = bc->next_job++;
        pthread_mutex_unlock(&bc->mtx);
        if (idx >= bc->n_jobs) break;
        process_one_row(bc, &bc->jobs[idx]);
    }
    return NULL;
}

static void run_row_batch(batch_ctx_t *bc, int n_threads) {
    if (bc->n_jobs == 0) return;
    bc->next_job = 0;
    if (n_threads <= 1 || bc->n_jobs == 1) {
        for (size_t i = 0; i < bc->n_jobs; i++) process_one_row(bc, &bc->jobs[i]);
        return;
    }
    int nt = n_threads;
    if ((size_t)nt > bc->n_jobs) nt = (int)bc->n_jobs;
    pthread_t *th = (pthread_t *)xmalloc((size_t)nt * sizeof(pthread_t));
    for (int t = 0; t < nt; t++) pthread_create(&th[t], NULL, batch_worker, bc);
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    free(th);
}

/* ================================================================ Tree Builders */

static void collect_dirs_preorder(dir_node_t *d, dir_node_t ***arr, size_t *n, size_t *cap) {
    if (*n == *cap) { *cap = *cap ? (*cap * 2) : 16; *arr = (dir_node_t **)realloc(*arr, *cap * sizeof(dir_node_t *)); }
    (*arr)[(*n)++] = d;
    if (d->n_dirs > 1) qsort(d->dirs, d->n_dirs, sizeof(dir_node_t *), cmp_dir_name);
    for (size_t i = 0; i < d->n_dirs; i++) collect_dirs_preorder(d->dirs[i], arr, n, cap);
}

static void assign_files_postorder(dir_node_t *d, uint32_t *next_ino, file_node_t ***arr, size_t *n, size_t *cap) {
    for (size_t i = 0; i < d->n_dirs; i++) assign_files_postorder(d->dirs[i], next_ino, arr, n, cap);
    if (d->n_files > 1) qsort(d->files, d->n_files, sizeof(file_node_t *), cmp_file_name);
    for (size_t i = 0; i < d->n_files; i++) {
        d->files[i]->ino = (*next_ino)++;
        if (*n == *cap) { *cap = *cap ? (*cap * 2) : 32; *arr = (file_node_t **)realloc(*arr, *cap * sizeof(file_node_t *)); }
        (*arr)[(*n)++] = d->files[i];
    }
}

static void free_dir_tree(dir_node_t *d) {
    for (size_t i = 0; i < d->n_dirs; i++) free_dir_tree(d->dirs[i]);
    free(d->dirs);
    free(d->files);
    free(d->rel);
    free(d->name);
    bb_free(&d->payload);
    free(d);
}

static void walk_source_dir(const char *base_dir, const char *sub_rel,
                            file_node_t ***files, size_t *n_files, size_t *cap_files) {
    char full_dir[2048];
    if (sub_rel[0]) snprintf(full_dir, sizeof(full_dir), "%s/%s", base_dir, sub_rel);
    else snprintf(full_dir, sizeof(full_dir), "%s", base_dir);

    DIR *dp = opendir(full_dir);
    if (!dp) { fprintf(stderr, "Cannot open dir %s: %s\n", full_dir, strerror(errno)); exit(1); }
    struct dirent *ent;
    while ((ent = readdir(dp)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        char rel[1024], full[2048];
        if (sub_rel[0]) snprintf(rel, sizeof(rel), "%s/%s", sub_rel, ent->d_name);
        else snprintf(rel, sizeof(rel), "%s", ent->d_name);
        snprintf(full, sizeof(full), "%s/%s", base_dir, rel);

        struct stat st;
        if (stat(full, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            walk_source_dir(base_dir, rel, files, n_files, cap_files);
        } else if (S_ISREG(st.st_mode)) {
            if (strcasecmp(rel, "sce_sys/param.json") == 0 ||
                strcasecmp(rel, "sce_sys/icon0.png") == 0 ||
                strcasecmp(rel, "sce_sys/icon0.dds") == 0 ||
                strcasecmp(rel, "sce_sys/keystone") == 0 ||
                strcasecmp(rel, "sce_sys/about/right.sprx") == 0 ||
                strcasecmp(rel, "sce_sys/pfs-version.dat") == 0) {
                continue;
            }
            file_node_t *fn = (file_node_t *)xcalloc(1, sizeof(*fn));
            fn->rel = xstrdup(rel);
            fn->src_path = xstrdup(full);
            fn->size = (uint64_t)st.st_size;
            if (*n_files == *cap_files) {
                *cap_files = *cap_files ? (*cap_files * 2) : 32;
                *files = (file_node_t **)realloc(*files, *cap_files * sizeof(file_node_t *));
            }
            (*files)[(*n_files)++] = fn;
        }
    }
    closedir(dp);
}

static void upsert_file(file_node_t ***files, size_t *n_files, size_t *cap_files,
                        const char *rel, const char *src_path, uint8_t *inline_data, uint64_t size, int keep_existing) {
    for (size_t i = 0; i < *n_files; i++) {
        if (strcmp((*files)[i]->rel, rel) == 0) {
            free((*files)[i]->src_path);
            free((*files)[i]->inline_data);
            (*files)[i]->src_path = src_path ? xstrdup(src_path) : NULL;
            (*files)[i]->inline_data = inline_data;
            (*files)[i]->size = size;
            (*files)[i]->keep_existing = keep_existing;
            return;
        }
    }
    file_node_t *fn = (file_node_t *)xcalloc(1, sizeof(*fn));
    fn->rel = xstrdup(rel);
    fn->src_path = src_path ? xstrdup(src_path) : NULL;
    fn->inline_data = inline_data;
    fn->size = size;
    fn->keep_existing = keep_existing;
    if (*n_files == *cap_files) {
        *cap_files = *cap_files ? (*cap_files * 2) : 32;
        *files = (file_node_t **)realloc(*files, *cap_files * sizeof(file_node_t *));
    }
    (*files)[(*n_files)++] = fn;
}

/* ================================================================ Core Package Writer */

typedef struct {
    const uint8_t *digests_prefix;   /* [prefix_blks * 32] */
    const uint32_t *crcs_prefix;     /* [prefix_blks] */
    const uint32_t *obcc_prefix;     /* [prefix_blks] */
    const uint8_t *ihsh_prefix;      /* [prefix_rows * 48] */
    const uint8_t *rhsh_prefix;      /* [prefix_rows * 8] */
    uint32_t       prefix_blks;
    uint32_t       prefix_rows;
} existing_prefix_t;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int build_ppr_pkg(
    int out_fd,
    const donor_t *donor,
    const uint8_t modulus[384],
    const uint8_t *param_bytes, size_t param_len,
    const uint8_t *icon_png, size_t icon_png_len,
    file_node_t **all_files, size_t n_all_files,
    const existing_prefix_t *prefix,
    int n_threads)
{
    double t0 = now_sec();
    const char *passcode = "00000000000000000000000000000000";

    /* 1. Build directory tree */
    qsort(all_files, n_all_files, sizeof(file_node_t *), cmp_file_rel);
    dir_node_t *uroot = dir_new("", "", NULL);
    for (size_t i = 0; i < n_all_files; i++) {
        file_node_t *f = all_files[i];
        char tmp[1024];
        snprintf(tmp, sizeof(tmp), "%s", f->rel);
        dir_node_t *cur = uroot;
        char *p = tmp, *slash;
        while ((slash = strchr(p, '/')) != NULL) {
            *slash = '\0';
            cur = dir_get_or_add(cur, p);
            p = slash + 1;
        }
        f->name = xstrdup(p);
        dir_add_file(cur, f);
    }

    dir_node_t **dirs_pre = NULL; size_t n_dirs = 0, cap_dirs = 0;
    collect_dirs_preorder(uroot, &dirs_pre, &n_dirs, &cap_dirs);
    uint32_t next_ino = 4;
    for (size_t i = 0; i < n_dirs; i++) dirs_pre[i]->ino = next_ino++;

    file_node_t **file_nodes = NULL; size_t n_fnode = 0, cap_fnode = 0;
    assign_files_postorder(uroot, &next_ino, &file_nodes, &n_fnode, &cap_fnode);

    file_node_t **afid_files = (file_node_t **)xmalloc(n_fnode * sizeof(file_node_t *));
    size_t n_afid = 0;
    for (size_t i = 0; i < n_fnode; i++) {
        if (file_nodes[i]->size > 0) afid_files[n_afid++] = file_nodes[i];
        else file_nodes[i]->afid = 0xFFFFFFFFu;
    }
    qsort(afid_files, n_afid, sizeof(file_node_t *), cmp_file_afid);
    for (size_t i = 0; i < n_afid; i++) afid_files[i]->afid = (uint32_t)i;

    /* 2. Assign logical offsets and contiguous physical outer blocks (no dedup, single-pass streaming) */
    uint64_t logical_cur = 0;
    uint32_t phys_blk_cur = 0;
    uint32_t total_file_rows = 0;
    for (size_t i = 0; i < n_afid; i++) {
        file_node_t *f = afid_files[i];
        f->logical_off = logical_cur;
        f->first_blk   = phys_blk_cur;
        f->first_row   = total_file_rows;
        uint32_t n_full = (uint32_t)(f->size / NAPS_BLOCK_SZ);
        uint32_t rem    = (uint32_t)(f->size % NAPS_BLOCK_SZ);
        uint32_t blks   = n_full * 4u + (rem ? ((rem + BLOCK_SZ - 1u) / BLOCK_SZ) : 0u);
        uint32_t rows   = n_full + (rem ? 1u : 0u);
        f->num_blks = blks;
        f->num_rows = rows;
        phys_blk_cur += blks;
        logical_cur  += f->size;
        total_file_rows += rows;
    }
    uint64_t afid_data_end = logical_cur;
    uint32_t hole_blk = phys_blk_cur;
    uint32_t meta_phys_first_blk = hole_blk + 1;

    /* 3. Build inner PFS directory payloads + metadata */
    for (size_t i = 0; i < n_dirs; i++) {
        dir_node_t *d = dirs_pre[i];
        pack_dirent(&d->payload, d->ino, 4, ".");
        pack_dirent(&d->payload, (d == uroot) ? d->ino : d->parent->ino, 5, "..");
        for (size_t j = 0; j < d->n_dirs; j++) {
            dir_node_t *sub = d->dirs[j];
            sub->parent_ino = d->ino;
            sub->dirent_off = (uint32_t)d->payload.len;
            pack_dirent(&d->payload, sub->ino, 3, sub->name);
        }
        for (size_t j = 0; j < d->n_files; j++) {
            file_node_t *f = d->files[j];
            f->parent_ino = d->ino;
            f->dirent_off = (uint32_t)d->payload.len;
            pack_dirent(&d->payload, f->ino, 2, f->name);
        }
    }

    bytebuf_t sroot_dir; bb_init(&sroot_dir, 256);
    pack_dirent(&sroot_dir, 1, 2, "inode_flat_path_table");
    pack_dirent(&sroot_dir, 2, 2, "apr_flat_path_table");
    pack_dirent(&sroot_dir, 3, 2, "afid_to_ino_table");
    pack_dirent(&sroot_dir, 4, 3, "uroot");

    flt_entry_t *ino_flt_arr = (flt_entry_t *)xmalloc((n_dirs + n_fnode) * sizeof(flt_entry_t));
    size_t n_ino_flt = 0;
    for (size_t i = 0; i < n_dirs; i++) {
        if (dirs_pre[i] == uroot) continue;
        uint64_t sce = is_sce_sys(dirs_pre[i]->rel) ? 1ULL : 0ULL;
        uint64_t val = (0xFFFFFFULL << 40) | (sce << 31) | (1ULL << 30) | dirs_pre[i]->ino;
        ino_flt_arr[n_ino_flt].hash = ppr_flt_hash_path(dirs_pre[i]->rel);
        ino_flt_arr[n_ino_flt].val  = val;
        n_ino_flt++;
    }
    for (size_t i = 0; i < n_fnode; i++) {
        uint64_t sce = is_sce_sys(file_nodes[i]->rel) ? 1ULL : 0ULL;
        uint64_t emp = (file_nodes[i]->size == 0) ? 1ULL : 0ULL;
        uint64_t af  = file_nodes[i]->afid & 0xFFFFFFu;
        uint64_t val = (af << 40) | (sce << 31) | (emp << 29) | file_nodes[i]->ino;
        ino_flt_arr[n_ino_flt].hash = ppr_flt_hash_path(file_nodes[i]->rel);
        ino_flt_arr[n_ino_flt].val  = val;
        n_ino_flt++;
    }
    bytebuf_t inode_flt; bb_init(&inode_flt, 1024);
    build_flt(ino_flt_arr, n_ino_flt, &inode_flt);
    free(ino_flt_arr);

    flt_entry_t *apr_flt_arr = (flt_entry_t *)xmalloc((n_afid + 1) * sizeof(flt_entry_t));
    size_t n_apr_flt = 0;
    for (size_t i = 0; i < n_afid; i++) {
        if (!is_sce_sys(afid_files[i]->rel)) {
            apr_flt_arr[n_apr_flt].hash = ppr_flt_hash_path(afid_files[i]->rel);
            apr_flt_arr[n_apr_flt].val  = ((uint64_t)afid_files[i]->afid << 40) | afid_files[i]->size;
            n_apr_flt++;
        }
    }
    bytebuf_t apr_flt; bb_init(&apr_flt, 1024);
    build_flt(apr_flt_arr, n_apr_flt, &apr_flt);
    free(apr_flt_arr);

    bytebuf_t afid_tbl; bb_init(&afid_tbl, 4 + (n_afid + 2) * 4);
    {
        uint8_t tmp4[4];
        wr_le32(tmp4, (uint32_t)(n_afid + 2));
        bb_append(&afid_tbl, tmp4, 4);
        for (size_t i = 0; i < n_afid; i++) {
            wr_le32(tmp4, afid_files[i]->ino);
            bb_append(&afid_tbl, tmp4, 4);
        }
        wr_le32(tmp4, 0xFFFFFFFFu);
        bb_append(&afid_tbl, tmp4, 4);
        bb_append(&afid_tbl, tmp4, 4);
    }

    size_t n_mpay = 4 + n_dirs;
    const uint8_t **mpay_ptr = (const uint8_t **)xmalloc(n_mpay * sizeof(uint8_t *));
    size_t *mpay_len = (size_t *)xmalloc(n_mpay * sizeof(size_t));
    mpay_ptr[0] = sroot_dir.data; mpay_len[0] = sroot_dir.len;
    mpay_ptr[1] = inode_flt.data; mpay_len[1] = inode_flt.len;
    mpay_ptr[2] = apr_flt.data;   mpay_len[2] = apr_flt.len;
    mpay_ptr[3] = afid_tbl.data;  mpay_len[3] = afid_tbl.len;
    for (size_t i = 0; i < n_dirs; i++) {
        mpay_ptr[4 + i] = dirs_pre[i]->payload.data;
        mpay_len[4 + i] = dirs_pre[i]->payload.len;
    }

    uint32_t payload_blks_tot = 0;
    for (size_t i = 0; i < n_mpay; i++) {
        uint32_t nb = (uint32_t)((mpay_len[i] + BLOCK_SZ - 1) / BLOCK_SZ);
        if (nb == 0) nb = 1;
        payload_blks_tot += nb;
    }
    uint32_t total_dinodes = (uint32_t)(4 + n_dirs + n_fnode);
    uint32_t inode_blocks = (total_dinodes + 389u) / 390u;
    uint32_t raw_meta_blocks = 1u + inode_blocks + payload_blks_tot;
    uint32_t aligned_meta_blocks = (raw_meta_blocks + 3u) & ~3u;
    uint32_t trailing_meta_blocks = aligned_meta_blocks - raw_meta_blocks;

    uint64_t logical_data_blocks = align_up(afid_data_end ? afid_data_end : 1ULL, NAPS_BLOCK_SZ) / BLOCK_SZ;
    uint64_t meta_start_block = logical_data_blocks + 60ULL;
    uint64_t ndblock = meta_start_block + aligned_meta_blocks;
    uint64_t meta_base_logical = meta_start_block * BLOCK_SZ;

    uint64_t *mpay_loff = (uint64_t *)xmalloc(n_mpay * sizeof(uint64_t));
    uint64_t p_off = (meta_start_block + 1ULL + inode_blocks) * BLOCK_SZ;
    for (size_t i = 0; i < n_mpay; i++) {
        mpay_loff[i] = p_off;
        uint32_t nb = (uint32_t)((mpay_len[i] + BLOCK_SZ - 1) / BLOCK_SZ);
        if (nb == 0) nb = 1;
        p_off += (uint64_t)nb * BLOCK_SZ;
    }

    /* Inner superblock + dinode table -> meta_plain */
    size_t meta_plain_len = (size_t)aligned_meta_blocks * BLOCK_SZ;
    uint8_t *meta_plain = (uint8_t *)xcalloc(1, meta_plain_len);
    wr_le64(meta_plain + 0x00, 2);
    wr_le64(meta_plain + 0x08, 0x01332A0BULL);
    wr_le16(meta_plain + 0x1A, 1);
    wr_le32(meta_plain + 0x1C, 24);
    wr_le32(meta_plain + 0x20, BLOCK_SZ);
    wr_le64(meta_plain + 0x28, 1);
    wr_le64(meta_plain + 0x30, total_dinodes);
    wr_le64(meta_plain + 0x38, ndblock);
    wr_le64(meta_plain + 0x40, inode_blocks);
    wr_le32(meta_plain + 0x50, BLOCK_SZ);
    wr_le32(meta_plain + 0x54, 0x10);
    wr_le64(meta_plain + 0x58, BLOCK_SZ);
    wr_le64(meta_plain + 0x60, BLOCK_SZ);
    wr_le64(meta_plain + 0xB0, inode_blocks);
    wr_le64(meta_plain + 0xD8, meta_start_block + 1ULL);
    meta_plain[0x368] = 1;

    uint8_t *inner_ino = meta_plain + BLOCK_SZ;
    #define WR_INNER_DI(ino_, mode_, nlink_, flags_, sz_, loff_, afid_, pino_, doff_) do { \
        uint8_t *b_ = inner_ino + (size_t)(ino_) * DINODE_INNER; \
        wr_le16(b_ + 0x00, (uint16_t)(mode_)); \
        wr_le16(b_ + 0x02, (uint16_t)(nlink_)); \
        wr_le32(b_ + 0x04, (uint32_t)(flags_)); \
        wr_le64(b_ + 0x08, (uint64_t)(sz_)); \
        wr_le64(b_ + 0x10, (uint64_t)(sz_)); \
        wr_le64(b_ + 0x60, (uint64_t)(loff_)); \
        wr_le32(b_ + 0x68, (uint32_t)(afid_)); \
        wr_le32(b_ + 0x6C, (uint32_t)(pino_)); \
        wr_le32(b_ + 0x70, (uint32_t)(doff_)); \
    } while (0)

    WR_INNER_DI(0, 0x416D, 1, 0x00020010, BLOCK_SZ,      mpay_loff[0], 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    WR_INNER_DI(1, 0x816D, 1, 0x00020010, inode_flt.len, mpay_loff[1], 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    WR_INNER_DI(2, 0x816D, 1, 0x00020010, apr_flt.len,   mpay_loff[2], 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    WR_INNER_DI(3, 0x816D, 1, 0x00020010, afid_tbl.len,  mpay_loff[3], 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

    for (size_t i = 0; i < n_dirs; i++) {
        dir_node_t *d = dirs_pre[i];
        int sce = is_sce_sys(d->rel);
        uint16_t mode = sce ? 0x4168u : 0x416Du;
        uint32_t flags = sce ? 0x00020010u : 0x00000010u;
        uint16_t nlink = (uint16_t)(2 + d->n_dirs + (d == uroot ? 1 : 0));
        uint32_t pino = (d == uroot) ? 0xFFFFFFFFu : d->parent_ino;
        uint32_t doff = (d == uroot) ? 0xFFFFFFFFu : d->dirent_off;
        WR_INNER_DI(d->ino, mode, nlink, flags, BLOCK_SZ, mpay_loff[4 + i], 0xFFFFFFFFu, pino, doff);
    }
    for (size_t i = 0; i < n_fnode; i++) {
        file_node_t *f = file_nodes[i];
        int sce = is_sce_sys(f->rel);
        int exe = is_exec_file(f->rel);
        uint16_t mode = sce ? 0x8168u : 0x816Du;
        uint32_t flags = (sce ? 0x00020000u : 0u) | (exe ? 0x50u : 0x30u);
        WR_INNER_DI(f->ino, mode, 1, flags, f->size, f->logical_off, f->afid, f->parent_ino, f->dirent_off);
    }
    #undef WR_INNER_DI

    size_t mp_cursor = (size_t)(1 + inode_blocks) * BLOCK_SZ;
    for (size_t i = 0; i < n_mpay; i++) {
        memcpy(meta_plain + mp_cursor, mpay_ptr[i], mpay_len[i]);
        uint32_t nb = (uint32_t)((mpay_len[i] + BLOCK_SZ - 1) / BLOCK_SZ);
        if (nb == 0) nb = 1;
        mp_cursor += (size_t)nb * BLOCK_SZ;
    }
    (void)trailing_meta_blocks;
    free(mpay_ptr); free(mpay_len); free(mpay_loff);
    bb_free(&sroot_dir); bb_free(&inode_flt); bb_free(&apr_flt); bb_free(&afid_tbl);

    uint32_t N = meta_phys_first_blk + aligned_meta_blocks;
    uint64_t inner_image_size = (uint64_t)N * BLOCK_SZ;

    /* 4. Plan NAPS blocks and meta18 rows */
    uint64_t gap_len = meta_base_logical - afid_data_end;
    uint32_t n_hole_chunks = (uint32_t)((gap_len + NAPS_BLOCK_SZ - 1) / NAPS_BLOCK_SZ);
    uint32_t n_meta_u = (uint32_t)((meta_plain_len + NAPS_BLOCK_SZ - 1) / NAPS_BLOCK_SZ);
    size_t total_rows = total_file_rows + n_hole_chunks + n_meta_u;

    plan_block_t *plan_blks = (plan_block_t *)xmalloc((total_rows + 1) * sizeof(plan_block_t));
    meta18_row_t *m18_rows  = (meta18_row_t *)xmalloc(total_rows * sizeof(meta18_row_t));
    file_off_t   *file_offs = (file_off_t *)xmalloc((n_afid + 3) * sizeof(file_off_t));
    size_t n_plan = 0, n_m18 = 0, n_foff = 0;

    int has_expected = 0;
    uint64_t expected_phys = 0;
    for (size_t i = 0; i < n_afid; i++) {
        file_node_t *f = afid_files[i];
        file_offs[n_foff++] = (file_off_t){ f->logical_off, 0 };
        int exe = is_exec_file(f->rel);
        uint8_t ibcl = exe ? 1u : 15u;
        uint32_t n_full = (uint32_t)(f->size / NAPS_BLOCK_SZ);
        uint32_t rem    = (uint32_t)(f->size % NAPS_BLOCK_SZ);

        for (uint32_t k = 0; k < n_full; k++) {
            uint32_t sblk = f->first_blk + k * 4u;
            uint64_t doff = (uint64_t)sblk * BLOCK_SZ;
            uint64_t loff = f->logical_off + (uint64_t)k * NAPS_BLOCK_SZ;
            int sr = (!has_expected) || (doff != expected_phys);
            plan_blks[n_plan++] = (plan_block_t){ sr, 0, doff, loff, 0x20000u, NAPS_BLOCK_SZ, 1, 1 };
            has_expected = 1; expected_phys = doff + NAPS_BLOCK_SZ;
            m18_rows[n_m18++] = (meta18_row_t){
                doff, NAPS_BLOCK_SZ, NAPS_BLOCK_SZ,
                exe ? 0x20000u : 0x40000u, exe ? 0x20000u : 0u,
                sblk, 0x40090000u, ibcl
            };
        }
        if (rem > 0) {
            uint32_t sblk = f->first_blk + n_full * 4u;
            uint64_t doff = (uint64_t)sblk * BLOCK_SZ;
            uint64_t loff = f->logical_off + (uint64_t)n_full * NAPS_BLOCK_SZ;
            int sr = (!has_expected) || (doff != expected_phys);
            uint32_t elen = rem < 0x20000u ? rem : 0x20000u;
            uint8_t odd = (rem > 0x20000u) ? 1u : 0u;
            plan_blks[n_plan++] = (plan_block_t){ sr, 0, doff, loff, elen, rem, 1, odd };
            has_expected = 1; expected_phys = doff + rem;
            uint32_t c0 = (exe && rem > 0x20000u) ? 0x20000u : rem;
            uint32_t c1 = (exe && rem > 0x20000u) ? (rem - 0x20000u) : 0u;
            m18_rows[n_m18++] = (meta18_row_t){
                doff, rem, rem, c0, c1, sblk, 0x40090000u, ibcl
            };
        }
    }

    /* Hole rows */
    file_offs[n_foff++] = (file_off_t){ afid_data_end, 0 };
    uint64_t hole_disk_base = (uint64_t)hole_blk * BLOCK_SZ;
    for (uint32_t h_i = 0; h_i < n_hole_chunks; h_i++) {
        uint64_t h_log = afid_data_end + (uint64_t)h_i * NAPS_BLOCK_SZ;
        uint32_t h_ps  = (uint32_t)((meta_base_logical - h_log < NAPS_BLOCK_SZ) ? (meta_base_logical - h_log) : NAPS_BLOCK_SZ);
        uint64_t h_disk = hole_disk_base + (uint64_t)h_i * 16ULL;
        uint8_t  h_odd  = (h_ps > 0x20000u) ? 1u : 0u;
        plan_blks[n_plan++] = (plan_block_t){ h_i == 0, 0, h_disk, h_log, 8u, h_odd ? 16u : 8u, 1, h_odd };
        uint64_t m18_co = (h_ps == NAPS_BLOCK_SZ) ? hole_disk_base : (hole_disk_base + 16ULL);
        m18_rows[n_m18++] = (meta18_row_t){ m18_co, 16u, h_ps, 8u, 8u, hole_blk, 0x40110000u, 15u };
    }

    /* Inner metadata rows */
    file_offs[n_foff++] = (file_off_t){ meta_base_logical, 0 };
    for (uint32_t m_i = 0; m_i < n_meta_u; m_i++) {
        size_t m_off = (size_t)m_i * NAPS_BLOCK_SZ;
        uint32_t m_len = (uint32_t)((meta_plain_len - m_off < NAPS_BLOCK_SZ) ? (meta_plain_len - m_off) : NAPS_BLOCK_SZ);
        uint64_t m_disk = (uint64_t)meta_phys_first_blk * BLOCK_SZ + m_off;
        uint64_t m_log  = meta_base_logical + m_off;
        plan_blks[n_plan++] = (plan_block_t){
            m_i == 0, 0, m_disk, m_log,
            m_len < 0x20000u ? m_len : 0x20000u, m_len,
            1, (m_len > 0x20000u) ? 1u : 0u
        };
        m18_rows[n_m18++] = (meta18_row_t){
            m_disk, m_len, m_len, m_len, 0u, (uint32_t)(m_disk / BLOCK_SZ), 0x40090000u, 15u
        };
    }

    /* Terminator */
    uint64_t logical_total = ndblock * BLOCK_SZ;
    file_offs[n_foff++] = (file_off_t){ logical_total, 64 };
    plan_blks[n_plan++] = (plan_block_t){ 1, 1, inner_image_size, logical_total, 0, 0, 0, 0 };

    uint32_t num_ublks = (uint32_t)(ndblock / 4ULL);
    bytebuf_t naps_lay; bb_init(&naps_lay, 65536);
    build_naps_pkg_layout(num_ublks, N, file_offs, n_foff, plan_blks, n_plan, &naps_lay);
    free(file_offs);
    free(plan_blks);

    uint32_t naps_lay_blks = (uint32_t)((naps_lay.len + BLOCK_SZ - 1) / BLOCK_SZ);
    uint8_t naps_lay_sha3[32];
    ppr_sha3_256(naps_lay.data, naps_lay.len, naps_lay_sha3);

    /* 5. Outer PFS geometry */
    uint32_t sb_blk    = N + naps_lay_blks;
    uint32_t ino_blk   = sb_blk + 1;
    uint32_t sroot_blk = sb_blk + 2;
    uint32_t flt_blk   = sb_blk + 3;
    uint32_t next_meta = sb_blk + 4;

    ind_plan_t pfs_ind, lay_ind;
    plan_indirect(N, next_meta, &pfs_ind);
    next_meta += pfs_ind.total_blks;
    plan_indirect(naps_lay_blks, next_meta, &lay_ind);
    next_meta += lay_ind.total_blks;
    uint32_t uroot_blk = next_meta;
    uint32_t T = uroot_blk + 1;

    fprintf(stderr, "[pprpack] files=%zu N=%u L=%u ind=%u T=%u M=%" PRIu64 " ndblock=%" PRIu64 " rows=%zu threads=%d\n",
            n_afid, N, naps_lay_blks, pfs_ind.total_blks + lay_ind.total_blks, T,
            meta_start_block, ndblock, total_rows, n_threads);

    /* Allocate flat metadata arrays (~65 MiB for 66 GiB) */
    uint8_t  *digests    = (uint8_t  *)xcalloc(T, 32);
    uint32_t *crcs_outer = (uint32_t *)xcalloc(T, 4);
    uint32_t *obcc_arr   = (uint32_t *)xcalloc(N, 4);
    uint8_t  *ihsh_arr   = (uint8_t  *)xcalloc(total_rows, 48);
    uint8_t  *rhsh_arr   = (uint8_t  *)xcalloc(total_rows, 8);

    ppr_xts_ctx obcc_ctx;
    derive_obcc_keys(donor->content_id, passcode, &obcc_ctx);

    uint64_t pfs_off = BLOCK_SZ;

    /* Copy unchanged prefix metadata if patching */
    if (prefix) {
        memcpy(digests,    prefix->digests_prefix, (size_t)prefix->prefix_blks * 32);
        memcpy(crcs_outer, prefix->crcs_prefix,    (size_t)prefix->prefix_blks * 4);
        memcpy(obcc_arr,   prefix->obcc_prefix,    (size_t)prefix->prefix_blks * 4);
        memcpy(ihsh_arr,   prefix->ihsh_prefix,    (size_t)prefix->prefix_rows * 48);
        memcpy(rhsh_arr,   prefix->rhsh_prefix,    (size_t)prefix->prefix_rows * 8);
    } else {
        /* Write placeholder FIH block 0 */
        uint8_t zero_fih[BLOCK_SZ];
        memset(zero_fih, 0, sizeof(zero_fih));
        if (pwrite_all(out_fd, zero_fih, BLOCK_SZ, 0) != 0) return -1;
    }

    /* 6. Stream AFID files in 16 MiB (64 x 256 KiB) parallel batches */
    const size_t BATCH_ROWS = 64;
    uint8_t *batch_buf = (uint8_t *)xmalloc(BATCH_ROWS * NAPS_BLOCK_SZ);
    row_job_t *jobs = (row_job_t *)xmalloc(BATCH_ROWS * sizeof(row_job_t));

    batch_ctx_t bc;
    memset(&bc, 0, sizeof(bc));
    pthread_mutex_init(&bc.mtx, NULL);
    bc.obcc_ctx   = &obcc_ctx;
    bc.digests    = digests;
    bc.crcs_outer = crcs_outer;
    bc.obcc_arr   = obcc_arr;
    bc.ihsh_arr   = ihsh_arr;
    bc.rhsh_arr   = rhsh_arr;
    bc.out_fd     = out_fd;
    bc.pfs_off    = pfs_off;

    uint64_t bytes_streamed = 0;
    double last_log = t0;

    for (size_t fi = 0; fi < n_afid; fi++) {
        file_node_t *f = afid_files[fi];
        if (f->keep_existing) continue;

        int src_fd = -1;
        if (f->src_path) {
            src_fd = open(f->src_path, O_RDONLY);
            if (src_fd < 0) { fprintf(stderr, "Open %s failed: %s\n", f->src_path, strerror(errno)); return -1; }
        }
        uint64_t pos = 0;
        uint32_t cur_row = f->first_row;
        uint32_t cur_blk = f->first_blk;
        while (pos < f->size) {
            size_t nj = 0;
            uint32_t batch_first_blk = cur_blk;
            size_t batch_write_bytes = 0;

            while (nj < BATCH_ROWS && pos < f->size) {
                uint32_t take = (uint32_t)((f->size - pos < NAPS_BLOCK_SZ) ? (f->size - pos) : NAPS_BLOCK_SZ);
                uint32_t n_sub = (take + BLOCK_SZ - 1u) / BLOCK_SZ;
                uint32_t pad_len = n_sub * BLOCK_SZ;
                uint8_t *dst = batch_buf + batch_write_bytes;
                if (src_fd >= 0) {
                    if (pread_all(src_fd, dst, take, pos) != 0) {
                        fprintf(stderr, "Read error on %s at %" PRIu64 "\n", f->src_path, pos);
                        close(src_fd); return -1;
                    }
                } else {
                    memcpy(dst, f->inline_data + pos, take);
                }
                if (pad_len > take) memset(dst + take, 0, pad_len - take);

                jobs[nj++] = (row_job_t){ cur_row, cur_blk, take, dst };
                cur_row++;
                cur_blk += n_sub;
                pos += take;
                batch_write_bytes += pad_len;
            }

            /* Write contiguous batch to output file */
            if (pwrite_all(out_fd, batch_buf, batch_write_bytes,
                           pfs_off + (uint64_t)batch_first_blk * BLOCK_SZ) != 0) {
                fprintf(stderr, "Write error at block %u: %s\n", batch_first_blk, strerror(errno));
                if (src_fd >= 0) close(src_fd);
                return -1;
            }

            /* Hash + CRC + OBCC + NAPS reductions in parallel */
            bc.jobs = jobs;
            bc.n_jobs = nj;
            run_row_batch(&bc, n_threads);

            bytes_streamed += batch_write_bytes;
            double now = now_sec();
            if (now - last_log >= 2.0) {
                double mb = (double)bytes_streamed / (1024.0 * 1024.0);
                double dt = now - t0;
                fprintf(stderr, "[pprpack] %.1f MiB streamed (%.1f MiB/s) file=%s\n",
                        mb, dt > 0 ? mb / dt : 0.0, f->rel);
                last_log = now;
            }
        }
        if (src_fd >= 0) close(src_fd);
    }
    free(jobs);
    free(batch_buf);
    pthread_mutex_destroy(&bc.mtx);

    /* 7. Emit hole block + hole ihsh/rhsh */
    {
        uint8_t hole_bytes[BLOCK_SZ];
        build_block_info_table(afid_data_end, hole_bytes);
        if (pwrite_all(out_fd, hole_bytes, BLOCK_SZ, pfs_off + (uint64_t)hole_blk * BLOCK_SZ) != 0) return -1;
        ppr_sha3_256(hole_bytes, BLOCK_SZ, digests + (size_t)hole_blk * 32);
        crcs_outer[hole_blk] = ppr_crc32c(hole_bytes, BLOCK_SZ);
        obcc_arr[hole_blk]   = ppr_obcc_block(&obcc_ctx, hole_blk, hole_bytes);

        uint8_t *zeros = (uint8_t *)xcalloc(1, NAPS_BLOCK_SZ);
        uint64_t zchk = 0, zrol = 0; uint8_t zh[32];
        ppr_naps_reductions(zeros, NAPS_BLOCK_SZ, &zchk, &zrol);
        ppr_sha3_256(zeros, NAPS_BLOCK_SZ, zh);

        for (uint32_t h_i = 0; h_i < n_hole_chunks; h_i++) {
            size_t r = total_file_rows + h_i;
            uint32_t ps = m18_rows[r].ps;
            uint64_t chk = zchk, rol = zrol;
            uint8_t h[32];
            if (ps == NAPS_BLOCK_SZ) {
                memcpy(h, zh, 32);
            } else {
                ppr_naps_reductions(zeros, ps, &chk, &rol);
                ppr_sha3_256(zeros, ps, h);
            }
            uint8_t *ih = ihsh_arr + r * 48;
            wr_le64(ih + 0, chk);
            memcpy(ih + 8, h, 32);
            wr_le64(ih + 40, 1001ULL);
            wr_le64(rhsh_arr + r * 8, rol);
        }
        free(zeros);
    }

    /* 8. Emit inner metadata blocks + ihsh/rhsh */
    if (pwrite_all(out_fd, meta_plain, meta_plain_len,
                   pfs_off + (uint64_t)meta_phys_first_blk * BLOCK_SZ) != 0) return -1;
    for (uint32_t m_i = 0; m_i < n_meta_u; m_i++) {
        size_t r = total_file_rows + n_hole_chunks + m_i;
        size_t m_off = (size_t)m_i * NAPS_BLOCK_SZ;
        uint32_t m_len = m18_rows[r].ps;
        const uint8_t *sl = meta_plain + m_off;
        uint64_t chk = 0, rol = 0; uint8_t h[32];
        ppr_naps_reductions(sl, m_len, &chk, &rol);
        ppr_sha3_256(sl, m_len, h);
        uint8_t *ih = ihsh_arr + r * 48;
        wr_le64(ih + 0, chk);
        memcpy(ih + 8, h, 32);
        wr_le64(ih + 40, 1001ULL);
        wr_le64(rhsh_arr + r * 8, rol);

        for (uint32_t k = 0; k < m_len; k += BLOCK_SZ) {
            uint32_t b = meta_phys_first_blk + (uint32_t)((m_off + k) / BLOCK_SZ);
            ppr_sha3_256(sl + k, BLOCK_SZ, digests + (size_t)b * 32);
            crcs_outer[b] = ppr_crc32c(sl + k, BLOCK_SZ);
            obcc_arr[b]   = ppr_obcc_block(&obcc_ctx, b, sl + k);
        }
    }
    free(meta_plain);

    /* 9. Emit naps_pkg_layout.dat blocks (N .. N + L - 1) */
    size_t naps_lay_orig_len = naps_lay.len;
    {
        size_t lay_pad = (size_t)naps_lay_blks * BLOCK_SZ;
        bb_append_zeros(&naps_lay, lay_pad - naps_lay.len);
        if (pwrite_all(out_fd, naps_lay.data, lay_pad, pfs_off + (uint64_t)N * BLOCK_SZ) != 0) return -1;
        for (uint32_t k = 0; k < naps_lay_blks; k++) {
            uint32_t b = N + k;
            const uint8_t *blk = naps_lay.data + (size_t)k * BLOCK_SZ;
            ppr_sha3_256(blk, BLOCK_SZ, digests + (size_t)b * 32);
            crcs_outer[b] = ppr_crc32c(blk, BLOCK_SZ);
        }
    }
    bb_free(&naps_lay);

    /* 10. Outer PFS metadata blocks */
    uint8_t *out_sroot = (uint8_t *)xcalloc(1, BLOCK_SZ);
    {
        bytebuf_t b; bb_init(&b, 128);
        pack_dirent(&b, 1, 2, "inode_flat_path_table");
        pack_dirent(&b, 2, 3, "uroot");
        memcpy(out_sroot, b.data, b.len);
        bb_free(&b);
        ppr_sha3_256(out_sroot, BLOCK_SZ, digests + (size_t)sroot_blk * 32);
        crcs_outer[sroot_blk] = ppr_crc32c(out_sroot, BLOCK_SZ);
    }

    uint8_t *out_flt = (uint8_t *)xcalloc(1, BLOCK_SZ);
    size_t out_flt_len = 0;
    {
        flt_entry_t fe[2] = {
            { ppr_flt_hash_path("pfs_image.dat"),       3ULL },
            { ppr_flt_hash_path("naps_pkg_layout.dat"), (1ULL << 40) | 4ULL }
        };
        bytebuf_t b; bb_init(&b, 128);
        build_flt(fe, 2, &b);
        out_flt_len = b.len;
        memcpy(out_flt, b.data, b.len);
        bb_free(&b);
        ppr_sha3_256(out_flt, BLOCK_SZ, digests + (size_t)flt_blk * 32);
        crcs_outer[flt_blk] = ppr_crc32c(out_flt, BLOCK_SZ);
    }

    uint8_t *out_uroot = (uint8_t *)xcalloc(1, BLOCK_SZ);
    {
        bytebuf_t b; bb_init(&b, 256);
        pack_dirent(&b, 2, 4, ".");
        pack_dirent(&b, 2, 5, "..");
        pack_dirent(&b, 3, 2, "pfs_image.dat");
        pack_dirent(&b, 4, 2, "naps_pkg_layout.dat");
        memcpy(out_uroot, b.data, b.len);
        bb_free(&b);
        ppr_sha3_256(out_uroot, BLOCK_SZ, digests + (size_t)uroot_blk * 32);
        crcs_outer[uroot_blk] = ppr_crc32c(out_uroot, BLOCK_SZ);
    }

    /* Emit indirect blocks directly to disk */
    if (emit_indirect_blocks(out_fd, pfs_off, 0, &pfs_ind, digests, crcs_outer) != 0) return -1;
    if (emit_indirect_blocks(out_fd, pfs_off, N, &lay_ind, digests, crcs_outer) != 0) return -1;

    /* Outer inode table (5 dinodes) */
    uint8_t *out_ino = (uint8_t *)xcalloc(1, BLOCK_SZ);
    #define WR_OUTER_DI(ino_, mode_, nlink_, flags_, sz_, szc_, first_b_, cnt_b_, ib_arr_) do { \
        uint8_t *b_ = out_ino + (size_t)(ino_) * DINODE_OUTER; \
        wr_le16(b_ + 0x00, (uint16_t)(mode_)); \
        wr_le16(b_ + 0x02, (uint16_t)(nlink_)); \
        wr_le32(b_ + 0x04, (uint32_t)(flags_)); \
        wr_le64(b_ + 0x08, (uint64_t)(sz_)); \
        wr_le64(b_ + 0x10, (uint64_t)(szc_)); \
        wr_le32(b_ + 0x60, (uint32_t)(cnt_b_)); \
        uint32_t nd_ = (cnt_b_) < 12u ? (cnt_b_) : 12u; \
        for (uint32_t j_ = 0; j_ < nd_; j_++) { \
            uint32_t blk_ = (first_b_) + j_; \
            memcpy(b_ + 0x64 + j_ * SLOT_SZ, digests + (size_t)blk_ * 32, 32); \
            wr_le32(b_ + 0x64 + j_ * SLOT_SZ + 32, blk_); \
        } \
        if (ib_arr_) { \
            const uint32_t *ibp_ = (ib_arr_); \
            for (int j_ = 0; j_ < 5; j_++) { \
                if (ibp_[j_]) { \
                    memcpy(b_ + 0x214 + j_ * SLOT_SZ, digests + (size_t)ibp_[j_] * 32, 32); \
                    wr_le32(b_ + 0x214 + j_ * SLOT_SZ + 32, ibp_[j_]); \
                } \
            } \
        } \
    } while (0)

    WR_OUTER_DI(0, 0x416D, 1, 0x0002000C, BLOCK_SZ,          BLOCK_SZ,          sroot_blk, 1,             (const uint32_t *)NULL);
    WR_OUTER_DI(1, 0x816D, 1, 0x0002000C, out_flt_len,       out_flt_len,       flt_blk,   1,             (const uint32_t *)NULL);
    WR_OUTER_DI(2, 0x416D, 3, 0x0000000C, BLOCK_SZ,          BLOCK_SZ,          uroot_blk, 1,             (const uint32_t *)NULL);
    WR_OUTER_DI(3, 0x816D, 1, 0x0000000D, inner_image_size,  logical_total,     0,         N,             pfs_ind.ib);
    WR_OUTER_DI(4, 0x816D, 1, 0x0000000D, naps_lay_orig_len, naps_lay_orig_len, N,         naps_lay_blks, lay_ind.ib);
    #undef WR_OUTER_DI

    ppr_sha3_256(out_ino, BLOCK_SZ, digests + (size_t)ino_blk * 32);
    crcs_outer[ino_blk] = ppr_crc32c(out_ino, BLOCK_SZ);

    /* Outer superblock */
    uint8_t *out_sb = (uint8_t *)xcalloc(1, BLOCK_SZ);
    wr_le64(out_sb + 0x00, 2);
    wr_le64(out_sb + 0x08, 0x01332A0BULL);
    wr_le16(out_sb + 0x1A, 1);
    wr_le32(out_sb + 0x1C, 0x0D);
    wr_le32(out_sb + 0x20, BLOCK_SZ);
    wr_le64(out_sb + 0x28, 1);
    wr_le64(out_sb + 0x30, 5);
    wr_le64(out_sb + 0x38, T);
    wr_le64(out_sb + 0x40, 1);
    wr_le64(out_sb + 0x50, BLOCK_SZ);
    wr_le64(out_sb + 0x58, BLOCK_SZ);
    wr_le64(out_sb + 0x60, BLOCK_SZ);
    wr_le64(out_sb + 0xB0, 1);
    memcpy(out_sb + 0xB8, digests + (size_t)ino_blk * 32, 32);
    wr_le64(out_sb + 0xD8, ino_blk);
    out_sb[0x36C] = 1;
    memcpy(out_sb + 0x370, "PPRPLAIN-NOAUTH!", 16);
    uint8_t sb_icv[32];
    ppr_sha3_256(out_sb, 0x5A0, sb_icv);
    memcpy(out_sb + 0x380, sb_icv, 32);
    uint8_t game_digest[32];
    ppr_sha3_256(out_sb, BLOCK_SZ, game_digest);
    memcpy(digests + (size_t)sb_blk * 32, game_digest, 32);
    crcs_outer[sb_blk] = ppr_crc32c(out_sb, BLOCK_SZ);

    if (pwrite_all(out_fd, out_sb,    BLOCK_SZ, pfs_off + (uint64_t)sb_blk    * BLOCK_SZ) != 0 ||
        pwrite_all(out_fd, out_ino,   BLOCK_SZ, pfs_off + (uint64_t)ino_blk   * BLOCK_SZ) != 0 ||
        pwrite_all(out_fd, out_sroot, BLOCK_SZ, pfs_off + (uint64_t)sroot_blk * BLOCK_SZ) != 0 ||
        pwrite_all(out_fd, out_flt,   BLOCK_SZ, pfs_off + (uint64_t)flt_blk   * BLOCK_SZ) != 0 ||
        pwrite_all(out_fd, out_uroot, BLOCK_SZ, pfs_off + (uint64_t)uroot_blk * BLOCK_SZ) != 0) {
        return -1;
    }
    free(out_sb); free(out_ino); free(out_sroot); free(out_flt); free(out_uroot);

    /* 11. Build FIH block */
    uint64_t pfs_size = (uint64_t)T * BLOCK_SZ;
    uint64_t sb_file_off = pfs_off + (uint64_t)sb_blk * BLOCK_SZ;
    uint64_t cnt_off = pfs_off + pfs_size;

    uint8_t fih[BLOCK_SZ];
    memset(fih, 0, sizeof(fih));
    static const uint8_t FIH_HDR[16] = { 0x7f,0x46,0x49,0x48, 0x01,0x00,0x03,0x00, 0x01,0x00,0x00,0x00, 0x00,0x00,0x00,0x00 };
    memcpy(fih, FIH_HDR, 16);
    wr_le64(fih + 0x10, pfs_off);
    wr_le64(fih + 0x18, pfs_size);
    wr_le64(fih + 0x20, sb_file_off);
    wr_le64(fih + 0x28, BLOCK_SZ);
    memcpy(fih + 0x30, game_digest, 32);
    wr_le64(fih + 0x50, meta_start_block);
    wr_le64(fih + 0x58, cnt_off);
    wr_le64(fih + 0x60, BLOCK_SZ);
    wr_le64(fih + 0x68, 0x0000800000000000ULL);
    memcpy(fih + 0x70, game_digest, 32);

    uint64_t non_sys_files = 0, empty_files = 0;
    for (size_t i = 0; i < n_afid; i++)  if (!is_sce_sys(afid_files[i]->rel)) non_sys_files++;
    for (size_t i = 0; i < n_fnode; i++) if (file_nodes[i]->size == 0) empty_files++;
    wr_le32(fih + 0x90, N);
    wr_le32(fih + 0x94, (uint32_t)(n_afid + 2));
    wr_le32(fih + 0x98, (uint32_t)(n_fnode + 2));
    wr_le32(fih + 0x9C, donor->fih_09c);
    wr_le64(fih + 0xA0, logical_total);
    wr_le64(fih + 0xA8, naps_lay_orig_len);
    memcpy(fih + 0xB0, naps_lay_sha3, 32);
    memcpy(fih + 0xD0, game_digest, 32);
    wr_le64(fih + 0xF0, non_sys_files);
    wr_le64(fih + 0xF8, 2);
    if (empty_files) wr_le32(fih + 0xFC, (uint32_t)empty_files);

    uint8_t fih_sha3[32];
    ppr_sha3_256(fih, BLOCK_SZ, fih_sha3);
    uint32_t fih_crc = ppr_crc32c(fih, BLOCK_SZ);

    /* 12. Build CNT segment */
    size_t imagedigs_len = (size_t)T * 32;
    uint8_t *imagedigs = (uint8_t *)xmalloc(imagedigs_len);
    for (uint32_t b = 0; b < T; b++) {
        const uint8_t *src = digests + (size_t)b * 32;
        uint8_t *dst = imagedigs + (size_t)b * 32;
        for (int k = 0; k < 32; k++) dst[k] = src[31 - k];
    }

    uint8_t *playgo_chunk = (uint8_t *)xmalloc(donor->sz_1001);
    memcpy(playgo_chunk, donor->cnt_1001, donor->sz_1001);
    uint64_t mchunk0 = (uint64_t)(N - 1) * BLOCK_SZ;
    uint64_t mchunk1 = cnt_off - mchunk0;
    wr_le64(playgo_chunk + 0x148, mchunk0);
    wr_le64(playgo_chunk + 0x150, mchunk0);
    wr_le64(playgo_chunk + 0x158, mchunk1);

    bytebuf_t playgo_ht;   bb_init(&playgo_ht, 256);   build_playgo_hash_table(afid_files, n_afid, &playgo_ht);
    bytebuf_t playgo_ficm; bb_init(&playgo_ficm, 128); build_playgo_ficm(n_afid, &playgo_ficm);

    static const uint8_t ENTRY_NAMES[] =
        "\0playgo-chunk.dat\0icon0.png\0icon0.dds\0param.json\0"
        "playgo-hash-table.dat\0playgo-ficm.dat\0playgo-scenario.json\0";
    const size_t entry_names_len = sizeof(ENTRY_NAMES) - 1;

    /* 14 CNT entries in layout order */
    typedef struct { uint32_t eid; uint32_t fn_off; uint32_t fl1; const uint8_t *data; size_t len; uint32_t off; } cnt_item_t;
    uint8_t e0080[480]; memset(e0080, 0, sizeof(e0080));
    memcpy(e0080, donor->cnt_0080_hdr, 0x20);
    uint8_t e0100[14 * 32]; memset(e0100, 0, sizeof(e0100));
    uint8_t e0001[14 * 32]; memset(e0001, 0, sizeof(e0001));

    /* Table order (sorted by eid ascending) */
    cnt_item_t items[14] = {
        { 0x0001, 0x00, 0x40000000u, e0001,          sizeof(e0001),       0 },
        { 0x0010, 0x00, 0x60000000u, donor->cnt_0010,donor->sz_0010,      0 },
        { 0x0020, 0x00, 0x60000000u, donor->cnt_0020,donor->sz_0020,      0 },
        { 0x0080, 0x00, 0x60000000u, e0080,          sizeof(e0080),       0 },
        { 0x0100, 0x00, 0x60000000u, e0100,          sizeof(e0100),       0 },
        { 0x0200, 0x00, 0x40000000u, ENTRY_NAMES,    entry_names_len,     0 },
        { 0x040A, 0x00, 0x08000000u, imagedigs,      imagedigs_len,       0 },
        { 0x1001, 0x01, 0x08000000u, playgo_chunk,   donor->sz_1001,      0 },
        { 0x1200, 0x12, 0x08000000u, icon_png,       icon_png_len,        0 },
        { 0x1280, 0x1C, 0x08000000u, donor->cnt_1280,donor->sz_1280,      0 },
        { 0x2000, 0x26, 0x00000000u, param_bytes,    param_len,           0 },
        { 0x2010, 0x31, 0x08000000u, playgo_ht.data, playgo_ht.len,       0 },
        { 0x2011, 0x47, 0x08000000u, playgo_ficm.data,playgo_ficm.len,    0 },
        { 0x3000, 0x57, 0x08000000u, donor->cnt_3000,donor->sz_3000,      0 },
    };
    /* Layout indices into items[]: 0x0010(1), 0x0020(2), 0x0080(3), 0x0100(4), 0x0001(0), 0x0200(5), 0x2000(10),
       0x040A(6), 0x1001(7), 0x1200(8), 0x1280(9), 0x2010(11), 0x2011(12), 0x3000(13) */
    static const int LAY_ORD[14] = { 1, 2, 3, 4, 0, 5, 10, 6, 7, 8, 9, 11, 12, 13 };
    uint32_t coff = 0x2000;
    for (int i = 0; i < 14; i++) {
        cnt_item_t *it = &items[LAY_ORD[i]];
        it->off = coff;
        coff = (uint32_t)align_up(coff + (uint64_t)it->len, 16);
    }
    uint32_t cnt_size = (uint32_t)align_up(coff, BLOCK_SZ);

    for (int i = 0; i < 14; i++) {
        uint8_t *row = e0100 + i * 32;
        wr_be32(row + 0,  items[i].eid);
        wr_be32(row + 4,  items[i].fn_off);
        wr_be32(row + 8,  items[i].fl1);
        wr_be32(row + 12, 0);
        wr_be32(row + 16, items[i].off);
        wr_be32(row + 20, (uint32_t)items[i].len);
    }

    uint8_t *cnt = (uint8_t *)xcalloc(1, cnt_size);
    memcpy(cnt + 0x000, donor->cnt_hdr_000_040, 0x40);
    uint32_t body_off = 0x2000;
    uint32_t body_size = cnt_size - body_off;
    wr_be32(cnt + 0x18, items[4].off);
    wr_be32(cnt + 0x1C, items[5].off - 0x2000);
    wr_be64(cnt + 0x20, body_off);
    wr_be64(cnt + 0x28, body_size);
    wr_be64(cnt + 0x30, items[6].off);
    memcpy(cnt + 0x40, donor->content_id, 36);
    memcpy(cnt + 0x70, donor->cnt_hdr_070_090, 0x20);
    wr_be32(cnt + 0x7C, cnt_size);
    memcpy(cnt + 0x200, donor->content_id, 36);
    memcpy(cnt + 0x400, donor->cnt_hdr_400_410, 0x10);
    uint64_t pkg_total_before_si = cnt_off + cnt_size;
    wr_be64(cnt + 0x410, pfs_off);
    wr_be64(cnt + 0x418, pfs_size);
    wr_be64(cnt + 0x420, 0);
    wr_be64(cnt + 0x428, pkg_total_before_si);
    wr_be64(cnt + 0x430, pkg_total_before_si);
    wr_be32(cnt + 0x438, 0x00010000u);
    memcpy(cnt + 0x440, game_digest, 32);
    memcpy(cnt + 0x460, fih_sha3, 32);
    memcpy(cnt + 0x4A0, "PPRPLAIN-NOAUTH!", 16);
    wr_be64(cnt + 0x4B0, cnt_off);
    wr_be64(cnt + 0x4B8, cnt_size);
    wr_be32(cnt + 0x510, items[2].off);
    wr_be32(cnt + 0x514, (uint32_t)items[2].len);
    wr_be32(cnt + 0x518, items[6].off);
    wr_be32(cnt + 0x51C, (uint32_t)items[6].len);
    ppr_sha3_256(items[2].data, items[2].len, cnt + 0x520);
    ppr_sha3_256(items[6].data, items[6].len, cnt + 0x540);

    /* General digests (entry 0x0080) */
    {
        ppr_sha3_ctx sc;
        uint8_t z32[32]; memset(z32, 0, sizeof(z32));
        ppr_sha3_init(&sc);
        ppr_sha3_update(&sc, cnt + 0x40, 0x38);
        ppr_sha3_update(&sc, game_digest, 32);
        ppr_sha3_update(&sc, z32, 32);
        ppr_sha3_final(&sc, e0080 + 0x20);

        memcpy(e0080 + 0x40, game_digest, 32);

        ppr_sha3_init(&sc);
        ppr_sha3_update(&sc, cnt + 0x00, 0x40);
        ppr_sha3_update(&sc, cnt + 0x400, 0x80);
        ppr_sha3_final(&sc, e0080 + 0x60);

        uint8_t h1200[32], h1280[32];
        ppr_sha3_256(items[8].data, items[8].len, h1200);
        ppr_sha3_256(items[9].data, items[9].len, h1280);
        ppr_sha3_init(&sc);
        ppr_sha3_update(&sc, h1200, 32);
        ppr_sha3_update(&sc, h1280, 32);
        ppr_sha3_final(&sc, e0080 + 0x80);

        ppr_sha3_256(items[10].data, items[10].len, e0080 + 0xC0);

        uint8_t h1001[32], h2010[32], h2011[32], h3000[32];
        ppr_sha3_256(items[7].data,  items[7].len,  h1001);
        ppr_sha3_256(items[11].data, items[11].len, h2010);
        ppr_sha3_256(items[12].data, items[12].len, h2011);
        ppr_sha3_256(items[13].data, items[13].len, h3000);
        ppr_sha3_init(&sc);
        ppr_sha3_update(&sc, h1001, 32);
        ppr_sha3_update(&sc, h2010, 32);
        ppr_sha3_update(&sc, h2011, 32);
        ppr_sha3_update(&sc, h3000, 32);
        ppr_sha3_final(&sc, e0080 + 0xE0);

        memcpy(e0080 + 0x20 + 11 * 32, game_digest, 32);
    }

    /* Digest table (entry 0x0001) */
    for (int i = 1; i < 14; i++) {
        ppr_sha3_256(items[i].data, items[i].len, e0001 + i * 32);
    }

    /* Copy all CNT entry payloads */
    for (int i = 0; i < 14; i++) {
        cnt_item_t *it = &items[LAY_ORD[i]];
        memcpy(cnt + it->off, it->data, it->len);
    }

    /* Header digests & RSA-3072 wrap */
    ppr_sha3_256(cnt + 0x2000, items[5].off - 0x2000, cnt + 0x100);
    {
        ppr_sha3_ctx sc;
        ppr_sha3_init(&sc);
        ppr_sha3_update(&sc, items[1].data, items[1].len);
        ppr_sha3_update(&sc, items[2].data, items[2].len);
        ppr_sha3_update(&sc, items[3].data, items[3].len);
        ppr_sha3_update(&sc, items[4].data, 6 * 32);
        ppr_sha3_final(&sc, cnt + 0x120);
    }
    ppr_sha3_256(items[0].data, items[0].len, cnt + 0x140);
    ppr_sha3_256(cnt + body_off, body_size, cnt + 0x160);
    ppr_sha3_256(cnt, 0xFE0, cnt + 0xFE0);
    {
        uint8_t h_hdr[32];
        ppr_sha3_256(cnt, 0x1000, h_hdr);
        if (ppr_rsa3072_wrap(modulus, h_hdr, 32, cnt + 0x1000) != 0) {
            fprintf(stderr, "RSA-3072 wrap failed\n");
            return -1;
        }
    }

    if (pwrite_all(out_fd, cnt, cnt_size, cnt_off) != 0) return -1;

    /* 13. Build SI ZIP */
    uint8_t m300_b[48];
    uint64_t inner_minus_2 = inner_image_size - 2ULL * BLOCK_SZ;
    wr_le64(m300_b + 0,  0);
    wr_le64(m300_b + 8,  0);
    wr_le64(m300_b + 16, inner_minus_2);
    wr_le64(m300_b + 24, 1001);
    wr_le64(m300_b + 32, inner_minus_2);
    wr_le64(m300_b + 40, 0x20000);

    uint8_t phdr[24];
    wr_le32(phdr + 0,  1);
    wr_le32(phdr + 4,  0x50);
    wr_le32(phdr + 8,  N);
    wr_le32(phdr + 12, (uint32_t)(inner_image_size - BLOCK_SZ));
    wr_le32(phdr + 16, 1);
    wr_le32(phdr + 20, BLOCK_SZ);

    bytebuf_t file_tlv, ftyp_tlv, fstr_tlv;
    bb_init(&file_tlv, (n_afid + 1) * 24);
    bb_init(&ftyp_tlv, (n_afid + 1) * 56);
    bb_init(&fstr_tlv, 1024);
    for (size_t i = 0; i < n_afid; i++) {
        file_node_t *f = afid_files[i];
        uint32_t exe = is_exec_file(f->rel) ? 1u : 0u;
        uint8_t fr[24], ft[56];
        wr_le64(fr + 0,  f->size);
        wr_le32(fr + 8,  f->first_row);
        wr_le32(fr + 12, f->num_rows);
        wr_le32(fr + 16, 0);
        wr_le32(fr + 20, exe);
        bb_append(&file_tlv, fr, 24);
        memset(ft, 0, sizeof(ft));
        wr_le64(ft + 0,  1);
        wr_le64(ft + 8,  f->size);
        wr_le64(ft + 16, f->size);
        wr_le64(ft + 24, f->num_rows);
        bb_append(&ftyp_tlv, ft, 56);
        bb_append(&fstr_tlv, f->rel, strlen(f->rel) + 1);
    }
    /* *PFSmetadata entry */
    {
        uint8_t fr[24], ft[56];
        wr_le64(fr + 0,  meta_plain_len);
        wr_le32(fr + 8,  total_file_rows);
        wr_le32(fr + 12, n_meta_u);
        wr_le32(fr + 16, 1001);
        wr_le32(fr + 20, 0);
        bb_append(&file_tlv, fr, 24);
        memset(ft, 0, sizeof(ft));
        wr_le64(ft + 0,  1);
        wr_le64(ft + 8,  meta_plain_len);
        wr_le64(ft + 16, meta_plain_len);
        wr_le64(ft + 24, n_meta_u);
        bb_append(&ftyp_tlv, ft, 56);
        static const char pm_name[] = "*PFSmetadata";
        bb_append(&fstr_tlv, pm_name, sizeof(pm_name));
    }

    uint8_t *ibcl0 = (uint8_t *)xmalloc(total_rows);
    uint8_t *ibcl1 = (uint8_t *)xcalloc(1, total_rows);
    uint8_t *i2ob  = (uint8_t *)xmalloc(total_rows * 40);
    uint8_t *i2op  = (uint8_t *)xmalloc(total_rows * 16);
    for (size_t i = 0; i < total_rows; i++) {
        const meta18_row_t *r = &m18_rows[i];
        ibcl0[i] = r->ibcl;
        uint8_t *b = i2ob + i * 40;
        wr_le64(b + 0,  r->co);
        wr_le32(b + 8,  r->cs);
        wr_le32(b + 12, r->ps);
        wr_le32(b + 16, r->c0);
        wr_le32(b + 20, r->c1);
        wr_le32(b + 24, r->blk);
        wr_le32(b + 28, 0);
        wr_le32(b + 32, 1);
        wr_le32(b + 36, r->flag);
        uint8_t *p = i2op + i * 16;
        wr_le64(p + 0, r->co);
        wr_le64(p + 8, r->co >> 16);
    }
    uint8_t twek[20]; memset(twek, 0, sizeof(twek));
    wr_le32(twek + 4, N);

    bytebuf_t plain18; bb_init(&plain18, (size_t)N * 36 + total_rows * 114 + 4096);
    tlv_append(&plain18, "phdr", 1, phdr, sizeof(phdr));
    tlv_append(&plain18, "file", 2, file_tlv.data, file_tlv.len);
    tlv_append(&plain18, "ftyp", 1, ftyp_tlv.data, ftyp_tlv.len);
    tlv_append(&plain18, "ibcl", 1, ibcl0, total_rows);
    tlv_append(&plain18, "ibcl", 1, ibcl1, total_rows);
    tlv_append(&plain18, "i2ob", 1, i2ob,  total_rows * 40);
    tlv_append(&plain18, "i2op", 1, i2op,  total_rows * 16);
    tlv_append(&plain18, "ihsh", 1, ihsh_arr, total_rows * 48);
    tlv_append(&plain18, "rhsh", 1, rhsh_arr, total_rows * 8);
    tlv_append(&plain18, "fstr", 1, fstr_tlv.data, fstr_tlv.len);
    tlv_append(&plain18, "twek", 1, twek, sizeof(twek));
    tlv_append(&plain18, "obdg", 1, digests, (size_t)N * 32);
    tlv_append(&plain18, "obcc", 1, obcc_arr, (size_t)N * 4);
    tlv_append(&plain18, "pgpl", 1, m300_b, 48);
    tlv_append(&plain18, "pgil", 1, m300_b, 48);
    tlv_append(&plain18, "pgpi", 1, m300_b, 48);
    tlv_append(&plain18, "pgpu", 1, m300_b, 48);
    tlv_append(&plain18, "gitt", 1, donor->gitt, donor->sz_gitt);
    tlv_append(&plain18, "gith", 1, donor->gith, donor->sz_gith);
    size_t pad_rem = (16 - ((plain18.len + 16) % 16)) % 16;
    uint8_t zpad[16]; memset(zpad, 0, sizeof(zpad));
    tlv_append(&plain18, "zero", 1, zpad, pad_rem);

    free(ibcl0); free(ibcl1); free(i2ob); free(i2op);
    bb_free(&file_tlv); bb_free(&ftyp_tlv); bb_free(&fstr_tlv);

    uint8_t *m18_enc = (uint8_t *)xmalloc(plain18.len);
    ppr_xts_ctx m18_ctx;
    ppr_xts_init(&m18_ctx, M18_DATA_KEY, M18_TWEAK_KEY);
    ppr_xts_encrypt(&m18_ctx, M18_TWEAK_VAL, plain18.data, m18_enc, plain18.len);
    size_t m18_enc_len = plain18.len;
    bb_free(&plain18);

    uint32_t cnt_blks = cnt_size / BLOCK_SZ;
    size_t crc_buf_len = (size_t)(1 + T + cnt_blks) * 4;
    uint8_t *crc_buf = (uint8_t *)xmalloc(crc_buf_len);
    wr_le32(crc_buf, fih_crc);
    memcpy(crc_buf + 4, crcs_outer, (size_t)T * 4);
    for (uint32_t b = 0; b < cnt_blks; b++) {
        wr_le32(crc_buf + (size_t)(1 + T + b) * 4, ppr_crc32c(cnt + (size_t)b * BLOCK_SZ, BLOCK_SZ));
    }

    char crc_zip_name[128];
    snprintf(crc_zip_name, sizeof(crc_zip_name), "config/%s/playgo-chunk.crc", donor->content_id);
    zip_entry_t si_entries[7] = {
        { "common/etc/naps_meta_18.dat",  m18_enc,      m18_enc_len },
        { "common/etc/naps_meta_300.dat", m300_b,       48 },
        { "common/etc/naps_meta_301.dat", m300_b,       48 },
        { "common/etc/naps_meta_302.dat", m300_b,       48 },
        { "common/etc/naps_meta_308.dat", m300_b,       48 },
        { "common/etc/playgo-chunk.dat",  playgo_chunk, donor->sz_1001 },
        { crc_zip_name,                   crc_buf,      crc_buf_len },
    };
    bytebuf_t si_zip; bb_init(&si_zip, m18_enc_len + crc_buf_len + 4096);
    build_stored_zip(si_entries, 7, &si_zip);

    uint64_t final_size = cnt_off + cnt_size + si_zip.len;
    if (pwrite_all(out_fd, si_zip.data, si_zip.len, cnt_off + cnt_size) != 0) return -1;
    if (ftruncate(out_fd, (off_t)final_size) != 0) {
        fprintf(stderr, "ftruncate failed: %s\n", strerror(errno));
        return -1;
    }

    /* 14. Write final FIH block at offset 0 */
    if (pwrite_all(out_fd, fih, BLOCK_SZ, 0) != 0) return -1;

    double dt = now_sec() - t0;
    fprintf(stderr, "[pprpack] DONE: %" PRIu64 " bytes (%.2f GiB) in %.2f s (%.1f MiB/s)\n",
            final_size, (double)final_size / (1024.0 * 1024.0 * 1024.0), dt,
            dt > 0 ? ((double)bytes_streamed / (1024.0 * 1024.0)) / dt : 0.0);

    bb_free(&si_zip);
    free(crc_buf);
    free(m18_enc);
    free(cnt);
    free(imagedigs);
    free(playgo_chunk);
    bb_free(&playgo_ht);
    bb_free(&playgo_ficm);
    free(digests); free(crcs_outer); free(obcc_arr); free(ihsh_arr); free(rhsh_arr);
    free(m18_rows);
    free(afid_files); free(file_nodes); free(dirs_pre);
    free_dir_tree(uroot);
    return 0;
}

/* ================================================================ Subcommands */

static int cmd_pack(int argc, char **argv) {
    const char *src_dir = NULL;
    const char *out_path = NULL;
    const char *donor_path = NULL;
    const char *mod_path = NULL;
    const char *param_path = NULL;
    const char *icon_path = NULL;
    int n_threads = 8;

    typedef struct { const char *rel; const char *path; } add_spec_t;
    add_spec_t adds[64];
    int n_adds = 0;

    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--src") == 0 && i + 1 < argc) src_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--donor") == 0 && i + 1 < argc) donor_path = argv[++i];
        else if (strcmp(argv[i], "--modulus") == 0 && i + 1 < argc) mod_path = argv[++i];
        else if (strcmp(argv[i], "--param") == 0 && i + 1 < argc) param_path = argv[++i];
        else if (strcmp(argv[i], "--icon") == 0 && i + 1 < argc) icon_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eboot-last") == 0) g_eboot_last = 1;
        else if (strcmp(argv[i], "--add-file") == 0 && i + 1 < argc) {
            char *arg = argv[++i];
            char *eq = strchr(arg, '=');
            if (!eq || n_adds >= 64) { fprintf(stderr, "Bad --add-file REL=PATH\n"); return 1; }
            *eq = '\0';
            adds[n_adds].rel = arg;
            adds[n_adds].path = eq + 1;
            n_adds++;
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }
    if (!src_dir || !out_path || !donor_path || !mod_path) {
        fprintf(stderr, "Usage: pprpack pack --src DIR --out PKG --donor DONOR --modulus MOD.hex [--eboot-last] [--add-file REL=PATH] [--param FILE] [--icon FILE] [--threads N]\n");
        return 1;
    }

    uint8_t modulus[384];
    if (load_modulus_hex(mod_path, modulus) != 0) return 1;

    int dfd = open(donor_path, O_RDONLY);
    if (dfd < 0) { fprintf(stderr, "Open donor %s failed: %s\n", donor_path, strerror(errno)); return 1; }
    struct stat dst;
    if (fstat(dfd, &dst) != 0) { close(dfd); return 1; }
    donor_t donor;
    if (load_donor_from_fd(dfd, (uint64_t)dst.st_size, &donor, NULL, NULL, NULL, NULL) != 0) {
        close(dfd); return 1;
    }
    close(dfd);

    uint8_t *param_buf = NULL; size_t param_len = 0;
    if (param_path) {
        param_buf = read_entire_file(param_path, &param_len);
        if (!param_buf) return 1;
    } else {
        char p2[2048];
        snprintf(p2, sizeof(p2), "%s/sce_sys/param.json", src_dir);
        struct stat st;
        if (stat(p2, &st) == 0) param_buf = read_entire_file(p2, &param_len);
        else { param_buf = (uint8_t *)xmalloc(donor.sz_2000); memcpy(param_buf, donor.cnt_2000, donor.sz_2000); param_len = donor.sz_2000; }
    }

    uint8_t *icon_buf = NULL; size_t icon_len = 0;
    if (icon_path) {
        icon_buf = read_entire_file(icon_path, &icon_len);
        if (!icon_buf) return 1;
    } else {
        char p2[2048];
        snprintf(p2, sizeof(p2), "%s/sce_sys/icon0.png", src_dir);
        struct stat st;
        if (stat(p2, &st) == 0) icon_buf = read_entire_file(p2, &icon_len);
        else { icon_buf = (uint8_t *)xmalloc(donor.sz_1200); memcpy(icon_buf, donor.cnt_1200, donor.sz_1200); icon_len = donor.sz_1200; }
    }

    file_node_t **files = NULL; size_t n_files = 0, cap_files = 0;
    walk_source_dir(src_dir, "", &files, &n_files, &cap_files);

    /* Inject generated sce_sys files from donor */
    uint8_t *k_cp = (uint8_t *)xmalloc(donor.sz_keystone);    memcpy(k_cp, donor.keystone, donor.sz_keystone);
    uint8_t *r_cp = (uint8_t *)xmalloc(donor.sz_right_sprx);  memcpy(r_cp, donor.right_sprx, donor.sz_right_sprx);
    uint8_t *v_cp = (uint8_t *)xmalloc(donor.sz_pfs_version); memcpy(v_cp, donor.pfs_version, donor.sz_pfs_version);
    upsert_file(&files, &n_files, &cap_files, "sce_sys/keystone",         NULL, k_cp, donor.sz_keystone, 0);
    upsert_file(&files, &n_files, &cap_files, "sce_sys/about/right.sprx", NULL, r_cp, donor.sz_right_sprx, 0);
    upsert_file(&files, &n_files, &cap_files, "sce_sys/pfs-version.dat",  NULL, v_cp, donor.sz_pfs_version, 0);

    for (int i = 0; i < n_adds; i++) {
        struct stat st;
        if (stat(adds[i].path, &st) != 0) {
            fprintf(stderr, "Cannot stat --add-file %s: %s\n", adds[i].path, strerror(errno));
            return 1;
        }
        upsert_file(&files, &n_files, &cap_files, adds[i].rel, adds[i].path, NULL, (uint64_t)st.st_size, 0);
    }

    int ofd = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { fprintf(stderr, "Open out %s failed: %s\n", out_path, strerror(errno)); return 1; }

    int rc = build_ppr_pkg(ofd, &donor, modulus, param_buf, param_len, icon_buf, icon_len,
                           files, n_files, NULL, n_threads);
    close(ofd);
    for (size_t i = 0; i < n_files; i++) {
        free(files[i]->rel); free(files[i]->name); free(files[i]->src_path); free(files[i]->inline_data);
        free(files[i]);
    }
    free(files);
    free(param_buf); free(icon_buf);
    donor_free(&donor);
    return rc == 0 ? 0 : 1;
}

static int cmd_patch_eboot(int argc, char **argv) {
    const char *pkg_path = NULL;
    const char *eboot_path = NULL;
    const char *mod_path = NULL;
    int n_threads = 8;

    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--pkg") == 0 && i + 1 < argc) pkg_path = argv[++i];
        else if (strcmp(argv[i], "--eboot") == 0 && i + 1 < argc) eboot_path = argv[++i];
        else if (strcmp(argv[i], "--modulus") == 0 && i + 1 < argc) mod_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (!pkg_path || !eboot_path || !mod_path) {
        fprintf(stderr, "Usage: pprpack patch-eboot --pkg PKG --eboot NEW_EBOOT.bin --modulus MOD.hex [--threads N]\n");
        return 1;
    }

    uint8_t modulus[384];
    if (load_modulus_hex(mod_path, modulus) != 0) return 1;

    struct stat est;
    if (stat(eboot_path, &est) != 0) {
        fprintf(stderr, "Cannot stat %s: %s\n", eboot_path, strerror(errno));
        return 1;
    }

    int fd = open(pkg_path, O_RDWR);
    if (fd < 0) { fprintf(stderr, "Open %s O_RDWR failed: %s\n", pkg_path, strerror(errno)); return 1; }
    struct stat pst;
    if (fstat(fd, &pst) != 0) { close(fd); return 1; }

    donor_t donor;
    tlv_rec_t *recs = NULL; size_t rcnt = 0;
    uint8_t *crc_buf = NULL; size_t crc_len = 0;
    if (load_donor_from_fd(fd, (uint64_t)pst.st_size, &donor, &recs, &rcnt, &crc_buf, &crc_len) != 0) {
        close(fd); return 1;
    }

    const tlv_rec_t *r_file = tlv_find(recs, rcnt, "file", 0);
    const tlv_rec_t *r_fstr = tlv_find(recs, rcnt, "fstr", 0);
    const tlv_rec_t *r_i2ob = tlv_find(recs, rcnt, "i2ob", 0);
    const tlv_rec_t *r_obdg = tlv_find(recs, rcnt, "obdg", 0);
    const tlv_rec_t *r_obcc = tlv_find(recs, rcnt, "obcc", 0);
    const tlv_rec_t *r_ihsh = tlv_find(recs, rcnt, "ihsh", 0);
    const tlv_rec_t *r_rhsh = tlv_find(recs, rcnt, "rhsh", 0);
    if (!r_file || !r_fstr || !r_i2ob || !r_obdg || !r_obcc || !r_ihsh || !r_rhsh) {
        fprintf(stderr, "Missing required TLV in existing package\n");
        close(fd); return 1;
    }

    size_t n_entries = r_file->len / 24;
    if (n_entries < 2) { fprintf(stderr, "Package has too few files\n"); close(fd); return 1; }
    size_t n_real = n_entries - 1; /* last is *PFSmetadata */

    /* Parse file names from fstr */
    const char **names = (const char **)xmalloc(n_entries * sizeof(char *));
    const char *sp = (const char *)r_fstr->data;
    const char *send = sp + r_fstr->len;
    for (size_t i = 0; i < n_entries; i++) {
        if (sp >= send) { fprintf(stderr, "Truncated fstr\n"); close(fd); return 1; }
        names[i] = sp;
        sp += strlen(sp) + 1;
    }

    if (strcasecmp(names[n_real - 1], "eboot.bin") != 0) {
        fprintf(stderr, "patch-eboot requires --eboot-last package (last AFID file is '%s', not 'eboot.bin')\n",
                names[n_real - 1]);
        close(fd); return 1;
    }

    uint32_t eboot_first_row = rd_le32(r_file->data + (n_real - 1) * 24 + 8);
    uint32_t eboot_first_blk = rd_le32(r_i2ob->data + (size_t)eboot_first_row * 40 + 24);
    fprintf(stderr, "[patch-eboot] keeping %zu prefix files (%u blocks, %u rows), replacing eboot.bin (%" PRIu64 " -> %" PRIu64 " bytes)\n",
            n_real - 1, eboot_first_blk, eboot_first_row,
            rd_le64(r_file->data + (n_real - 1) * 24), (uint64_t)est.st_size);

    g_eboot_last = 1;
    file_node_t **files = NULL; size_t n_files = 0, cap_files = 0;
    for (size_t i = 0; i < n_real - 1; i++) {
        uint64_t sz = rd_le64(r_file->data + i * 24);
        upsert_file(&files, &n_files, &cap_files, names[i], NULL, NULL, sz, 1);
    }
    upsert_file(&files, &n_files, &cap_files, "eboot.bin", eboot_path, NULL, (uint64_t)est.st_size, 0);

    existing_prefix_t pfx;
    pfx.digests_prefix = r_obdg->data;
    pfx.crcs_prefix    = (const uint32_t *)(crc_buf + 4); /* skip block 0 FIH crc */
    pfx.obcc_prefix    = (const uint32_t *)r_obcc->data;
    pfx.ihsh_prefix    = r_ihsh->data;
    pfx.rhsh_prefix    = r_rhsh->data;
    pfx.prefix_blks    = eboot_first_blk;
    pfx.prefix_rows    = eboot_first_row;

    int rc = build_ppr_pkg(fd, &donor, modulus,
                           donor.cnt_2000, donor.sz_2000,
                           donor.cnt_1200, donor.sz_1200,
                           files, n_files, &pfx, n_threads);
    close(fd);
    for (size_t i = 0; i < n_files; i++) {
        free(files[i]->rel); free(files[i]->name); free(files[i]->src_path);
        free(files[i]);
    }
    free(files);
    free(names);
    free(crc_buf);
    tlv_free_all(recs, rcnt);
    donor_free(&donor);
    return rc == 0 ? 0 : 1;
}


static int cmd_patch_param(int argc, char **argv) {
    const char *pkg_path = NULL;
    const char *param_path = NULL;
    const char *mod_path = NULL;
    int n_threads = 8;

    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--pkg") == 0 && i + 1 < argc) pkg_path = argv[++i];
        else if (strcmp(argv[i], "--param") == 0 && i + 1 < argc) param_path = argv[++i];
        else if (strcmp(argv[i], "--modulus") == 0 && i + 1 < argc) mod_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (!pkg_path || !param_path || !mod_path) {
        fprintf(stderr, "Usage: pprpack patch-param --pkg PKG --param NEW_PARAM.json --modulus MOD.hex [--threads N]\n");
        return 1;
    }

    uint8_t modulus[384];
    if (load_modulus_hex(mod_path, modulus) != 0) return 1;

    size_t param_len = 0;
    uint8_t *param_buf = read_entire_file(param_path, &param_len);
    if (!param_buf) return 1;

    int fd = open(pkg_path, O_RDWR);
    if (fd < 0) { fprintf(stderr, "Open pkg %s failed: %s\n", pkg_path, strerror(errno)); free(param_buf); return 1; }
    struct stat pst;
    if (fstat(fd, &pst) != 0) { close(fd); free(param_buf); return 1; }

    donor_t donor;
    tlv_rec_t *recs = NULL; size_t rcnt = 0;
    uint8_t *crc_buf = NULL; size_t crc_len = 0;
    if (load_donor_from_fd(fd, (uint64_t)pst.st_size, &donor, &recs, &rcnt, &crc_buf, &crc_len) != 0) {
        close(fd); free(param_buf); return 1;
    }

    const tlv_rec_t *r_file = tlv_find(recs, rcnt, "file", 0);
    const tlv_rec_t *r_fstr = tlv_find(recs, rcnt, "fstr", 0);
    const tlv_rec_t *r_i2ob = tlv_find(recs, rcnt, "i2ob", 0);
    const tlv_rec_t *r_obdg = tlv_find(recs, rcnt, "obdg", 0);
    const tlv_rec_t *r_obcc = tlv_find(recs, rcnt, "obcc", 0);
    const tlv_rec_t *r_ihsh = tlv_find(recs, rcnt, "ihsh", 0);
    const tlv_rec_t *r_rhsh = tlv_find(recs, rcnt, "rhsh", 0);
    if (!r_file || !r_fstr || !r_i2ob || !r_obdg || !r_obcc || !r_ihsh || !r_rhsh || !crc_buf) {
        fprintf(stderr, "Package missing required META18 records for patch-param\n");
        close(fd); free(param_buf); return 1;
    }

    size_t n_entries = r_file->len / 24;
    if (n_entries < 2) { fprintf(stderr, "Package has too few files\n"); close(fd); free(param_buf); return 1; }
    size_t n_real = n_entries - 1;

    const char **names = (const char **)xmalloc(n_entries * sizeof(char *));
    const char *sp = (const char *)r_fstr->data;
    const char *send = sp + r_fstr->len;
    for (size_t i = 0; i < n_entries; i++) {
        if (sp >= send) { fprintf(stderr, "Truncated fstr\n"); close(fd); free(param_buf); return 1; }
        names[i] = sp;
        sp += strlen(sp) + 1;
    }

    if (strcasecmp(names[n_real - 1], "eboot.bin") == 0) {
        g_eboot_last = 1;
    }
    uint64_t last_sz        = rd_le64(r_file->data + (n_real - 1) * 24);
    uint32_t last_first_row = rd_le32(r_file->data + (n_real - 1) * 24 + 8);
    uint32_t last_n_rows    = rd_le32(r_file->data + (n_real - 1) * 24 + 12);
    uint32_t last_first_blk = rd_le32(r_i2ob->data + (size_t)last_first_row * 40 + 24);
    uint32_t last_n_blks    = last_sz ? (uint32_t)((last_sz + BLOCK_SZ - 1) / BLOCK_SZ) : 0;
    uint32_t all_data_blks  = last_first_blk + last_n_blks;
    uint32_t all_data_rows  = last_first_row + last_n_rows;

    fprintf(stderr, "[patch-param] preserving all %zu AFID files (%u blocks, %u rows), updating cnt_2000 param.json (%zu bytes)\n",
            n_real, all_data_blks, all_data_rows, param_len);

    file_node_t **files = NULL; size_t n_files = 0, cap_files = 0;
    for (size_t i = 0; i < n_real; i++) {
        uint64_t sz = rd_le64(r_file->data + i * 24);
        upsert_file(&files, &n_files, &cap_files, names[i], NULL, NULL, sz, 1);
    }

    existing_prefix_t pfx;
    pfx.digests_prefix = r_obdg->data;
    pfx.crcs_prefix    = (const uint32_t *)(crc_buf + 4);
    pfx.obcc_prefix    = (const uint32_t *)r_obcc->data;
    pfx.ihsh_prefix    = r_ihsh->data;
    pfx.rhsh_prefix    = r_rhsh->data;
    pfx.prefix_blks    = all_data_blks;
    pfx.prefix_rows    = all_data_rows;

    int rc = build_ppr_pkg(fd, &donor, modulus,
                           param_buf, param_len,
                           donor.cnt_1200, donor.sz_1200,
                           files, n_files, &pfx, n_threads);
    close(fd);
    for (size_t i = 0; i < n_files; i++) {
        free(files[i]->rel); free(files[i]->name); free(files[i]->src_path);
        free(files[i]);
    }
    free(files); free(names); free(crc_buf); free(param_buf);
    tlv_free_all(recs, rcnt);
    donor_free(&donor);
    return rc == 0 ? 0 : 1;
}

static int cmd_patch_installed_libc(int argc, char **argv) {
    const char *pkg_path  = NULL;
    const char *crc_path  = NULL;
    const char *libc_path = NULL;
    const char *mod_path  = NULL;

    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--pkg") == 0 && i + 1 < argc) pkg_path = argv[++i];
        else if (strcmp(argv[i], "--crc") == 0 && i + 1 < argc) crc_path = argv[++i];
        else if (strcmp(argv[i], "--libc") == 0 && i + 1 < argc) libc_path = argv[++i];
        else if (strcmp(argv[i], "--modulus") == 0 && i + 1 < argc) mod_path = argv[++i];
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); return 1; }
    }
    if (!pkg_path || !crc_path || !libc_path || !mod_path) {
        fprintf(stderr, "Usage: pprpack patch-installed-libc --pkg APP.pkg --crc APP.crc --libc SIGNED_LIBC.prx --modulus MOD.hex\n");
        return 1;
    }

    double t0 = now_sec();
    uint8_t modulus[384];
    if (load_modulus_hex(mod_path, modulus) != 0) return 1;

    size_t libc_len = 0;
    uint8_t *libc_buf = read_entire_file(libc_path, &libc_len);
    if (!libc_buf) { fprintf(stderr, "Cannot read %s\n", libc_path); return 1; }
    uint32_t lmagic = rd_le32(libc_buf);
    if (lmagic != 0xEEF51454u) {
        fprintf(stderr, "ERROR: %s is NOT a signed fSELF (magic=0x%08x, expected 0xEEF51454)\n", libc_path, lmagic);
        free(libc_buf);
        return 1;
    }
    if (libc_len > 21u * BLOCK_SZ) {
        fprintf(stderr, "ERROR: signed libc.prx (%zu bytes) exceeds 21 blocks\n", libc_len);
        free(libc_buf);
        return 1;
    }
    fprintf(stderr, "[patch-installed-libc] signed libc.prx: %zu bytes (magic=0x%08x)\n", libc_len, lmagic);

    int pkg_fd = open(pkg_path, O_RDWR);
    if (pkg_fd < 0) { fprintf(stderr, "open %s O_RDWR failed: %s\n", pkg_path, strerror(errno)); free(libc_buf); return 1; }
    struct stat pst;
    if (fstat(pkg_fd, &pst) != 0) { close(pkg_fd); free(libc_buf); return 1; }
    uint64_t pkg_sz = (uint64_t)pst.st_size;

    uint8_t fih[BLOCK_SZ];
    if (pread_all(pkg_fd, fih, BLOCK_SZ, 0) != 0) { close(pkg_fd); free(libc_buf); return 1; }
    if (memcmp(fih, "\x7f""FIH", 4) != 0) { fprintf(stderr, "Bad FIH magic\n"); close(pkg_fd); free(libc_buf); return 1; }

    uint64_t pfs_off  = rd_le64(fih + 0x10);
    uint64_t pfs_size = rd_le64(fih + 0x18);
    uint64_t sb_off   = rd_le64(fih + 0x20);
    uint64_t cnt_off  = rd_le64(fih + 0x58);
    uint32_t N        = rd_le32(fih + 0x90);
    uint32_t T        = (uint32_t)(pfs_size / BLOCK_SZ);
    uint32_t sb_blk   = (uint32_t)((sb_off - pfs_off) / BLOCK_SZ);
    uint32_t ino_blk  = sb_blk + 1u;
    uint32_t next_meta = sb_blk + 4u;

    uint64_t cnt_size = pkg_sz - cnt_off;
    uint32_t cnt_blks = (uint32_t)(cnt_size / BLOCK_SZ);
    fprintf(stderr, "[patch-installed-libc] T=%u N=%u sb_blk=%u cnt_off=0x%" PRIx64 " cnt_blks=%u\n",
            T, N, sb_blk, cnt_off, cnt_blks);

    uint8_t *cnt = (uint8_t *)xmalloc(cnt_size);
    if (pread_all(pkg_fd, cnt, cnt_size, cnt_off) != 0) { fprintf(stderr, "read CNT failed\n"); return 1; }
    if (memcmp(cnt, "\x7f""CNT", 4) != 0) { fprintf(stderr, "Bad CNT magic\n"); return 1; }

    /* Parse CNT item table (14 items at e0100) */
    uint32_t e0100_off = rd_be32(cnt + 0x18);
    uint32_t item_off[14], item_len[14], item_eid[14];
    for (int i = 0; i < 14; i++) {
        const uint8_t *row = cnt + e0100_off + i * 32;
        item_eid[i] = rd_be32(row + 0);
        item_off[i] = rd_be32(row + 16);
        item_len[i] = rd_be32(row + 20);
    }
    if (item_eid[6] != 0x040Au || item_len[6] != (uint32_t)((size_t)T * 32)) {
        fprintf(stderr, "Unexpected CNT item 6: eid=0x%x len=%u (expected %zu)\n", item_eid[6], item_len[6], (size_t)T * 32);
        return 1;
    }

    /* Extract digests[0..T-1] by reversing imagedigs */
    uint8_t *digests = (uint8_t *)xmalloc((size_t)T * 32);
    const uint8_t *imagedigs = cnt + item_off[6];
    for (uint32_t b = 0; b < T; b++) {
        const uint8_t *src = imagedigs + (size_t)b * 32;
        uint8_t *dst = digests + (size_t)b * 32;
        for (int k = 0; k < 32; k++) dst[k] = src[31 - k];
    }

    /* Read app.crc */
    size_t crc_len = 0;
    uint8_t *crc_buf = read_entire_file(crc_path, &crc_len);
    size_t expected_crc_len = (size_t)(1u + T + cnt_blks) * 4;
    if (!crc_buf || crc_len != expected_crc_len) {
        fprintf(stderr, "app.crc size mismatch: got %zu expected %zu\n", crc_len, expected_crc_len);
        return 1;
    }
    uint32_t *crcs_outer = (uint32_t *)(crc_buf + 4);

    /* 1. Overwrite pfs blk 3..23 (21 blocks) with signed libc.prx + zero padding */
    uint8_t *libc_padded = (uint8_t *)xcalloc(21u, BLOCK_SZ);
    memcpy(libc_padded, libc_buf, libc_len);
    if (pwrite_all(pkg_fd, libc_padded, 21u * BLOCK_SZ, pfs_off + 3ULL * BLOCK_SZ) != 0) {
#ifdef __FreeBSD__
        fprintf(stderr, "pwrite libc.prx failed errno=%d (%s) st_flags=0x%x\n", errno, strerror(errno), (unsigned)pst.st_flags); return 1;
#else
        (void)pst;
        fprintf(stderr, "pwrite libc.prx failed errno=%d (%s)\n", errno, strerror(errno)); return 1;
#endif
    }
    for (uint32_t i = 0; i < 21u; i++) {
        uint32_t b = 3u + i;
        const uint8_t *blk = libc_padded + (size_t)i * BLOCK_SZ;
        ppr_sha3_256(blk, BLOCK_SZ, digests + (size_t)b * 32);
        crcs_outer[b] = ppr_crc32c(blk, BLOCK_SZ);
    }
    free(libc_padded);
    free(libc_buf);

    /* 2. Locate inner PFS superblock in pfs blk [N-64 .. N-1] */
    uint8_t tmp_blk[BLOCK_SZ];
    uint32_t meta_phys_first_blk = 0;
    uint32_t inode_blocks = 0;
    for (uint32_t b = (N > 64u ? N - 64u : 0); b < N; b++) {
        if (pread_all(pkg_fd, tmp_blk, BLOCK_SZ, pfs_off + (uint64_t)b * BLOCK_SZ) != 0) return 1;
        if (rd_le64(tmp_blk + 0) == 2ULL && rd_le64(tmp_blk + 8) == 0x01332A0BULL && rd_le32(tmp_blk + 0x1C) == 24u) {
            meta_phys_first_blk = b;
            inode_blocks = (uint32_t)rd_le64(tmp_blk + 0x40);
            break;
        }
    }
    if (!meta_phys_first_blk) {
        fprintf(stderr, "Could not locate inner PFS superblock!\n");
        return 1;
    }
    fprintf(stderr, "[patch-installed-libc] inner PFS sb at pfs blk %u (inode_blocks=%u)\n", meta_phys_first_blk, inode_blocks);

    /* 2a. Patch sce_module/libc.prx dinode (afid == 3) in inner_ino */
    uint64_t old_libc_sz = 0;
    int patched_ino = 0;
    for (uint32_t ib = 0; ib < inode_blocks && !patched_ino; ib++) {
        uint32_t b = meta_phys_first_blk + 1u + ib;
        if (pread_all(pkg_fd, tmp_blk, BLOCK_SZ, pfs_off + (uint64_t)b * BLOCK_SZ) != 0) return 1;
        for (uint32_t off = 0; off + DINODE_INNER <= BLOCK_SZ; off += DINODE_INNER) {
            uint8_t *di = tmp_blk + off;
            uint32_t afid = rd_le32(di + 0x68);
            uint64_t sz   = rd_le64(di + 0x08);
            if (afid == 3u && sz > 1000000ULL && sz <= 21ULL * BLOCK_SZ) {
                old_libc_sz = sz;
                wr_le64(di + 0x08, (uint64_t)libc_len);
                wr_le64(di + 0x10, (uint64_t)libc_len);
                if (pwrite_all(pkg_fd, tmp_blk, BLOCK_SZ, pfs_off + (uint64_t)b * BLOCK_SZ) != 0) return 1;
                ppr_sha3_256(tmp_blk, BLOCK_SZ, digests + (size_t)b * 32);
                crcs_outer[b] = ppr_crc32c(tmp_blk, BLOCK_SZ);
                patched_ino = 1;
                fprintf(stderr, "[patch-installed-libc] patched inner dinode (pfs blk %u, afid=3): %" PRIu64 " -> %zu\n", b, old_libc_sz, libc_len);
                break;
            }
        }
    }
    if (!patched_ino) { fprintf(stderr, "Failed to find afid=3 dinode!\n"); return 1; }

    /* 2b. Patch apr_flt entry for sce_module/libc.prx */
    uint64_t target_hash = ppr_flt_hash_path("sce_module/libc.prx");
    uint64_t expected_val = (3ULL << 40) | old_libc_sz;
    uint64_t new_val      = (3ULL << 40) | (uint64_t)libc_len;
    int patched_flt = 0;
    for (uint32_t b = meta_phys_first_blk + 1u + inode_blocks; b < N && !patched_flt; b++) {
        if (pread_all(pkg_fd, tmp_blk, BLOCK_SZ, pfs_off + (uint64_t)b * BLOCK_SZ) != 0) return 1;
        if (memcmp(tmp_blk + 32, "\x7f""FLT", 4) == 0) {
            uint32_t nf = rd_le32(tmp_blk + 44);
            for (uint32_t i = 0; i < nf && 64u + (i + 1u) * 16u <= BLOCK_SZ; i++) {
                uint8_t *row = tmp_blk + 64u + i * 16u;
                if (rd_le64(row + 0) == target_hash && rd_le64(row + 8) == expected_val) {
                    wr_le64(row + 8, new_val);
                    if (pwrite_all(pkg_fd, tmp_blk, BLOCK_SZ, pfs_off + (uint64_t)b * BLOCK_SZ) != 0) return 1;
                    ppr_sha3_256(tmp_blk, BLOCK_SZ, digests + (size_t)b * 32);
                    crcs_outer[b] = ppr_crc32c(tmp_blk, BLOCK_SZ);
                    patched_flt = 1;
                    fprintf(stderr, "[patch-installed-libc] patched apr_flt (pfs blk %u): 0x%" PRIx64 " -> 0x%" PRIx64 "\n", b, expected_val, new_val);
                    break;
                }
            }
        }
    }
    if (!patched_flt) { fprintf(stderr, "Failed to find sce_module/libc.prx in apr_flt!\n"); return 1; }

    /* 3. Rebuild outer PFS indirect blocks for pfs_image.dat */
    ind_plan_t pfs_ind;
    plan_indirect(N, next_meta, &pfs_ind);
    if (emit_indirect_blocks(pkg_fd, pfs_off, 0, &pfs_ind, digests, crcs_outer) != 0) {
        fprintf(stderr, "emit_indirect_blocks failed\n"); return 1;
    }

    /* 4. Update outer inode table (dinode 3 = pfs_image.dat) */
    uint8_t out_ino[BLOCK_SZ];
    if (pread_all(pkg_fd, out_ino, BLOCK_SZ, pfs_off + (uint64_t)ino_blk * BLOCK_SZ) != 0) return 1;
    {
        uint8_t *di = out_ino + 3u * DINODE_OUTER;
        for (uint32_t j = 0; j < 12u; j++) {
            memcpy(di + 0x64 + j * SLOT_SZ, digests + (size_t)j * 32, 32);
            wr_le32(di + 0x64 + j * SLOT_SZ + 32, j);
        }
        for (int j = 0; j < 5; j++) {
            if (pfs_ind.ib[j]) {
                memcpy(di + 0x214 + j * SLOT_SZ, digests + (size_t)pfs_ind.ib[j] * 32, 32);
                wr_le32(di + 0x214 + j * SLOT_SZ + 32, pfs_ind.ib[j]);
            }
        }
    }
    ppr_sha3_256(out_ino, BLOCK_SZ, digests + (size_t)ino_blk * 32);
    crcs_outer[ino_blk] = ppr_crc32c(out_ino, BLOCK_SZ);
    if (pwrite_all(pkg_fd, out_ino, BLOCK_SZ, pfs_off + (uint64_t)ino_blk * BLOCK_SZ) != 0) return 1;

    /* 5. Update outer superblock + game_digest */
    uint8_t out_sb[BLOCK_SZ];
    if (pread_all(pkg_fd, out_sb, BLOCK_SZ, pfs_off + (uint64_t)sb_blk * BLOCK_SZ) != 0) return 1;
    memcpy(out_sb + 0xB8, digests + (size_t)ino_blk * 32, 32);
    memset(out_sb + 0x380, 0, 32);
    uint8_t sb_icv[32];
    ppr_sha3_256(out_sb, 0x5A0, sb_icv);
    memcpy(out_sb + 0x380, sb_icv, 32);
    uint8_t game_digest[32];
    ppr_sha3_256(out_sb, BLOCK_SZ, game_digest);
    memcpy(digests + (size_t)sb_blk * 32, game_digest, 32);
    crcs_outer[sb_blk] = ppr_crc32c(out_sb, BLOCK_SZ);
    if (pwrite_all(pkg_fd, out_sb, BLOCK_SZ, pfs_off + (uint64_t)sb_blk * BLOCK_SZ) != 0) return 1;

    /* 6. Update FIH */
    memcpy(fih + 0x30, game_digest, 32);
    memcpy(fih + 0x70, game_digest, 32);
    memcpy(fih + 0xD0, game_digest, 32);
    uint8_t fih_sha3[32];
    ppr_sha3_256(fih, BLOCK_SZ, fih_sha3);
    uint32_t fih_crc = ppr_crc32c(fih, BLOCK_SZ);
    wr_le32(crc_buf, fih_crc);
    if (pwrite_all(pkg_fd, fih, BLOCK_SZ, 0) != 0) return 1;

    /* 7. Update CNT in RAM and write back */
    uint8_t *imagedigs_mut = cnt + item_off[6];
    for (uint32_t b = 0; b < T; b++) {
        const uint8_t *src = digests + (size_t)b * 32;
        uint8_t *dst = imagedigs_mut + (size_t)b * 32;
        for (int k = 0; k < 32; k++) dst[k] = src[31 - k];
    }
    memcpy(cnt + 0x440, game_digest, 32);
    memcpy(cnt + 0x460, fih_sha3, 32);
    ppr_sha3_256(cnt + item_off[2], item_len[2], cnt + 0x520);
    ppr_sha3_256(cnt + item_off[6], item_len[6], cnt + 0x540);

    /* Update general digests e0080 (item 3) */
    uint8_t *e0080 = cnt + item_off[3];
    {
        ppr_sha3_ctx sc;
        uint8_t z32[32]; memset(z32, 0, sizeof(z32));
        ppr_sha3_init(&sc);
        ppr_sha3_update(&sc, cnt + 0x40, 0x38);
        ppr_sha3_update(&sc, game_digest, 32);
        ppr_sha3_update(&sc, z32, 32);
        ppr_sha3_final(&sc, e0080 + 0x20);

        memcpy(e0080 + 0x40, game_digest, 32);

        ppr_sha3_init(&sc);
        ppr_sha3_update(&sc, cnt + 0x00, 0x40);
        ppr_sha3_update(&sc, cnt + 0x400, 0x80);
        ppr_sha3_final(&sc, e0080 + 0x60);

        memcpy(e0080 + 0x20 + 11 * 32, game_digest, 32);
    }

    /* Update digest table e0001 (item 0) */
    uint8_t *e0001 = cnt + item_off[0];
    for (int i = 1; i < 14; i++) {
        ppr_sha3_256(cnt + item_off[i], item_len[i], e0001 + i * 32);
    }

    /* Header digests & RSA-3072 wrap */
    uint32_t body_off  = (uint32_t)rd_be64(cnt + 0x20);
    uint32_t body_size = (uint32_t)rd_be64(cnt + 0x28);
    ppr_sha3_256(cnt + 0x2000, item_off[5] - 0x2000, cnt + 0x100);
    {
        ppr_sha3_ctx sc;
        ppr_sha3_init(&sc);
        ppr_sha3_update(&sc, cnt + item_off[1], item_len[1]);
        ppr_sha3_update(&sc, cnt + item_off[2], item_len[2]);
        ppr_sha3_update(&sc, cnt + item_off[3], item_len[3]);
        ppr_sha3_update(&sc, cnt + item_off[4], 6 * 32);
        ppr_sha3_final(&sc, cnt + 0x120);
    }
    ppr_sha3_256(cnt + item_off[0], item_len[0], cnt + 0x140);
    ppr_sha3_256(cnt + body_off, body_size, cnt + 0x160);
    ppr_sha3_256(cnt, 0xFE0, cnt + 0xFE0);
    {
        uint8_t h_hdr[32];
        ppr_sha3_256(cnt, 0x1000, h_hdr);
        if (ppr_rsa3072_wrap(modulus, h_hdr, 32, cnt + 0x1000) != 0) {
            fprintf(stderr, "RSA-3072 wrap failed\n"); return 1;
        }
    }

    if (pwrite_all(pkg_fd, cnt, cnt_size, cnt_off) != 0) { fprintf(stderr, "pwrite CNT failed\n"); return 1; }
    fsync(pkg_fd);
    close(pkg_fd);

    /* 8. Update CNT CRCs in crc_buf and write app.crc */
    for (uint32_t b = 0; b < cnt_blks; b++) {
        wr_le32(crc_buf + (size_t)(1u + T + b) * 4, ppr_crc32c(cnt + (size_t)b * BLOCK_SZ, BLOCK_SZ));
    }
    int crc_fd = open(crc_path, O_WRONLY | O_TRUNC);
    if (crc_fd < 0 || pwrite_all(crc_fd, crc_buf, crc_len, 0) != 0) {
        fprintf(stderr, "write %s failed\n", crc_path); return 1;
    }
    fsync(crc_fd);
    close(crc_fd);

    fprintf(stderr, "[patch-installed-libc] packageDigest=");
    for (int k = 0; k < 32; k++) fprintf(stderr, "%02X", cnt[0xFE0 + k]);
    fprintf(stderr, "\n[patch-installed-libc] DONE in %.2f s\n", now_sec() - t0);

    free(crc_buf);
    free(digests);
    free(cnt);
    return 0;
}

static int cmd_copy_file(int argc, char **argv) {
    if (argc < 2) return 1;
    size_t len = 0;
    uint8_t *buf = read_entire_file(argv[0], &len);
    if (!buf) { fprintf(stderr, "copy-file: read %s failed: %s\n", argv[0], strerror(errno)); return 1; }
    int fd = open(argv[1], O_WRONLY | O_CREAT | O_TRUNC, 0777);
    if (fd < 0) { fprintf(stderr, "copy-file: open %s failed: %s\n", argv[1], strerror(errno)); free(buf); return 1; }
    int rc = pwrite_all(fd, buf, len, 0);
    close(fd);
    fprintf(stderr, "[copy-file] %s -> %s (%zu bytes, magic=0x%08x, rc=%d)\n", argv[0], argv[1], len, len>=4?rd_le32(buf):0u, rc);
    free(buf);
    return rc == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
#if defined(__FreeBSD__) || defined(__PROSPERO__)
    if (argc < 2) {
        if (freopen("/data/pprpack/log.txt", "w", stderr) != NULL) {
            setvbuf(stderr, NULL, _IONBF, 0);
        }
    }
#endif
    char *file_argv[128];
    int file_argc = 0;
    if (argc < 2) {
        FILE *af = fopen("/data/pprpack/args.txt", "r");
        if (af) {
            file_argv[file_argc++] = argv[0] ? argv[0] : (char *)"pprpack";
            char line[2048];
            while (fgets(line, sizeof(line), af) && file_argc < 127) {
                size_t len = strlen(line);
                while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' || line[len - 1] == ' ' || line[len - 1] == '\t'))
                    line[--len] = '\0';
                char *p = line;
                while (*p == ' ' || *p == '\t') p++;
                if (*p == '\0' || *p == '#') continue;
                file_argv[file_argc++] = xstrdup(p);
            }
            fclose(af);
            argc = file_argc;
            argv = file_argv;
        }
    }
    if (argc < 2) {
        fprintf(stderr, "Usage: pprpack <pack|patch-eboot|patch-param|copy-file> [options...]\n");
        return 1;
    }
    int rc;
    if (strcmp(argv[1], "pack") == 0)        rc = cmd_pack(argc - 2, argv + 2);
    else if (strcmp(argv[1], "patch-eboot") == 0) rc = cmd_patch_eboot(argc - 2, argv + 2);
    else if (strcmp(argv[1], "patch-param") == 0) rc = cmd_patch_param(argc - 2, argv + 2);
    else if (strcmp(argv[1], "patch-installed-libc") == 0) rc = cmd_patch_installed_libc(argc - 2, argv + 2);
    else if (strcmp(argv[1], "copy-file") == 0) rc = cmd_copy_file(argc - 2, argv + 2);
    else {
        fprintf(stderr, "Unknown subcommand: %s\n", argv[1]);
        rc = 1;
    }
    fflush(stdout);
    fflush(stderr);
    return rc;
}

