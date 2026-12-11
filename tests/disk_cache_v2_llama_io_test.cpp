// Host TDD test for Commit 2 ggml-backend / ggml-vulkan-uma / llama_io_write_stream optimizations.
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-vulkan-uma.h"
#include "src/llama-io.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct MockVkBufCtx {
    std::vector<uint8_t> storage;
    bool host_accessible = true;
    bool host_cached = false;
    int  host_ptr_calls = 0;
    int  sync_host_read_calls = 0;
    int  sync_host_read_seq = 0;
    int  last_host_ptr_seq = 0;
    int  last_sync_seq = 0;
    int  event_seq = 0;
    int  get_tensor_calls = 0;
    int  get_tensor_2d_calls = 0;
    int  get_tensor_n_calls = 0;
    size_t max_batch_n = 0;
};

static const char * mock_buft_name(ggml_backend_buffer_type_t) { return "MockVK"; }
static ggml_backend_buffer_t mock_buft_alloc(ggml_backend_buffer_type_t, size_t) { return nullptr; }
static size_t mock_buft_align(ggml_backend_buffer_type_t) { return 32; }

static void mock_free_buf(ggml_backend_buffer_t buffer) { delete static_cast<MockVkBufCtx *>(buffer->context); }
static void * mock_get_base(ggml_backend_buffer_t buffer) { return static_cast<MockVkBufCtx *>(buffer->context)->storage.data(); }
static void mock_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<MockVkBufCtx *>(buffer->context);
    ++ctx->get_tensor_calls;
    const size_t base = static_cast<const uint8_t *>(tensor->data) - ctx->storage.data();
    std::memcpy(data, ctx->storage.data() + base + offset, size);
}
static void mock_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<MockVkBufCtx *>(buffer->context);
    const size_t base = static_cast<uint8_t *>(tensor->data) - ctx->storage.data();
    std::memcpy(ctx->storage.data() + base + offset, data, size);
}
static void mock_get_tensor_2d(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    auto * ctx = static_cast<MockVkBufCtx *>(buffer->context);
    ++ctx->get_tensor_2d_calls;
    const size_t base = static_cast<const uint8_t *>(tensor->data) - ctx->storage.data();
    for (size_t i = 0; i < n_copies; ++i) {
        std::memcpy(static_cast<uint8_t *>(data) + i * stride_data, ctx->storage.data() + base + offset + i * stride_tensor, size);
    }
}
static void mock_get_tensor_n(ggml_backend_buffer_t buffer, const ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    auto * ctx = static_cast<MockVkBufCtx *>(buffer->context);
    ++ctx->get_tensor_n_calls;
    if (n_tensors > ctx->max_batch_n) {
        ctx->max_batch_n = n_tensors;
    }
    for (size_t i = 0; i < n_tensors; ++i) {
        const size_t base = static_cast<const uint8_t *>(tensors[i]->data) - ctx->storage.data();
        std::memcpy(data[i], ctx->storage.data() + base + offsets[i], sizes[i]);
    }
}
static void * mock_get_host_ptr(ggml_backend_buffer_t buffer, const ggml_tensor * tensor) {
    auto * ctx = static_cast<MockVkBufCtx *>(buffer->context);
    ++ctx->host_ptr_calls;
    ctx->last_host_ptr_seq = ++ctx->event_seq;
    if (!ctx->host_accessible || !tensor->data) return nullptr;
    return tensor->data;
}
static bool mock_is_host_cached(ggml_backend_buffer_t buffer, const ggml_tensor *) {
    return static_cast<MockVkBufCtx *>(buffer->context)->host_cached;
}
static void mock_sync_host_read(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<MockVkBufCtx *>(buffer->context);
    ++ctx->sync_host_read_calls;
    ctx->last_sync_seq = ++ctx->event_seq;
}

static ggml_backend_buffer_i make_mock_buf_iface() {
    ggml_backend_buffer_i iface{};
    iface.free_buffer    = mock_free_buf;
    iface.get_base       = mock_get_base;
    iface.set_tensor     = mock_set_tensor;
    iface.get_tensor     = mock_get_tensor;
    iface.get_tensor_2d  = mock_get_tensor_2d;
    iface.get_tensor_n   = mock_get_tensor_n;
    iface.get_host_ptr   = mock_get_host_ptr;
    iface.is_host_cached = mock_is_host_cached;
    iface.sync_host_read = mock_sync_host_read;
    return iface;
}
static const ggml_backend_buffer_i g_mock_iface = make_mock_buf_iface();

static ggml_backend_buffer_type_i make_mock_buft_iface() {
    ggml_backend_buffer_type_i iface{};
    iface.get_name      = mock_buft_name;
    iface.alloc_buffer  = mock_buft_alloc;
    iface.get_alignment = mock_buft_align;
    iface.is_host       = [] (ggml_backend_buffer_type_t) { return false; };
    return iface;
}
static const ggml_backend_buffer_type_i g_mock_buft_iface = make_mock_buft_iface();

bool vec_write_cb(const void * data, size_t size, void * ud) {
    auto * out = static_cast<std::vector<uint8_t> *>(ud);
    const auto * p = static_cast<const uint8_t *>(data);
    out->insert(out->end(), p, p + size);
    return true;
}

} // namespace

int main() {
    // 1. Runtime UMA host-read bandwidth & coherence guard.
    {
        const size_t k256 = 256u << 10;
        assert(!ggml_vk_should_enable_uma_host_read(false, k256, 15000ULL, nullptr));
        assert(!ggml_vk_should_enable_uma_host_read(false, k256, 15000ULL, "1"));
        assert(!ggml_vk_should_enable_uma_host_read(true, k256, 15000ULL, "0"));
        assert(!ggml_vk_should_enable_uma_host_read(true, k256, 10500000ULL, nullptr));
        assert(ggml_vk_should_enable_uma_host_read(true, k256, 15000ULL, nullptr));
        assert(ggml_vk_should_enable_uma_host_read(true, k256, 0ULL, nullptr));
        // Jitter boundary around 1.0 GiB/s for 256 KiB (~244140 ns): 250 us -> < 1.0 GiB/s, 200 us -> > 1.0 GiB/s.
        assert(!ggml_vk_should_enable_uma_host_read(true, k256, 250000ULL, nullptr));
        assert(ggml_vk_should_enable_uma_host_read(true, k256, 200000ULL, nullptr));
    }

    // 2. view_src && !view_src->data guard (#131 safety).
    {
        ggml_backend_buffer_type buft{ g_mock_buft_iface, nullptr, nullptr };
        auto * mctx = new MockVkBufCtx();
        mctx->storage.resize(4096, 0xAB);
        mctx->host_cached = true;
        ggml_backend_buffer buf{ g_mock_iface, &buft, mctx, mctx->storage.size(), GGML_BACKEND_BUFFER_USAGE_ANY };

        ggml_tensor base{};
        base.buffer = &buf;
        base.data = mctx->storage.data();
        base.ne[0] = 256; base.ne[1] = 1; base.ne[2] = 1; base.ne[3] = 1;
        base.type = GGML_TYPE_F32;

        ggml_tensor view = base;
        view.view_src = &base;
        view.data = mctx->storage.data() + 64;
        base.data = nullptr;

        assert(ggml_backend_tensor_host_ptr(&view) == nullptr);
        assert(!ggml_backend_tensor_host_ptr_is_cached(&view));
        assert(mctx->host_ptr_calls == 0);
        delete mctx;
    }

    // 3. write_tensor_n batching on uncached VRAM vs direct host_ptr on cached UMA.
    {
        ggml_backend_buffer_type buft{ g_mock_buft_iface, nullptr, nullptr };
        constexpr size_t kSlices = 1024;
        constexpr size_t kSliceSz = 4096;
        auto * mctx = new MockVkBufCtx();
        mctx->storage.resize(kSlices * kSliceSz * 2);
        for (size_t i = 0; i < mctx->storage.size(); ++i) {
            mctx->storage[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        ggml_backend_buffer buf{ g_mock_iface, &buft, mctx, mctx->storage.size(), GGML_BACKEND_BUFFER_USAGE_ANY };

        ggml_tensor tensor{};
        tensor.buffer = &buf;
        tensor.data = mctx->storage.data();
        tensor.type = GGML_TYPE_I8;
        tensor.ne[0] = static_cast<int64_t>(mctx->storage.size());
        tensor.ne[1] = tensor.ne[2] = tensor.ne[3] = 1;
        tensor.nb[0] = 1;
        tensor.nb[1] = tensor.nb[2] = tensor.nb[3] = mctx->storage.size();

        std::vector<const ggml_tensor *> tensors(kSlices, &tensor);
        std::vector<size_t> offsets(kSlices), sizes(kSlices, kSliceSz);
        std::vector<uint8_t> expected;
        expected.reserve(kSlices * kSliceSz);
        for (size_t i = 0; i < kSlices; ++i) {
            offsets[i] = i * (kSliceSz * 2); // non-contiguous stride like v_trans
            expected.insert(expected.end(), mctx->storage.begin() + offsets[i], mctx->storage.begin() + offsets[i] + kSliceSz);
        }

        // Uncached WC VRAM: must NOT read host_ptr; must batch via get_tensor_n/2d (<= 8 batches vs 1024).
        mctx->host_cached = false;
        std::vector<uint8_t> out_uncached;
        {
            auto io = llama_make_io_write_stream(vec_write_cb, &out_uncached);
            io->write_tensor_n(tensors.data(), offsets.data(), sizes.data(), kSlices);
        }
        assert(out_uncached == expected);
        assert(mctx->get_tensor_calls == 0);
        assert(mctx->get_tensor_n_calls > 0 && mctx->get_tensor_n_calls <= 8);

        // Cached UMA: 0 DMA calls, sync_host_read is invoked before host_ptr reads.
        mctx->get_tensor_n_calls = 0;
        mctx->get_tensor_calls = 0;
        mctx->sync_host_read_calls = 0;
        mctx->host_cached = true;
        std::vector<uint8_t> out_cached;
        {
            auto io = llama_make_io_write_stream(vec_write_cb, &out_cached);
            io->write_tensor_n(tensors.data(), offsets.data(), sizes.data(), kSlices);
        }
        assert(out_cached == expected);
        assert(mctx->get_tensor_n_calls == 0 && mctx->get_tensor_calls == 0);
        assert(mctx->sync_host_read_calls == static_cast<int>(kSlices));

        // ggml_backend_tensor_host_read_sync null safety + write_tensor() sync.
        ggml_backend_tensor_host_read_sync(nullptr);
        ggml_tensor unbound{};
        ggml_backend_tensor_host_read_sync(&unbound);
        mctx->sync_host_read_calls = 0;
        std::vector<uint8_t> out_single;
        {
            auto io = llama_make_io_write_stream(vec_write_cb, &out_single);
            io->write_tensor(&tensor, 0, kSliceSz);
        }
        assert(out_single.size() == kSliceSz);
        assert(std::memcmp(out_single.data(), mctx->storage.data(), kSliceSz) == 0);
        assert(mctx->sync_host_read_calls == 1);

        // 4. Zero-staging acquire_cb/commit_cb direct DMA into caller 512 KiB slot ring.
        mctx->host_cached = false;
        mctx->get_tensor_n_calls = 0;
        mctx->get_tensor_calls = 0;
        struct RingMock {
            std::vector<uint8_t> slot;
            std::vector<uint8_t> out;
            int acq_calls = 0;
            int cmt_calls = 0;
            int fallback_writes = 0;
        } ring;
        ring.slot.resize(512u << 10);
        auto acq_cb = [](size_t min_bytes, size_t * out_avail, void * ud) -> void * {
            auto * r = static_cast<RingMock *>(ud);
            ++r->acq_calls;
            if (out_avail) *out_avail = r->slot.size();
            if (min_bytes == 0 || min_bytes <= r->slot.size()) return r->slot.data();
            return nullptr;
        };
        auto cmt_cb = [](size_t written, void * ud) -> bool {
            auto * r = static_cast<RingMock *>(ud);
            ++r->cmt_calls;
            r->out.insert(r->out.end(), r->slot.data(), r->slot.data() + written);
            return true;
        };
        auto fb_write_cb = [](const void * data, size_t size, void * ud) -> bool {
            auto * r = static_cast<RingMock *>(ud);
            ++r->fallback_writes;
            const auto * p = static_cast<const uint8_t *>(data);
            r->out.insert(r->out.end(), p, p + size);
            return true;
        };
        {
            auto io = llama_make_io_write_stream(fb_write_cb, &ring, acq_cb, cmt_cb);
            io->write_tensor_n(tensors.data(), offsets.data(), sizes.data(), kSlices);
        }
        assert(ring.out == expected);
        assert(ring.cmt_calls >= 8);
        assert(ring.fallback_writes == 0);
        delete mctx;
    }

    std::puts("disk_cache_v2_llama_io_test: PASSED");
    return 0;
}
