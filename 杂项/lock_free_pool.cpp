/**
 * lock_free_pool.cpp
 *
 * High-performance lock-free memory pool for MiniTensor project.
 * Designed for large-model inference workloads (KV-Cache, GPU Staging Memory).
 *
 * Key design decisions:
 *
 * 1. MEMORY ALIGNMENT
 *    Each block is aligned to `Alignment` bytes (default 256B) via std::aligned_alloc.
 *    256-byte alignment satisfies DMA transfer requirements for A800/H800 GPUs and
 *    ensures cache-line friendliness (64B lines fit evenly). The block header is placed
 *    at the start of each aligned slab; user data begins immediately after the header,
 *    which is itself padded to `Alignment` so the user pointer is also aligned.
 *
 * 2. LOCK-FREE FREE LIST (CAS LOOP)
 *    The free list head is a std::atomic<TaggedPtr> where TaggedPtr packs a raw pointer
 *    and a monotonically increasing version counter into a 128-bit value (on x86-64 this
 *    maps to CMPXCHG16B). The version tag is incremented on every push, making the ABA
 *    problem impossible: even if the same address is reused, the tag differs, so a stale
 *    CAS will fail.
 *
 * 3. ABA MITIGATION
 *    Classic ABA: thread T1 reads head=A, gets preempted; T2 pops A, pushes B, pops B,
 *    pushes A back. T1 resumes, sees head=A, CAS succeeds incorrectly. With tagged
 *    pointers the second push of A carries tag+2, so T1's CAS (expecting tag+0) fails.
 *
 * 4. MEMORY ORDER
 *    - pop:  load with acquire; CAS uses acq_rel on success so the subsequent read of
 *            node->next is safe, and relaxed on failure (no data exposed).
 *    - push: CAS uses acq_rel; the store of node->next before the CAS uses release so
 *            other threads see a consistent next pointer after acquiring the new head.
 *
 * Build:
 *   g++ -std=c++20 -O2 -march=native -pthread lock_free_pool.cpp -o lock_free_pool
 *
 * Note: CMPXCHG16B requires -march=native or at least -mcx16 on x86-64.
 */

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Tagged pointer: 64-bit pointer + 64-bit version counter.
// On x86-64, std::atomic<__uint128_t> uses CMPXCHG16B (lock-free).
// ---------------------------------------------------------------------------
struct TaggedPtr {
    std::byte* ptr  = nullptr;
    uint64_t   tag  = 0;
};

static_assert(sizeof(TaggedPtr) == 16, "TaggedPtr must be 16 bytes for CMPXCHG16B");

// ---------------------------------------------------------------------------
// LockFreePool
//
// Template parameters:
//   BlockSize  – usable bytes per block (must be > 0)
//   Alignment  – byte alignment for each block (must be power-of-two, >= 64)
//   PoolSize   – total number of blocks pre-allocated at construction
// ---------------------------------------------------------------------------
template<
    std::size_t BlockSize,
    std::size_t Alignment = 256,
    std::size_t PoolSize  = 1024
>
class LockFreePool {
    static_assert(BlockSize > 0,                        "BlockSize must be > 0");
    static_assert((Alignment & (Alignment - 1)) == 0,   "Alignment must be power-of-two");
    static_assert(Alignment >= 64,                      "Alignment must be >= 64 (cache line)");

    // ------------------------------------------------------------------
    // Internal block layout
    //
    //  [ Node header (padded to Alignment) | user data (BlockSize bytes) ]
    //  ^--- address is Alignment-aligned
    //
    // The Node lives at the very start of the aligned slab. Its `next`
    // field forms the intrusive free-list link. User data starts at
    // offset `kHeaderSize` which is also Alignment-aligned, so the
    // pointer returned to the caller is itself aligned.
    // ------------------------------------------------------------------
    struct Node {
        Node* next = nullptr;   // free-list link (only valid while free)
    };

    // Round header up to alignment so user data pointer is also aligned.
    static constexpr std::size_t kHeaderSize = (sizeof(Node) + Alignment - 1) & ~(Alignment - 1);
    static constexpr std::size_t kSlabSize   = kHeaderSize + BlockSize;

    // Ensure slab size is a multiple of Alignment for aligned_alloc.
    static constexpr std::size_t kAllocSize  =
        (kSlabSize + Alignment - 1) & ~(Alignment - 1);

public:
    LockFreePool() {
        // Allocate one large aligned arena and carve it into slabs.
        // Using a single allocation avoids per-block malloc overhead and
        // keeps blocks contiguous for prefetcher friendliness.
        const std::size_t arenaBytes = kAllocSize * PoolSize;
        arena_ = static_cast<std::byte*>(
            std::aligned_alloc(Alignment, arenaBytes));
        if (!arena_) throw std::bad_alloc{};

        // Push all blocks onto the free list (order doesn't matter).
        for (std::size_t i = 0; i < PoolSize; ++i) {
            auto* node = reinterpret_cast<Node*>(arena_ + i * kAllocSize);
            push_node(node);
        }
    }

    ~LockFreePool() {
        std::free(arena_);
    }

    // Non-copyable, non-movable (atomic members and raw arena pointer).
    LockFreePool(const LockFreePool&)            = delete;
    LockFreePool& operator=(const LockFreePool&) = delete;

    // ------------------------------------------------------------------
    // allocate() – O(1) amortised, wait-free on uncontended paths.
    // Returns a pointer aligned to `Alignment`, or nullptr if exhausted.
    // ------------------------------------------------------------------
    [[nodiscard]] void* allocate() noexcept {
        Node* node = pop_node();
        if (!node) return nullptr;
        // User data starts after the header.
        return reinterpret_cast<std::byte*>(node) + kHeaderSize;
    }

    // ------------------------------------------------------------------
    // deallocate() – returns a block obtained from allocate() back to
    // the pool. Passing a foreign pointer is undefined behaviour.
    // ------------------------------------------------------------------
    void deallocate(void* ptr) noexcept {
        if (!ptr) return;
        auto* node = reinterpret_cast<Node*>(
            static_cast<std::byte*>(ptr) - kHeaderSize);
        push_node(node);
    }

    // Diagnostic helpers.
    static constexpr std::size_t block_size()  noexcept { return BlockSize; }
    static constexpr std::size_t alignment()   noexcept { return Alignment; }
    static constexpr std::size_t capacity()    noexcept { return PoolSize;  }

private:
    // ------------------------------------------------------------------
    // pop_node – CAS loop to atomically remove the head of the free list.
    //
    // Memory order rationale:
    //   - We load `head_` with acquire so that the subsequent read of
    //     `node->next` observes the store made by the thread that pushed
    //     this node (which used release on its CAS).
    //   - On CAS success we use acq_rel: acquire for the same reason as
    //     above, release so that any initialisation we do to the block
    //     before returning it is visible to the caller.
    //   - On CAS failure we use relaxed; no data is exposed.
    // ------------------------------------------------------------------
    Node* pop_node() noexcept {
        TaggedPtr old_head = head_.load(std::memory_order_acquire);
        while (true) {
            if (!old_head.ptr) return nullptr;  // pool exhausted

            auto* node = reinterpret_cast<Node*>(old_head.ptr);
            TaggedPtr new_head{ reinterpret_cast<std::byte*>(node->next),
                                old_head.tag + 1 };

            if (head_.compare_exchange_weak(
                    old_head, new_head,
                    std::memory_order_acq_rel,
                    std::memory_order_relaxed)) {
                node->next = nullptr;
                return node;
            }
            // old_head was updated by compare_exchange_weak on failure; retry.
        }
    }

    // ------------------------------------------------------------------
    // push_node – CAS loop to atomically prepend a node to the free list.
    //
    // We write node->next with release before the CAS so that any thread
    // that subsequently pops this node and reads node->next will see the
    // correct value (via the acquire in pop_node's load / CAS success).
    // The CAS itself uses acq_rel for the same pairing.
    //
    // ABA safety: the tag is incremented on every push. Even if the same
    // address is pushed twice, the second push carries a higher tag, so
    // any stale CAS expecting the old tag will fail.
    // ------------------------------------------------------------------
    void push_node(Node* node) noexcept {
        TaggedPtr old_head = head_.load(std::memory_order_acquire);
        while (true) {
            node->next = reinterpret_cast<Node*>(old_head.ptr);
            // Release store of node->next happens-before the CAS publish.
            std::atomic_thread_fence(std::memory_order_release);

            TaggedPtr new_head{ reinterpret_cast<std::byte*>(node),
                                old_head.tag + 1 };

            if (head_.compare_exchange_weak(
                    old_head, new_head,
                    std::memory_order_acq_rel,
                    std::memory_order_relaxed)) {
                return;
            }
        }
    }

    // 16-byte atomic head; CMPXCHG16B on x86-64 (always lock-free there).
    alignas(16) std::atomic<TaggedPtr> head_{};
    std::byte* arena_ = nullptr;
};

// ---------------------------------------------------------------------------
// Stress test
//
// N threads each perform `iters` allocate/write/deallocate cycles.
// Checks:
//   1. allocate() never returns a misaligned pointer.
//   2. No crash or data race (run under ThreadSanitizer for full coverage).
//   3. After all threads finish, the pool is fully drained back (free count
//      is restored to PoolSize via a final drain-and-count pass).
// ---------------------------------------------------------------------------
static void stress_test() {
    constexpr std::size_t kBlockSize = 4096;   // 4 KiB – typical KV-cache page
    constexpr std::size_t kAlign     = 256;
    constexpr std::size_t kPoolSize  = 512;
    constexpr int         kThreads   = 8;
    constexpr int         kIters     = 100'000;

    LockFreePool<kBlockSize, kAlign, kPoolSize> pool;

    std::atomic<int> misaligned_count{0};
    std::atomic<int> null_count{0};

    auto worker = [&]() {
        for (int i = 0; i < kIters; ++i) {
            void* p = pool.allocate();
            if (!p) {
                ++null_count;   // pool temporarily exhausted – expected under contention
                continue;
            }
            // Verify alignment.
            if (reinterpret_cast<uintptr_t>(p) % kAlign != 0) {
                ++misaligned_count;
            }
            // Touch the memory to catch use-after-free / corruption.
            std::memset(p, static_cast<int>(i & 0xFF), kBlockSize);
            pool.deallocate(p);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t)
        threads.emplace_back(worker);
    for (auto& t : threads)
        t.join();

    // Drain the pool to count remaining free blocks.
    std::size_t free_blocks = 0;
    std::vector<void*> drained;
    drained.reserve(kPoolSize);
    while (void* p = pool.allocate()) {
        drained.push_back(p);
        ++free_blocks;
    }
    for (void* p : drained) pool.deallocate(p);

    std::cout << "=== LockFreePool Stress Test ===\n";
    std::cout << "Threads      : " << kThreads   << "\n";
    std::cout << "Iters/thread : " << kIters     << "\n";
    std::cout << "Pool capacity: " << kPoolSize  << "\n";
    std::cout << "Block size   : " << kBlockSize << " B\n";
    std::cout << "Alignment    : " << kAlign     << " B\n";
    std::cout << "Null allocs  : " << null_count.load()       << " (pool exhaustion, expected)\n";
    std::cout << "Misaligned   : " << misaligned_count.load() << "\n";
    std::cout << "Free blocks after drain: " << free_blocks
              << " / " << kPoolSize << "\n";

    assert(misaligned_count.load() == 0 && "Alignment violation detected!");
    assert(free_blocks == kPoolSize      && "Memory leak detected!");

    std::cout << "All assertions passed.\n";
}

int main() {
    // Verify the atomic is actually lock-free on this platform.
    {
        std::atomic<TaggedPtr> probe{};
        if (!probe.is_lock_free()) {
            std::cerr << "WARNING: std::atomic<TaggedPtr> is NOT lock-free on this platform.\n"
                      << "         Ensure -march=native or -mcx16 is passed to enable CMPXCHG16B.\n";
        } else {
            std::cout << "std::atomic<TaggedPtr> is lock-free (CMPXCHG16B confirmed).\n";
        }
    }

    stress_test();
    return 0;
}
