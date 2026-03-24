#include <atomic>
#include <vector>
#include <thread>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cassert>
#include <random>
#include <chrono>

#if defined(_WIN32)
#include <malloc.h> // for _aligned_malloc and _aligned_free
#endif

namespace minitensor {

    template<size_t BlockSize, size_t NumBlocks, size_t Alignment = 256>
    class LockFreeMemoryPool {
        // 静态断言：保证基础设施层面的基础物理合法性
        static_assert(BlockSize >= sizeof(uint32_t), "BlockSize must be large enough to hold an index.");
        static_assert(BlockSize % Alignment == 0, "BlockSize must be a multiple of Alignment to guarantee alignment for all blocks.");
        static_assert(NumBlocks > 0 && NumBlocks < 0xFFFFFFFF, "NumBlocks exceeds 32-bit limits.");

    public:
        LockFreeMemoryPool() {
            // 1. 跨平台的高要求内存对齐分配
            size_t total_size = BlockSize * NumBlocks;
#if defined(_WIN32)
            memory_block_ = _aligned_malloc(total_size, Alignment);
#else
            memory_block_ = std::aligned_alloc(Alignment, total_size);
#endif
            if (!memory_block_) {
                throw std::bad_alloc();
            }

            // 2. 初始化空闲链表 (Free List)
            // 将每一个 Block 的前 4 个字节作为 "next_index" 指针使用
            for (uint32_t i = 0; i < NumBlocks - 1; ++i) {
                uint32_t* next_ptr = reinterpret_cast<uint32_t*>(get_block_ptr(i));
                *next_ptr = i + 1;
            }
            
            // 尾节点置为 0xFFFFFFFF (代表 nullptr)
            uint32_t* last_next = reinterpret_cast<uint32_t*>(get_block_ptr(NumBlocks - 1));
            *last_next = 0xFFFFFFFF;

            // 初始 Head 指向 Index 0，Tag 初始化为 0
            head_.store(pack(0, 0), std::memory_order_relaxed);
        }

        ~LockFreeMemoryPool() {
#if defined(_WIN32)
            _aligned_free(memory_block_);
#else
            std::free(memory_block_);
#endif
        }

        // 极速分配：Pop 语义
        void* allocate() {
            uint64_t old_head_val = head_.load(std::memory_order_acquire);
            
            while (true) {
                uint32_t old_index, old_tag;
                unpack(old_head_val, old_index, old_tag);

                // 如果链表为空，直接返回 nullptr（上层可决定是等待还是抛异常）
                if (old_index == 0xFFFFFFFF) {
                    return nullptr; 
                }

                // 重点：由于是内存池，即使这个区块刚刚被其他线程 free，它依然在我们的物理大块中
                // 绝对不会被 OS Unmap，因此这里直接解引用读取 next_index 绝对不会引发 Segfault！
                uint32_t* next_ptr = reinterpret_cast<uint32_t*>(get_block_ptr(old_index));
                uint32_t next_index = *next_ptr;

                // 构造新的 head：新头指针设为 next_index，Tag + 1 (防 ABA)
                uint64_t new_head_val = pack(next_index, old_tag + 1);

                // CAS 操作：成功则获得内存块，失败则自动更新 old_head_val 并重试
                if (head_.compare_exchange_weak(old_head_val, new_head_val, 
                                                std::memory_order_acq_rel, 
                                                std::memory_order_acquire)) {
                    return get_block_ptr(old_index);
                }
            }
        }

        // 极速回收：Push 语义
        void deallocate(void* ptr) {
            if (!ptr) return;

            // 校验指针合法性，并计算出属于哪个 Index
            char* p = static_cast<char*>(ptr);
            char* base = static_cast<char*>(memory_block_);
            
            // 严苛的安全检查，防止释放非池中内存或非对齐内存导致灾难
            assert(p >= base && p < base + BlockSize * NumBlocks && "Pointer out of pool bounds!");
            assert((p - base) % BlockSize == 0 && "Invalid block alignment during deallocation!");

            uint32_t index = static_cast<uint32_t>((p - base) / BlockSize);

            uint64_t old_head_val = head_.load(std::memory_order_relaxed);

            while (true) {
                uint32_t old_index, old_tag;
                unpack(old_head_val, old_index, old_tag);

                // 将要释放的区块的 "next_index" 指向当前的 head
                uint32_t* next_ptr = reinterpret_cast<uint32_t*>(ptr);
                *next_ptr = old_index;

                // 构造新的 head：新头设为刚才计算出的 index，Tag + 1 (防 ABA)
                uint64_t new_head_val = pack(index, old_tag + 1);

                // CAS 操作：成功将内存块挂回空闲链表头部
                if (head_.compare_exchange_weak(old_head_val, new_head_val, 
                                                std::memory_order_release, 
                                                std::memory_order_relaxed)) {
                    break;
                }
            }
        }

    private:
        std::atomic<uint64_t> head_; // 高32位为版本号 Tag，低32位为数组 Index
        void* memory_block_;

        // --- 工具函数：将物理地址与 Index 解耦 ---
        inline void* get_block_ptr(uint32_t index) const {
            return static_cast<char*>(memory_block_) + static_cast<size_t>(index) * BlockSize;
        }

        // 极致性能：位运算直接打包 64-bit State
        static constexpr uint64_t pack(uint32_t index, uint32_t tag) {
            return (static_cast<uint64_t>(tag) << 32) | index;
        }

        static inline void unpack(uint64_t val, uint32_t& index, uint32_t& tag) {
            index = static_cast<uint32_t>(val & 0xFFFFFFFF);
            tag = static_cast<uint32_t>(val >> 32);
        }
    };

} // namespace minitensor

// ==========================================
// 验证模块：多线程极高并发压测 (Stress Test)
// ==========================================
void run_stress_test() {
    using namespace minitensor;
    
    // 模拟大模型场景：每个 Block 1MB（对齐 256字节），共 2048 个块（约 2GB 内存）
    constexpr size_t BLOCK_SIZE = 1024 * 1024; 
    constexpr size_t NUM_BLOCKS = 2048;
    constexpr size_t NUM_THREADS = 16;
    constexpr size_t ITERATIONS = 10000;

    std::cout << "[Info] Initializing Lock-free Memory Pool: 2GB total, " 
              << NUM_BLOCKS << " blocks, 256-byte alignment...\n";
              
    LockFreeMemoryPool<BLOCK_SIZE, NUM_BLOCKS, 256> pool;
    std::atomic<size_t> total_allocations{0};

    auto worker = [&](int thread_id) {
        std::random_device rd;
        std::mt19937 gen(rd() ^ thread_id);
        std::uniform_int_distribution<> alloc_dist(1, 10);

        for (size_t i = 0; i < ITERATIONS; ++i) {
            std::vector<void*> allocated_blocks;
            int num_to_alloc = alloc_dist(gen);

            // 1. 尝试并发分配
            for (int k = 0; k < num_to_alloc; ++k) {
                void* ptr = pool.allocate();
                if (ptr) {
                    allocated_blocks.push_back(ptr);
                    total_allocations.fetch_add(1, std::memory_order_relaxed);
                    
                    // 模拟读写内存，强制造成 cache line 交互与延迟
                    volatile char* data = static_cast<char*>(ptr);
                    data[0] = 'X'; 
                    data[BLOCK_SIZE - 1] = 'Y';
                }
            }

            // 2. 模拟短暂的业务计算延迟（使竞争态复杂化）
            if (i % 100 == 0) {
                std::this_thread::yield();
            }

            // 3. 并发回收（乱序）
            std::shuffle(allocated_blocks.begin(), allocated_blocks.end(), gen);
            for (void* ptr : allocated_blocks) {
                pool.deallocate(ptr);
            }
        }
    };

    // 启动多线程压测
    auto start_time = std::chrono::high_resolution_clock::now();
    std::vector<std::thread> threads;
    for (size_t i = 0; i < NUM_THREADS; ++i) {
        threads.emplace_back(worker, i);
    }

    for (auto& t : threads) {
        t.join();
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    
    std::chrono::duration<double> diff = end_time - start_time;
    
    std::cout << "[Success] Stress test completed successfully.\n";
    std::cout << "[Metrics] Total threads: " << NUM_THREADS << "\n";
    std::cout << "[Metrics] Total valid allocations (pop/push cycles): " << total_allocations << "\n";
    std::cout << "[Metrics] Time elapsed: " << diff.count() << " seconds.\n";
    std::cout << "[Metrics] Throughput: " << (total_allocations / diff.count()) / 1e6 << " million alloc-free cycles/sec.\n";

    // 最后的一致性检验：如果没有任何泄漏，现在内存池应该恰好能按顺序再分配出 NUM_BLOCKS 块。
    size_t recover_count = 0;
    while (pool.allocate() != nullptr) {
        recover_count++;
    }
    assert(recover_count == NUM_BLOCKS && "Memory Leak detected! Lock-free logic broken.");
    std::cout << "[Verify] No memory leaks detected. All " << NUM_BLOCKS << " blocks are recovered.\n";
}

int main() {
    try {
        run_stress_test();
    } catch (const std::exception& e) {
        std::cerr << "Fatal Error: " << e.what() << '\n';
    }
    return 0;
}
