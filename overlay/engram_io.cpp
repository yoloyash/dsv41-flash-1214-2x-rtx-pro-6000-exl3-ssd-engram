// Native io_uring + O_DIRECT + 15-way set-associative CLOCK row cache + C++ n-gram hasher
// for DSV41_ENGRAM_SSD (overlay/engram_ssd.py).
//
// Design:
// - One dedicated worker thread per Engram table (layer 1 / layer 14) owning its own io_uring
//   instance (IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN when supported) and its
//   own 15-way set-associative CLOCK cache (CacheSetMeta = 64 B = 1 cache line, AVX2 probed).
// - O_DIRECT sector-aligned reads (512 B or 1024 B when a 128 B row straddles a 512 B boundary)
//   into a pre-registered fixed bounce buffer (IORING_OP_READ_FIXED, QD=128 default).
// - In-batch deduplication collapses repeated n-gram rows within a prefill chunk before I/O.
// - Demand jobs preempt in-flight background prefetch jobs between io_uring batches (<0.3 ms).
// - Worker spins briefly (spin_us) between decode steps to eliminate futex wakeup latency,
//   then sleeps with an optional NVMe APST keepalive read (keepalive_ms).
// - Worker thread never owns PyTorch tensors (eliminates GIL/destructor deadlocks).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <torch/extension.h>

#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

#ifndef IORING_ENTER_EXT_ARG
#define IORING_ENTER_EXT_ARG (1U << 3)
#endif
#ifndef IORING_FEAT_EXT_ARG
#define IORING_FEAT_EXT_ARG (1U << 8)
#endif

struct IoUringTimespec {
  int64_t tv_sec;
  int64_t tv_nsec;
};

struct IoUringEnterExtArg {
  uint64_t sigmask;
  uint32_t sigmask_sz;
  uint32_t pad;
  uint64_t ts;
};

inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) {
  return static_cast<int>(syscall(__NR_io_uring_setup, entries, p));
}

inline int sys_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags,
                              const void* arg = nullptr, size_t arg_sz = 0) {
  return static_cast<int>(
      syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, arg, arg_sz));
}

inline int sys_io_uring_register(int fd, uint32_t opcode, const void* arg, uint32_t nr_args) {
  return static_cast<int>(syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}

inline int64_t env_int_default(const char* name, int64_t def) noexcept {
  const char* v = std::getenv(name);
  if (!v || !*v) return def;
  char* end = nullptr;
  long long parsed = std::strtoll(v, &end, 10);
  return (end && *end == '\0') ? static_cast<int64_t>(parsed) : def;
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

inline uint32_t mix32(uint32_t x) noexcept {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

inline uint32_t fast_range(uint32_t hash, uint32_t n) noexcept {
  return static_cast<uint32_t>((static_cast<uint64_t>(hash) * static_cast<uint64_t>(n)) >> 32);
}

inline void copy_row(uint8_t* __restrict dst, const uint8_t* __restrict src,
                     int64_t row_bytes) noexcept {
  if (row_bytes == 128) {
    std::memcpy(dst, src, 128);
  } else if (row_bytes == 16) {
    std::memcpy(dst, src, 16);
  } else {
    std::memcpy(dst, src, static_cast<size_t>(row_bytes));
  }
}

// ---------------------------------------------------------------------------
// 15-way Set-Associative CLOCK Cache (64-byte aligned metadata = 1 cache line)
// ---------------------------------------------------------------------------
static constexpr uint32_t kCacheWays = 15;
static constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;

struct alignas(64) CacheSetMeta {
  uint32_t keys[kCacheWays];  // 60 B: local_row_id (kEmptyKey = empty)
  uint16_t ref_mask;          //  2 B: CLOCK reference bits (bit w = way w)
  uint8_t hand;               //  1 B: CLOCK eviction hand [0..14]
  uint8_t _pad;               //  1 B
};
static_assert(sizeof(CacheSetMeta) == 64, "CacheSetMeta must fit one 64B cache line");

class RowClockCache {
 public:
  RowClockCache() = default;
  ~RowClockCache() { release(); }

  RowClockCache(const RowClockCache&) = delete;
  RowClockCache& operator=(const RowClockCache&) = delete;

  void init(int64_t cache_bytes, int64_t row_bytes) {
    release();
    row_bytes_ = row_bytes;
    row_stride_ = (row_bytes + 15) & ~int64_t(15);
    if (cache_bytes <= 0 || row_bytes <= 0) return;

    const int64_t set_bytes = static_cast<int64_t>(sizeof(CacheSetMeta)) +
                              static_cast<int64_t>(kCacheWays) * row_stride_;
    const int64_t sets = cache_bytes / set_bytes;
    if (sets <= 0) return;
    num_sets_ = static_cast<uint32_t>(std::min<int64_t>(sets, 0x7FFFFFFFLL));

    meta_bytes_ = static_cast<size_t>(num_sets_) * sizeof(CacheSetMeta);
    data_bytes_ = static_cast<size_t>(num_sets_) * kCacheWays * static_cast<size_t>(row_stride_);

    void* mp = mmap(nullptr, meta_bytes_, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp == MAP_FAILED) {
      throw std::runtime_error("engram_io: mmap cache meta failed: " + std::string(strerror(errno)));
    }
    madvise(mp, meta_bytes_, MADV_HUGEPAGE);

    void* dp = mmap(nullptr, data_bytes_, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (dp == MAP_FAILED) {
      munmap(mp, meta_bytes_);
      throw std::runtime_error("engram_io: mmap cache data failed: " + std::string(strerror(errno)));
    }
    madvise(dp, data_bytes_, MADV_HUGEPAGE);

    meta_ = static_cast<CacheSetMeta*>(mp);
    data_ = static_cast<uint8_t*>(dp);

    // Initialize metadata (~3.3%) and pre-fault data_ once at init while memory is unfragmented,
    // preventing runtime THP compaction / cgroup reclaim stalls during cold prefill bursts.
    for (uint32_t s = 0; s < num_sets_; ++s) {
      std::memset(meta_[s].keys, 0xFF, sizeof(meta_[s].keys));
      meta_[s].ref_mask = 0;
      meta_[s].hand = 0;
      meta_[s]._pad = 0;
    }
    volatile uint8_t* vp = data_;
    for (size_t off = 0; off < data_bytes_; off += 4096) {
      vp[off] = 0;
    }
  }

  void release() noexcept {
    if (meta_) {
      munmap(meta_, meta_bytes_);
      meta_ = nullptr;
    }
    if (data_) {
      munmap(data_, data_bytes_);
      data_ = nullptr;
    }
    num_sets_ = 0;
    meta_bytes_ = 0;
    data_bytes_ = 0;
    used_rows_ = 0;
  }

  bool enabled() const noexcept { return num_sets_ > 0; }
  int64_t capacity_rows() const noexcept { return static_cast<int64_t>(num_sets_) * kCacheWays; }
  int64_t used_rows() const noexcept { return used_rows_; }
  int64_t total_bytes() const noexcept { return static_cast<int64_t>(meta_bytes_ + data_bytes_); }

  static inline int find_way(const CacheSetMeta& s, uint32_t key) noexcept {
#if defined(__AVX2__)
    const __m256i needle = _mm256_set1_epi32(static_cast<int>(key));
    const __m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(s.keys));
    const int m0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(lo, needle)));
    if (m0) return __builtin_ctz(m0);
    const __m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(s.keys + 8));
    const int m1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(hi, needle))) & 0x7F;
    if (m1) return 8 + __builtin_ctz(m1);
    return -1;
#else
    for (uint32_t w = 0; w < kCacheWays; ++w) {
      if (s.keys[w] == key) return static_cast<int>(w);
    }
    return -1;
#endif
  }

  inline const uint8_t* lookup(uint32_t local_row) noexcept {
    if (num_sets_ == 0) return nullptr;
    const uint32_t si = fast_range(mix32(local_row), num_sets_);
    CacheSetMeta& s = meta_[si];
    const int w = find_way(s, local_row);
    if (w < 0) return nullptr;
    s.ref_mask |= static_cast<uint16_t>(1u << w);
    const size_t slot = static_cast<size_t>(si) * kCacheWays + static_cast<size_t>(w);
    return data_ + slot * static_cast<size_t>(row_stride_);
  }

  inline bool touch(uint32_t local_row) noexcept {
    if (num_sets_ == 0) return false;
    const uint32_t si = fast_range(mix32(local_row), num_sets_);
    CacheSetMeta& s = meta_[si];
    const int w = find_way(s, local_row);
    if (w < 0) return false;
    s.ref_mask |= static_cast<uint16_t>(1u << w);
    return true;
  }

  inline void insert(uint32_t local_row, const uint8_t* src, uint64_t& evictions) noexcept {
    if (num_sets_ == 0) return;
    const uint32_t si = fast_range(mix32(local_row), num_sets_);
    CacheSetMeta& s = meta_[si];
    int w = find_way(s, local_row);
    if (w >= 0) {
      s.ref_mask |= static_cast<uint16_t>(1u << w);
      return;
    }
    w = find_way(s, kEmptyKey);
    if (w >= 0) {
      s.keys[w] = local_row;
      s.ref_mask |= static_cast<uint16_t>(1u << w);
      ++used_rows_;
    } else {
      uint32_t hand = s.hand;
      while (s.ref_mask & static_cast<uint16_t>(1u << hand)) {
        s.ref_mask &= static_cast<uint16_t>(~(1u << hand));
        hand = (hand + 1 == kCacheWays) ? 0 : (hand + 1);
      }
      w = static_cast<int>(hand);
      s.keys[w] = local_row;
      s.ref_mask |= static_cast<uint16_t>(1u << w);
      s.hand = static_cast<uint8_t>((hand + 1 == kCacheWays) ? 0 : (hand + 1));
      ++evictions;
    }
    const size_t slot = static_cast<size_t>(si) * kCacheWays + static_cast<size_t>(w);
    copy_row(data_ + slot * static_cast<size_t>(row_stride_), src, row_bytes_);
  }

 private:
  CacheSetMeta* meta_ = nullptr;
  uint8_t* data_ = nullptr;
  size_t meta_bytes_ = 0;
  size_t data_bytes_ = 0;
  uint32_t num_sets_ = 0;
  int64_t row_bytes_ = 0;
  int64_t row_stride_ = 0;
  int64_t used_rows_ = 0;
};

// ---------------------------------------------------------------------------
// Raw Linux io_uring wrapper (no liburing dependency)
// ---------------------------------------------------------------------------
class RawIoUring {
 public:
  RawIoUring() = default;
  ~RawIoUring() { close_ring(); }

  RawIoUring(const RawIoUring&) = delete;
  RawIoUring& operator=(const RawIoUring&) = delete;

  void init(uint32_t qd, size_t slot_bytes, int w_fd, int s_fd) {
    qd_ = qd;
    slot_bytes_ = slot_bytes;
    w_fd_ = w_fd;
    s_fd_ = s_fd;

    struct io_uring_params p;
    std::memset(&p, 0, sizeof(p));
    p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
    ring_fd_ = sys_io_uring_setup(qd * 2, &p);
    if (ring_fd_ < 0 && errno == EINVAL) {
      std::memset(&p, 0, sizeof(p));
      ring_fd_ = sys_io_uring_setup(qd * 2, &p);
    }
    if (ring_fd_ < 0) {
      throw std::runtime_error("io_uring_setup failed: errno=" + std::to_string(errno) + " (" +
                               strerror(errno) + ")");
    }

    sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
    ext_arg_ = (p.features & IORING_FEAT_EXT_ARG) != 0;
    if (single_mmap_) {
      sq_ring_sz_ = std::max(sq_ring_sz_, cq_ring_sz_);
      cq_ring_sz_ = sq_ring_sz_;
    }
    sq_ptr_ = mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   ring_fd_, IORING_OFF_SQ_RING);
    if (sq_ptr_ == MAP_FAILED) {
      sq_ptr_ = nullptr;
      throw std::runtime_error("io_uring mmap sq_ring failed: " + std::string(strerror(errno)));
    }
    if (single_mmap_) {
      cq_ptr_ = sq_ptr_;
    } else {
      cq_ptr_ = mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                     ring_fd_, IORING_OFF_CQ_RING);
      if (cq_ptr_ == MAP_FAILED) {
        cq_ptr_ = nullptr;
        throw std::runtime_error("io_uring mmap cq_ring failed: " + std::string(strerror(errno)));
      }
    }

    sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
    sqes_ = static_cast<struct io_uring_sqe*>(
        mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_,
             IORING_OFF_SQES));
    if (sqes_ == MAP_FAILED) {
      sqes_ = nullptr;
      throw std::runtime_error("io_uring mmap sqes failed: " + std::string(strerror(errno)));
    }

    auto* sqb = static_cast<uint8_t*>(sq_ptr_);
    auto* cqb = static_cast<uint8_t*>(cq_ptr_);
    sq_head_ = reinterpret_cast<uint32_t*>(sqb + p.sq_off.head);
    sq_tail_ = reinterpret_cast<uint32_t*>(sqb + p.sq_off.tail);
    sq_mask_ = *reinterpret_cast<uint32_t*>(sqb + p.sq_off.ring_mask);
    sq_array_ = reinterpret_cast<uint32_t*>(sqb + p.sq_off.array);

    cq_head_ = reinterpret_cast<uint32_t*>(cqb + p.cq_off.head);
    cq_tail_ = reinterpret_cast<uint32_t*>(cqb + p.cq_off.tail);
    cq_mask_ = *reinterpret_cast<uint32_t*>(cqb + p.cq_off.ring_mask);
    cqes_ = reinterpret_cast<struct io_uring_cqe*>(cqb + p.cq_off.cqes);

    // 4096-aligned bounce buffer covering qd slots.
    bounce_sz_ = static_cast<size_t>(qd_) * slot_bytes_;
    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, bounce_sz_) != 0 || !buf) {
      throw std::runtime_error("engram_io: posix_memalign bounce buffer failed");
    }
    std::memset(buf, 0, bounce_sz_);
    bounce_ = static_cast<uint8_t*>(buf);

    // Best-effort fixed buffer registration (needs memlock); falls back to IORING_OP_READ.
    struct iovec iov;
    iov.iov_base = bounce_;
    iov.iov_len = bounce_sz_;
    if (sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
      fixed_buf_ = true;
    }

    // Best-effort fixed file registration.
    int fds[2] = {w_fd_, s_fd_ >= 0 ? s_fd_ : w_fd_};
    uint32_t nfds = (s_fd_ >= 0 && s_fd_ != w_fd_) ? 2u : 1u;
    if (sys_io_uring_register(ring_fd_, IORING_REGISTER_FILES, fds, nfds) == 0) {
      fixed_files_ = true;
    }
  }

  void close_ring() noexcept {
    if (sqes_) {
      munmap(sqes_, sqes_sz_);
      sqes_ = nullptr;
    }
    if (cq_ptr_ && !single_mmap_) {
      munmap(cq_ptr_, cq_ring_sz_);
    }
    cq_ptr_ = nullptr;
    if (sq_ptr_) {
      munmap(sq_ptr_, sq_ring_sz_);
      sq_ptr_ = nullptr;
    }
    if (ring_fd_ >= 0) {
      close(ring_fd_);
      ring_fd_ = -1;
    }
    if (bounce_) {
      free(bounce_);
      bounce_ = nullptr;
    }
  }

  inline uint8_t* slot_buf(uint32_t slot) noexcept {
    return bounce_ + static_cast<size_t>(slot) * slot_bytes_;
  }

  inline void prep_read(uint32_t slot, int file_idx, uint64_t aligned_off, uint32_t read_len,
                        uint64_t user_data) noexcept {
    const uint32_t tail = local_sq_tail_;
    const uint32_t idx = tail & sq_mask_;
    struct io_uring_sqe& sqe = sqes_[idx];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = fixed_buf_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
    sqe.flags = fixed_files_ ? IOSQE_FIXED_FILE : 0;
    sqe.fd = fixed_files_ ? file_idx : (file_idx == 0 ? w_fd_ : s_fd_);
    sqe.off = aligned_off;
    sqe.addr = reinterpret_cast<uint64_t>(slot_buf(slot));
    sqe.len = read_len;
    sqe.buf_index = 0;
    sqe.user_data = user_data;
    sq_array_[idx] = idx;
    local_sq_tail_ = tail + 1;
    ++pending_submit_;
  }

  inline void submit_and_wait(uint32_t min_complete, uint32_t timeout_us = 0) {
    uint32_t to_submit = pending_submit_;
    if (to_submit > 0) {
      __atomic_store_n(sq_tail_, local_sq_tail_, __ATOMIC_RELEASE);
      pending_submit_ = 0;
    }
    uint32_t flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0;
    IoUringTimespec ts{0, static_cast<int64_t>(timeout_us) * 1000};
    IoUringEnterExtArg ext{0, 0, 0, reinterpret_cast<uint64_t>(&ts)};
    const void* arg = nullptr;
    size_t arg_sz = 0;
    if (min_complete > 1 && timeout_us > 0 && ext_arg_) {
      flags |= IORING_ENTER_EXT_ARG;
      arg = &ext;
      arg_sz = sizeof(ext);
    }
    while (to_submit > 0 || min_complete > 0) {
      int ret = sys_io_uring_enter(ring_fd_, to_submit, min_complete, flags, arg, arg_sz);
      if (ret < 0) {
        if (errno == EINTR) continue;
        if (errno == ETIME && arg != nullptr && to_submit == 0) break;
        if (errno == EAGAIN || errno == EBUSY) {
          cpu_relax();
          continue;
        }
        throw std::runtime_error("io_uring_enter failed: errno=" + std::to_string(errno) + " (" +
                                 strerror(errno) + ")");
      }
      if (to_submit > 0) {
        uint32_t sub = static_cast<uint32_t>(ret);
        to_submit = (sub >= to_submit) ? 0 : (to_submit - sub);
      }
      if (min_complete > 0) {
        uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        if (ctail - *cq_head_ >= min_complete) break;
      } else {
        break;
      }
    }
  }

  template <typename Fn>
  inline uint32_t reap_cqes(Fn&& fn) {
    uint32_t head = *cq_head_;
    const uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    uint32_t count = 0;
    while (head != tail) {
      const struct io_uring_cqe& cqe = cqes_[head & cq_mask_];
      fn(cqe.user_data, cqe.res);
      ++head;
      ++count;
    }
    if (count > 0) {
      __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
    }
    return count;
  }

  uint32_t qd() const noexcept { return qd_; }
  bool fixed_buf() const noexcept { return fixed_buf_; }
  bool fixed_files() const noexcept { return fixed_files_; }

 private:
  int ring_fd_ = -1;
  int w_fd_ = -1;
  int s_fd_ = -1;
  uint32_t qd_ = 128;
  size_t slot_bytes_ = 1024;
  bool single_mmap_ = false;
  bool ext_arg_ = false;
  bool fixed_buf_ = false;
  bool fixed_files_ = false;
  void* sq_ptr_ = nullptr;
  void* cq_ptr_ = nullptr;
  struct io_uring_sqe* sqes_ = nullptr;
  size_t sq_ring_sz_ = 0;
  size_t cq_ring_sz_ = 0;
  size_t sqes_sz_ = 0;

  uint32_t* sq_head_ = nullptr;
  uint32_t* sq_tail_ = nullptr;
  uint32_t sq_mask_ = 0;
  uint32_t* sq_array_ = nullptr;
  uint32_t local_sq_tail_ = 0;
  uint32_t pending_submit_ = 0;

  uint32_t* cq_head_ = nullptr;
  uint32_t* cq_tail_ = nullptr;
  uint32_t cq_mask_ = 0;
  struct io_uring_cqe* cqes_ = nullptr;

  uint8_t* bounce_ = nullptr;
  size_t bounce_sz_ = 0;
};

// ---------------------------------------------------------------------------
// Per-table Worker Engine (owns RowClockCache + RawIoUring on 1 worker thread)
// ---------------------------------------------------------------------------
struct DemandDesc {
  const int32_t* hashes = nullptr;
  int64_t t = 0;
  int64_t hashes_stride0 = 0;
  int64_t hashes_cols = 0;
  uint8_t* w_host = nullptr;
  uint8_t* s_host = nullptr;
  int32_t* ids_host = nullptr;
  // Optional CUDA-graph async decode handshake (pinned host uint32_t flags):
  // - If hash_seq_flag != nullptr && wait_hash_seq != 0, worker waits until GPU
  //   writes *hash_seq_flag >= wait_hash_seq (after async D2H of hashes) before reading hashes.
  // - If ready_flag != nullptr, worker release-stores 1 after w_host/s_host/ids_host are ready
  //   so GPU's captured cuStreamWaitValue32_v2 unblocks Layer 1 / Layer 14.
  uint32_t* ready_flag = nullptr;
  const uint32_t* hash_seq_flag = nullptr;
  uint32_t wait_hash_seq = 0;
};

struct TableStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t dedup_hits = 0;
  uint64_t io_reads = 0;
  uint64_t io_bytes = 0;
  uint64_t pf_reads = 0;
  uint64_t pf_hits = 0;
  uint64_t pf_preempted = 0;
  uint64_t evictions = 0;
};

static constexpr uint32_t kSectorBytes = 512;
static constexpr uint64_t kSectorMask = 511ULL;
std::atomic<int> g_active_demands{0};

class TableEngine {
 public:
  TableEngine(const std::string& w_path, int64_t w_offset, int64_t w_row_bytes, int64_t w_total_rows,
              const std::string& s_path, int64_t s_offset, int64_t s_row_bytes, int64_t s_total_rows,
              const uint8_t* s_res_ptr, int64_t head_start, int64_t local_heads, int64_t total_heads,
              int64_t vocab_start, int64_t vocab_end, int64_t cache_bytes, int64_t qd,
              int64_t spin_us, int64_t keepalive_ms, bool use_direct)
      : w_offset_(w_offset),
        w_row_bytes_(w_row_bytes),
        w_total_rows_(w_total_rows),
        s_offset_(s_offset),
        s_row_bytes_(s_row_bytes),
        s_total_rows_(s_total_rows),
        s_res_ptr_(s_res_ptr),
        head_start_(head_start),
        local_heads_(local_heads),
        total_heads_(total_heads),
        vocab_start_(vocab_start),
        vocab_end_(vocab_end),
        local_vocab_(vocab_end - vocab_start),
        spin_us_(std::max<int64_t>(0, spin_us)),
        keepalive_ms_(std::max<int64_t>(0, keepalive_ms)) {
    TORCH_CHECK(w_row_bytes > 0 && s_row_bytes > 0, "engram_io: row_bytes must be positive");
    TORCH_CHECK(vocab_end >= vocab_start && vocab_end <= w_total_rows,
                "engram_io: invalid vocab range");
    TORCH_CHECK(local_vocab_ < static_cast<int64_t>(kEmptyKey),
                "engram_io: local vocab exceeds uint32_t range");

    // Round QD to power of 2 in [16, 512].
    uint32_t q = 16;
    while (q < static_cast<uint32_t>(std::min<int64_t>(512, std::max<int64_t>(16, qd)))) q <<= 1;
    qd_ = q;

    const int64_t max_row_bytes = std::max(w_row_bytes_, s_row_bytes_);
    slot_bytes_ = static_cast<size_t>((kSectorMask + static_cast<uint64_t>(max_row_bytes) + kSectorMask) &
                                      ~kSectorMask);

    auto open_shard = [&](const std::string& path, bool& used_direct) -> int {
      int fd = -1;
      used_direct = false;
      if (use_direct) {
        fd = open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
          used_direct = true;
          return fd;
        }
        if (errno != EINVAL) {
          throw std::runtime_error("engram_io: open(O_DIRECT) failed for " + path + ": " +
                                   strerror(errno));
        }
      }
      fd = open(path.c_str(), O_RDONLY);
      if (fd < 0) {
        throw std::runtime_error("engram_io: open failed for " + path + ": " + strerror(errno));
      }
      return fd;
    };

    w_fd_ = open_shard(w_path, direct_io_);
    if (s_res_ptr_ == nullptr) {
      if (s_path == w_path) {
        s_fd_ = w_fd_;
      } else {
        bool s_dir = false;
        s_fd_ = open_shard(s_path, s_dir);
      }
    }

    cache_.init(cache_bytes, w_row_bytes_);

    // Preallocate deduplication & in-flight state.
    in_flight_meta_.resize(qd_);
    free_slots_.reserve(qd_);

    // Spawn detached worker thread and wait until io_uring is initialized inside it
    // (required for IORING_SETUP_SINGLE_ISSUER).
    std::thread([this] { worker_loop(); }).detach();
    {
      std::unique_lock<std::mutex> lk(init_mu_);
      init_cv_.wait(lk, [&] { return init_done_; });
    }
    if (!init_err_.empty()) {
      throw std::runtime_error("engram_io: " + init_err_);
    }
  }

  void check_demand_error() {
    std::string err;
    {
      std::lock_guard<std::mutex> g(err_mu_);
      if (!demand_err_.empty()) {
        err = std::move(demand_err_);
        demand_err_.clear();
      }
    }
    if (!err.empty()) {
      throw std::runtime_error("engram_io demand gather failed: " + err);
    }
  }

  int64_t start_demand(const DemandDesc& desc) {
    const uint64_t prev_seq = demand_seq_.load(std::memory_order_relaxed);
    // 4-slot SPSC ring: never blocks in 1-2 step async scheduling; waits only if
    // 4 demands are already queued.
    if (prev_seq >= kDemandRingSize) {
      wait_demand(static_cast<int64_t>(prev_seq - (kDemandRingSize - 1)));
    }
    check_demand_error();
    const uint64_t seq = prev_seq + 1;
    demand_ring_[seq & (kDemandRingSize - 1)] = desc;
    g_active_demands.fetch_add(1, std::memory_order_release);
    demand_seq_.store(seq, std::memory_order_release);
    if (worker_sleeping_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> g(wake_mu_);
      wake_cv_.notify_one();
    }
    return static_cast<int64_t>(seq);
  }

  void wait_demand(int64_t seq_i64) {
    const uint64_t seq = static_cast<uint64_t>(seq_i64);
    // Spin briefly so warm decode steps (<50 us) never enter the kernel.
    if (demand_done_seq_.load(std::memory_order_acquire) < seq) {
      const auto t0 = std::chrono::steady_clock::now();
      while (demand_done_seq_.load(std::memory_order_acquire) < seq) {
        cpu_relax();
        if (std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count() >= 250) {
          break;
        }
      }
    }
    if (demand_done_seq_.load(std::memory_order_acquire) < seq) {
      std::unique_lock<std::mutex> lk(done_mu_);
      waiter_sleeping_.store(true, std::memory_order_release);
      done_cv_.wait(lk, [&] { return demand_done_seq_.load(std::memory_order_acquire) >= seq; });
      waiter_sleeping_.store(false, std::memory_order_relaxed);
    }
    check_demand_error();
  }

  int64_t start_prefetch(const int32_t* hashes, int64_t t, int64_t stride0, int64_t cols) {
    if (!cache_.enabled() || t <= 0) return 0;
    std::vector<uint32_t> owned_rows;
    owned_rows.reserve(static_cast<size_t>(t * local_heads_));
    const int64_t valid_h = std::min(local_heads_, std::max<int64_t>(0, cols - head_start_));
    for (int64_t ti = 0; ti < t; ++ti) {
      const int32_t* row_p = hashes + ti * stride0 + head_start_;
      for (int64_t h = 0; h < valid_h; ++h) {
        const int64_t r = row_p[h];
        if (r >= vocab_start_ && r < vocab_end_) {
          owned_rows.push_back(static_cast<uint32_t>(r - vocab_start_));
        }
      }
    }
    const int64_t count = static_cast<int64_t>(owned_rows.size());
    if (count == 0) return 0;
    {
      std::lock_guard<std::mutex> g(pf_mu_);
      pf_rows_ = std::move(owned_rows);
      pf_seq_.fetch_add(1, std::memory_order_release);
    }
    if (worker_sleeping_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> g(wake_mu_);
      wake_cv_.notify_one();
    }
    return count;
  }

  std::unordered_map<std::string, int64_t> stats() const {
    std::lock_guard<std::mutex> g(stats_mu_);
    return {
        {"hits", static_cast<int64_t>(stats_.hits)},
        {"misses", static_cast<int64_t>(stats_.misses)},
        {"dedup_hits", static_cast<int64_t>(stats_.dedup_hits)},
        {"io_reads", static_cast<int64_t>(stats_.io_reads)},
        {"io_bytes", static_cast<int64_t>(stats_.io_bytes)},
        {"pf_reads", static_cast<int64_t>(stats_.pf_reads)},
        {"pf_hits", static_cast<int64_t>(stats_.pf_hits)},
        {"pf_preempted", static_cast<int64_t>(stats_.pf_preempted)},
        {"evictions", static_cast<int64_t>(stats_.evictions)},
        {"cache_rows_cap", cache_.capacity_rows()},
        {"cache_rows_used", cache_.used_rows()},
        {"cache_bytes", cache_.total_bytes()},
        {"direct_io", direct_io_ ? 1 : 0},
        {"fixed_buf", ring_fixed_buf_ ? 1 : 0},
        {"fixed_files", ring_fixed_files_ ? 1 : 0},
    };
  }

  void reset_stats() {
    reset_stats_flag_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> g(stats_mu_);
    stats_ = TableStats{};
  }

  int64_t local_heads() const noexcept { return local_heads_; }
  int64_t w_row_bytes() const noexcept { return w_row_bytes_; }
  int64_t s_row_bytes() const noexcept { return s_row_bytes_; }

 private:
  struct InFlightMeta {
    uint32_t local_row = 0;
    uint32_t unique_idx = 0;
    uint32_t inner_off = 0;
    uint32_t read_len = 0;
  };

  void ensure_dedup_capacity(size_t max_entries, size_t total_slots) {
    if (next_slot_.size() < total_slots) next_slot_.resize(total_slots);
    size_t want_pow2 = 256;
    while (want_pow2 < max_entries * 2) want_pow2 <<= 1;
    if (dedup_keys_.size() < want_pow2) {
      dedup_keys_.assign(want_pow2, kEmptyKey);
      dedup_vals_.resize(want_pow2);
    }
    dedup_mask_ = static_cast<uint32_t>(dedup_keys_.size() - 1);
  }

  void clear_dedup_touched() noexcept {
    for (uint32_t idx : dedup_touched_) dedup_keys_[idx] = kEmptyKey;
    dedup_touched_.clear();
  }

  // Returns unique index in [0, unique_rows.size()), creating a new unique entry if unseen.
  inline uint32_t dedup_insert(uint32_t local_row, int32_t out_slot) {
    uint32_t idx = mix32(local_row) & dedup_mask_;
    while (true) {
      const uint32_t k = dedup_keys_[idx];
      if (k == local_row) {
        const uint32_t u = dedup_vals_[idx];
        if (out_slot >= 0) {
          next_slot_[static_cast<size_t>(out_slot)] = unique_head_[u];
          unique_head_[u] = out_slot;
        }
        return u;
      }
      if (k == kEmptyKey) {
        const uint32_t u = static_cast<uint32_t>(unique_rows_.size());
        dedup_keys_[idx] = local_row;
        dedup_vals_[idx] = u;
        dedup_touched_.push_back(idx);
        unique_rows_.push_back(local_row);
        unique_head_.push_back(out_slot);
        if (out_slot >= 0) next_slot_[static_cast<size_t>(out_slot)] = -1;
        return u;
      }
      idx = (idx + 1) & dedup_mask_;
    }
  }

  void run_scale_reads_from_ssd(const DemandDesc& d, int64_t n) {
    // Only used when DSV41_ENGRAM_SSD_RESIDENT_SCALES=0.
    const int file_idx = (s_fd_ == w_fd_) ? 0 : 1;
    unique_rows_.clear();
    unique_head_.clear();
    ensure_dedup_capacity(static_cast<size_t>(n) + 16, static_cast<size_t>(n));
    clear_dedup_touched();

    const int64_t valid_h = std::min(local_heads_, std::max<int64_t>(0, d.hashes_cols - head_start_));
    for (int64_t ti = 0; ti < d.t; ++ti) {
      const int32_t* row_p = d.hashes + ti * d.hashes_stride0 + head_start_;
      const int64_t base = ti * local_heads_;
      for (int64_t h = 0; h < valid_h; ++h) {
        const int64_t r = row_p[h];
        if (r >= vocab_start_ && r < vocab_end_) {
          dedup_insert(static_cast<uint32_t>(r - vocab_start_), static_cast<int32_t>(base + h));
        }
      }
    }

    const size_t total_u = unique_rows_.size();
    if (total_u == 0) {
      clear_dedup_touched();
      return;
    }

    free_slots_.clear();
    for (uint32_t s = 0; s < qd_; ++s) free_slots_.push_back(qd_ - 1 - s);

    size_t next_u = 0;
    uint32_t in_flight = 0;
    while (next_u < total_u || in_flight > 0) {
      while (next_u < total_u && !free_slots_.empty()) {
        const uint32_t slot = free_slots_.back();
        free_slots_.pop_back();
        const uint32_t lr = unique_rows_[next_u];
        const uint64_t byte_off = static_cast<uint64_t>(s_offset_) +
                                  static_cast<uint64_t>(vocab_start_ + lr) * static_cast<uint64_t>(s_row_bytes_);
        const uint64_t aligned_off = byte_off & ~kSectorMask;
        const uint32_t inner_off = static_cast<uint32_t>(byte_off - aligned_off);
        const uint32_t read_len = static_cast<uint32_t>(
            (inner_off + static_cast<uint64_t>(s_row_bytes_) + kSectorMask) & ~kSectorMask);
        in_flight_meta_[slot] = {lr, static_cast<uint32_t>(next_u), inner_off, read_len};
        ring_.prep_read(slot, file_idx, aligned_off, read_len, static_cast<uint64_t>(slot));
        ++next_u;
        ++in_flight;
      }

      ring_.submit_and_wait(1);
      ring_.reap_cqes([&](uint64_t user_data, int32_t res) {
        const uint32_t slot = static_cast<uint32_t>(user_data);
        const InFlightMeta& m = in_flight_meta_[slot];
        if (res < static_cast<int32_t>(m.inner_off + s_row_bytes_)) {
          throw std::runtime_error("scale io_uring short/failed read: res=" + std::to_string(res));
        }
        const uint8_t* src = ring_.slot_buf(slot) + m.inner_off;
        for (int32_t dst_i = unique_head_[m.unique_idx]; dst_i >= 0; dst_i = next_slot_[dst_i]) {
          copy_row(d.s_host + static_cast<size_t>(dst_i) * static_cast<size_t>(s_row_bytes_), src,
                   s_row_bytes_);
        }
        ++local_stats_.io_reads;
        local_stats_.io_bytes += m.read_len;
        free_slots_.push_back(slot);
        --in_flight;
      });
    }
    clear_dedup_touched();
  }

  void execute_demand(const DemandDesc& d) {
    const int64_t n = d.t * local_heads_;
    if (n <= 0) return;
    if (d.hash_seq_flag != nullptr && d.wait_hash_seq != 0) {
      const auto t_wait0 = std::chrono::steady_clock::now();
      while (static_cast<int32_t>(__atomic_load_n(d.hash_seq_flag, __ATOMIC_ACQUIRE) -
                                  d.wait_hash_seq) < 0) {
        if (spin_us_ > 0 &&
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_wait0)
                    .count() < spin_us_) {
          cpu_relax();
        } else {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
      }
    }
    if (reset_stats_flag_.exchange(false, std::memory_order_acquire)) {
      local_stats_ = TableStats{};
    }

    unique_rows_.clear();
    unique_head_.clear();
    // Reserve upper bound only when needed (steady state = zero allocations).
    ensure_dedup_capacity(static_cast<size_t>(n) + 16, static_cast<size_t>(n));
    clear_dedup_touched();

    const int64_t valid_h = std::min(local_heads_, std::max<int64_t>(0, d.hashes_cols - head_start_));
    uint64_t step_hits = 0;
    uint64_t step_misses = 0;

    // Pass 1: probe CLOCK cache, copy hits + resident scales, deduplicate unique misses.
    // Dead/unowned rows also get neutral packed int4 (0x88 -> nibble 8, 8-8=0) and zero scales
    // so packed P2P unpackers without an ids array (e.g. n133 exchange133) produce exact +0.0.
    for (int64_t ti = 0; ti < d.t; ++ti) {
      const int32_t* row_p = d.hashes + ti * d.hashes_stride0 + head_start_;
      const int64_t base = ti * local_heads_;
      for (int64_t h = 0; h < valid_h; ++h) {
        const int64_t out_i = base + h;
        const int64_t r = row_p[h];
        if (r < vocab_start_ || r >= vocab_end_) {
          d.ids_host[out_i] = -1;
          std::memset(d.w_host + static_cast<size_t>(out_i) * static_cast<size_t>(w_row_bytes_),
                      0x88, static_cast<size_t>(w_row_bytes_));
          std::memset(d.s_host + static_cast<size_t>(out_i) * static_cast<size_t>(s_row_bytes_),
                      0x00, static_cast<size_t>(s_row_bytes_));
          continue;
        }
        d.ids_host[out_i] = static_cast<int32_t>(out_i);
        const uint32_t lr = static_cast<uint32_t>(r - vocab_start_);
        if (s_res_ptr_ != nullptr) {
          copy_row(d.s_host + static_cast<size_t>(out_i) * static_cast<size_t>(s_row_bytes_),
                   s_res_ptr_ + static_cast<size_t>(lr) * static_cast<size_t>(s_row_bytes_),
                   s_row_bytes_);
        }
        if (const uint8_t* cached = cache_.lookup(lr)) {
          copy_row(d.w_host + static_cast<size_t>(out_i) * static_cast<size_t>(w_row_bytes_),
                   cached, w_row_bytes_);
          ++step_hits;
        } else {
          dedup_insert(lr, static_cast<int32_t>(out_i));
          ++step_misses;
        }
      }
      for (int64_t h = valid_h; h < local_heads_; ++h) {
        const int64_t out_i = base + h;
        d.ids_host[out_i] = -1;
        std::memset(d.w_host + static_cast<size_t>(out_i) * static_cast<size_t>(w_row_bytes_),
                    0x88, static_cast<size_t>(w_row_bytes_));
        std::memset(d.s_host + static_cast<size_t>(out_i) * static_cast<size_t>(s_row_bytes_),
                    0x00, static_cast<size_t>(s_row_bytes_));
      }
    }
    const size_t total_u = unique_rows_.size();
    local_stats_.hits += step_hits;
    local_stats_.misses += step_misses;
    if (step_misses > total_u) {
      local_stats_.dedup_hits += (step_misses - total_u);
    }

    // Pass 2: pipeline unique weight misses through io_uring at full QD.
    // Sorting misses by file offset eliminates L2P/HMB thrashing on DRAM-less NVMe drives
    // (measured 1.9x-2.7x faster cold 16K prefill on SN7100) while preserving exact outputs.
    if (total_u > 0) {
      const bool use_sort = sort_enabled_ && total_u >= kSortMinRows;
      const uint64_t* sorted_pairs = use_sort ? radix_sort_pairs(total_u) : nullptr;
      const uint32_t cq_batch =
          (cq_batch_ > 1 && total_u >= 256) ? std::min<uint32_t>(cq_batch_, qd_) : 1u;

      free_slots_.clear();
      for (uint32_t s = 0; s < qd_; ++s) free_slots_.push_back(qd_ - 1 - s);

      size_t next_u = 0;
      uint32_t in_flight = 0;
      while (next_u < total_u || in_flight > 0) {
        while (next_u < total_u && !free_slots_.empty()) {
          const uint32_t slot = free_slots_.back();
          free_slots_.pop_back();
          uint32_t lr;
          uint32_t uidx;
          if (sorted_pairs != nullptr) {
            const uint64_t kv = sorted_pairs[next_u];
            lr = static_cast<uint32_t>(kv >> 32);
            uidx = static_cast<uint32_t>(kv & 0xFFFFFFFFULL);
          } else {
            lr = unique_rows_[next_u];
            uidx = static_cast<uint32_t>(next_u);
          }
          const uint64_t byte_off =
              static_cast<uint64_t>(w_offset_) +
              static_cast<uint64_t>(vocab_start_ + lr) * static_cast<uint64_t>(w_row_bytes_);
          const uint64_t aligned_off = byte_off & ~kSectorMask;
          const uint32_t inner_off = static_cast<uint32_t>(byte_off - aligned_off);
          const uint32_t read_len = static_cast<uint32_t>(
              (inner_off + static_cast<uint64_t>(w_row_bytes_) + kSectorMask) & ~kSectorMask);
          in_flight_meta_[slot] = {lr, uidx, inner_off, read_len};
          ring_.prep_read(slot, 0, aligned_off, read_len, static_cast<uint64_t>(slot));
          ++next_u;
          ++in_flight;
        }

        const size_t remaining = (total_u - next_u) + in_flight;
        const uint32_t mc =
            (cq_batch > 1 && remaining > cq_batch) ? std::min(cq_batch, in_flight) : 1u;
        ring_.submit_and_wait(mc, mc > 1 ? kCqBatchTimeoutUs : 0u);
        ring_.reap_cqes([&](uint64_t user_data, int32_t res) {
          const uint32_t slot = static_cast<uint32_t>(user_data);
          const InFlightMeta& m = in_flight_meta_[slot];
          if (res < static_cast<int32_t>(m.inner_off + w_row_bytes_)) {
            throw std::runtime_error("weight io_uring short/failed read: res=" +
                                     std::to_string(res));
          }
          const uint8_t* src = ring_.slot_buf(slot) + m.inner_off;
          cache_.insert(m.local_row, src, local_stats_.evictions);
          for (int32_t dst_i = unique_head_[m.unique_idx]; dst_i >= 0; dst_i = next_slot_[dst_i]) {
            copy_row(d.w_host + static_cast<size_t>(dst_i) * static_cast<size_t>(w_row_bytes_), src,
                     w_row_bytes_);
          }
          ++local_stats_.io_reads;
          local_stats_.io_bytes += m.read_len;
          free_slots_.push_back(slot);
          --in_flight;
        });
      }
    }
    clear_dedup_touched();

    if (s_res_ptr_ == nullptr) {
      run_scale_reads_from_ssd(d, n);
    }

    // Publish stats snapshot.
    {
      std::lock_guard<std::mutex> g(stats_mu_);
      stats_ = local_stats_;
    }
  }

  void execute_prefetch(const std::vector<uint32_t>& rows) {
    if (!cache_.enabled() || rows.empty()) return;

    // Deduplicate missing rows so prefetch never reads the same row twice.
    unique_rows_.clear();
    unique_head_.clear();
    ensure_dedup_capacity(rows.size() + 16, 1);
    clear_dedup_touched();

    for (uint32_t lr : rows) {
      if (has_pending_demand()) {
        ++local_stats_.pf_preempted;
        clear_dedup_touched();
        return;
      }
      if (cache_.touch(lr)) {
        ++local_stats_.pf_hits;
      } else {
        dedup_insert(lr, -1);
      }
    }

    const size_t total_u = unique_rows_.size();
    clear_dedup_touched();
    if (total_u == 0) return;

    if (sort_enabled_ && total_u >= kSortMinRows) {
      radix_sort_rows(unique_rows_);
    }
    const uint32_t cq_batch =
        (cq_batch_ > 1 && total_u >= 256) ? std::min<uint32_t>(cq_batch_, qd_) : 1u;

    free_slots_.clear();
    for (uint32_t s = 0; s < qd_; ++s) free_slots_.push_back(qd_ - 1 - s);

    size_t next_u = 0;
    uint32_t in_flight = 0;
    bool preempted = false;

    while ((next_u < total_u && !preempted) || in_flight > 0) {
      if (!preempted && has_pending_demand()) {
        preempted = true;
        ++local_stats_.pf_preempted;
      }
      while (!preempted && next_u < total_u && !free_slots_.empty()) {
        const uint32_t slot = free_slots_.back();
        free_slots_.pop_back();
        const uint32_t lr = unique_rows_[next_u];
        const uint64_t byte_off =
            static_cast<uint64_t>(w_offset_) +
            static_cast<uint64_t>(vocab_start_ + lr) * static_cast<uint64_t>(w_row_bytes_);
        const uint64_t aligned_off = byte_off & ~kSectorMask;
        const uint32_t inner_off = static_cast<uint32_t>(byte_off - aligned_off);
        const uint32_t read_len = static_cast<uint32_t>(
            (inner_off + static_cast<uint64_t>(w_row_bytes_) + kSectorMask) & ~kSectorMask);
        in_flight_meta_[slot] = {lr, 0, inner_off, read_len};
        ring_.prep_read(slot, 0, aligned_off, read_len, static_cast<uint64_t>(slot));
        ++next_u;
        ++in_flight;
      }

      if (in_flight == 0) break;
      uint32_t mc;
      uint32_t timeout_us = 0;
      if (preempted) {
        mc = in_flight;
      } else if (cq_batch > 1 && (total_u - next_u) + in_flight > cq_batch) {
        mc = std::min(cq_batch, in_flight);
        timeout_us = kCqBatchTimeoutUs;
      } else {
        mc = 1;
      }
      ring_.submit_and_wait(mc, timeout_us);
      ring_.reap_cqes([&](uint64_t user_data, int32_t res) {
        const uint32_t slot = static_cast<uint32_t>(user_data);
        const InFlightMeta& m = in_flight_meta_[slot];
        if (res >= static_cast<int32_t>(m.inner_off + w_row_bytes_)) {
          const uint8_t* src = ring_.slot_buf(slot) + m.inner_off;
          cache_.insert(m.local_row, src, local_stats_.evictions);
          ++local_stats_.pf_reads;
          local_stats_.io_bytes += m.read_len;
        }
        free_slots_.push_back(slot);
        --in_flight;
      });
    }

    {
      std::lock_guard<std::mutex> g(stats_mu_);
      stats_ = local_stats_;
    }
  }

  void do_keepalive() noexcept {
    // One 512 B O_DIRECT read keeps NVMe drive out of APST low-power states without root.
    try {
      const uint64_t aligned_off = static_cast<uint64_t>(w_offset_) & ~kSectorMask;
      ring_.prep_read(0, 0, aligned_off, kSectorBytes, 0);
      ring_.submit_and_wait(1);
      ring_.reap_cqes([](uint64_t, int32_t) {});
    } catch (...) {
    }
  }

  void worker_loop() {
    try {
      ring_.init(qd_, slot_bytes_, w_fd_, s_fd_);
      ring_fixed_buf_ = ring_.fixed_buf();
      ring_fixed_files_ = ring_.fixed_files();
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> g(init_mu_);
      init_err_ = e.what();
      init_done_ = true;
      init_cv_.notify_all();
      return;
    }
    {
      std::lock_guard<std::mutex> g(init_mu_);
      init_done_ = true;
      init_cv_.notify_all();
    }

    uint64_t seen_demand = 0;
    uint64_t seen_pf = 0;
    auto last_work = std::chrono::steady_clock::now();
    auto last_keepalive = last_work;
    std::vector<uint32_t> local_pf;

    for (;;) {
      // 1. Demand jobs always take strict priority (FIFO through 4-slot SPSC ring).
      const uint64_t cur_demand = demand_seq_.load(std::memory_order_acquire);
      if (seen_demand < cur_demand) {
        const uint64_t next_seq = seen_demand + 1;
        const DemandDesc desc = demand_ring_[next_seq & (kDemandRingSize - 1)];
        try {
          execute_demand(desc);
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> g(err_mu_);
          if (demand_err_.empty()) demand_err_ = e.what();
        }
        if (desc.ready_flag != nullptr) {
          // Release fence + atomic store: ensure all w_host/s_host/ids_host writes are
          // globally visible over PCIe before GPU cuStreamWaitValue32_v2 sees 1.
          // Always signal even on error so GPU never deadlocks; CPU raises via wait_demand().
          std::atomic_thread_fence(std::memory_order_release);
          __atomic_store_n(desc.ready_flag, 1u, __ATOMIC_RELEASE);
        }
        seen_demand = next_seq;
        g_active_demands.fetch_sub(1, std::memory_order_release);
        demand_done_seq_.store(seen_demand, std::memory_order_release);
        if (waiter_sleeping_.load(std::memory_order_acquire)) {
          std::lock_guard<std::mutex> g(done_mu_);
          done_cv_.notify_all();
        }
        last_work = std::chrono::steady_clock::now();
        last_keepalive = last_work;
        continue;
      }

      // 2. Background prefetch runs only when no demand job is pending.
      const uint64_t cur_pf = pf_seq_.load(std::memory_order_acquire);
      if (cur_pf != seen_pf) {
        {
          std::lock_guard<std::mutex> g(pf_mu_);
          local_pf = std::move(pf_rows_);
          seen_pf = pf_seq_.load(std::memory_order_relaxed);
        }
        if (!local_pf.empty()) {
          execute_prefetch(local_pf);
          local_pf.clear();
          last_work = std::chrono::steady_clock::now();
          last_keepalive = last_work;
        }
        continue;
      }

      // 3. Spin briefly after recent work so consecutive decode steps pay ~100 ns wake latency.
      const auto now = std::chrono::steady_clock::now();
      if (spin_us_ > 0 &&
          std::chrono::duration_cast<std::chrono::microseconds>(now - last_work).count() < spin_us_) {
        cpu_relax();
        continue;
      }

      // 4. Sleep on condvar, waking periodically for APST keepalive if enabled and recently active
      //    (keepalive stops after 60 s of total idle so idle power stays low).
      const bool active_recently =
          keepalive_ms_ > 0 &&
          std::chrono::duration_cast<std::chrono::seconds>(now - last_work).count() < 60;
      if (active_recently &&
          std::chrono::duration_cast<std::chrono::milliseconds>(now - last_keepalive).count() >=
              keepalive_ms_) {
        do_keepalive();
        last_keepalive = std::chrono::steady_clock::now();
        continue;
      }

      std::unique_lock<std::mutex> lk(wake_mu_);
      worker_sleeping_.store(true, std::memory_order_release);
      auto has_work = [&] {
        return demand_seq_.load(std::memory_order_acquire) != seen_demand ||
               pf_seq_.load(std::memory_order_acquire) != seen_pf;
      };
      if (!has_work()) {
        if (active_recently) {
          wake_cv_.wait_for(lk, std::chrono::milliseconds(keepalive_ms_), has_work);
        } else {
          wake_cv_.wait(lk, has_work);
        }
      }
      worker_sleeping_.store(false, std::memory_order_relaxed);
    }
  }

  int w_fd_ = -1;
  int s_fd_ = -1;
  bool direct_io_ = false;
  bool ring_fixed_buf_ = false;
  bool ring_fixed_files_ = false;

  const int64_t w_offset_;
  const int64_t w_row_bytes_;
  const int64_t w_total_rows_;
  const int64_t s_offset_;
  const int64_t s_row_bytes_;
  const int64_t s_total_rows_;
  const uint8_t* const s_res_ptr_;

  const int64_t head_start_;
  const int64_t local_heads_;
  const int64_t total_heads_;
  const int64_t vocab_start_;
  const int64_t vocab_end_;
  const int64_t local_vocab_;

  uint32_t qd_ = 128;
  size_t slot_bytes_ = 1024;
  const int64_t spin_us_;
  const int64_t keepalive_ms_;

  RowClockCache cache_;
  RawIoUring ring_;

  // Worker-only scratch (no locks needed).
  std::vector<InFlightMeta> in_flight_meta_;
  std::vector<uint32_t> free_slots_;
  std::vector<uint32_t> unique_rows_;
  std::vector<int32_t> unique_head_;
  std::vector<int32_t> next_slot_;
  std::vector<uint32_t> dedup_keys_;
  std::vector<uint32_t> dedup_vals_;
  std::vector<uint32_t> dedup_touched_;
  uint32_t dedup_mask_ = 0;
  TableStats local_stats_;
  static constexpr size_t kSortMinRows = 128;
  static constexpr uint32_t kCqBatchTimeoutUs = 250;
  static constexpr uint32_t kRadixBits = 14;
  static constexpr uint32_t kRadixBuckets = 1u << kRadixBits;
  static constexpr uint32_t kRadixMask = kRadixBuckets - 1u;

  const uint64_t* radix_sort_pairs(size_t n) {
    sort_a_.resize(n);
    sort_b_.resize(n);
    radix_cnt_.resize(kRadixBuckets);
    uint32_t max_lr = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t lr = unique_rows_[i];
      if (lr > max_lr) max_lr = lr;
      sort_a_[i] = (static_cast<uint64_t>(lr) << 32) | static_cast<uint64_t>(i);
    }
    uint64_t* src = sort_a_.data();
    uint64_t* dst = sort_b_.data();
    for (uint32_t shift = 0; shift < 32; shift += kRadixBits) {
      if (shift > 0 && (max_lr >> shift) == 0) break;
      const uint32_t nb = (shift + kRadixBits <= 32) ? kRadixBuckets : (1u << (32 - shift));
      const uint32_t mask = nb - 1u;
      std::memset(radix_cnt_.data(), 0, nb * sizeof(uint32_t));
      for (size_t i = 0; i < n; ++i) {
        ++radix_cnt_[static_cast<uint32_t>((src[i] >> (32 + shift)) & mask)];
      }
      uint32_t sum = 0;
      for (uint32_t b = 0; b < nb; ++b) {
        uint32_t c = radix_cnt_[b];
        radix_cnt_[b] = sum;
        sum += c;
      }
      for (size_t i = 0; i < n; ++i) {
        const uint64_t v = src[i];
        dst[radix_cnt_[static_cast<uint32_t>((v >> (32 + shift)) & mask)]++] = v;
      }
      std::swap(src, dst);
    }
    return src;
  }

  void radix_sort_rows(std::vector<uint32_t>& rows) {
    const size_t n = rows.size();
    sort_rows_tmp_.resize(n);
    radix_cnt_.resize(kRadixBuckets);
    uint32_t max_lr = 0;
    for (size_t i = 0; i < n; ++i) {
      if (rows[i] > max_lr) max_lr = rows[i];
    }
    uint32_t* src = rows.data();
    uint32_t* dst = sort_rows_tmp_.data();
    for (uint32_t shift = 0; shift < 32; shift += kRadixBits) {
      if (shift > 0 && (max_lr >> shift) == 0) break;
      const uint32_t nb = (shift + kRadixBits <= 32) ? kRadixBuckets : (1u << (32 - shift));
      const uint32_t mask = nb - 1u;
      std::memset(radix_cnt_.data(), 0, nb * sizeof(uint32_t));
      for (size_t i = 0; i < n; ++i) {
        ++radix_cnt_[(src[i] >> shift) & mask];
      }
      uint32_t sum = 0;
      for (uint32_t b = 0; b < nb; ++b) {
        uint32_t c = radix_cnt_[b];
        radix_cnt_[b] = sum;
        sum += c;
      }
      for (size_t i = 0; i < n; ++i) {
        const uint32_t v = src[i];
        dst[radix_cnt_[(v >> shift) & mask]++] = v;
      }
      std::swap(src, dst);
    }
    if (src != rows.data()) {
      std::memcpy(rows.data(), src, n * sizeof(uint32_t));
    }
  }

  const bool sort_enabled_ = env_int_default("DSV41_ENGRAM_SSD_SORT", 1) != 0;
  const uint32_t cq_batch_ =
      static_cast<uint32_t>(std::max<int64_t>(1, env_int_default("DSV41_ENGRAM_SSD_CQ_BATCH", 16)));
  std::vector<uint64_t> sort_a_;
  std::vector<uint64_t> sort_b_;
  std::vector<uint32_t> sort_rows_tmp_;
  std::vector<uint32_t> radix_cnt_;

  // Cross-thread synchronization.
  std::mutex init_mu_;
  std::condition_variable init_cv_;
  bool init_done_ = false;
  std::string init_err_;

  static constexpr size_t kDemandRingSize = 4;
  inline bool has_pending_demand() const noexcept {
    return demand_seq_.load(std::memory_order_acquire) !=
               demand_done_seq_.load(std::memory_order_relaxed) ||
           g_active_demands.load(std::memory_order_acquire) > 0;
  }
  DemandDesc demand_ring_[kDemandRingSize];
  std::mutex err_mu_;
  std::string demand_err_;
  std::atomic<uint64_t> demand_seq_{0};
  std::atomic<uint64_t> demand_done_seq_{0};
  std::mutex done_mu_;
  std::condition_variable done_cv_;
  std::atomic<bool> waiter_sleeping_{false};

  std::mutex pf_mu_;
  std::vector<uint32_t> pf_rows_;
  std::atomic<uint64_t> pf_seq_{0};

  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
  std::atomic<bool> worker_sleeping_{false};
  std::atomic<bool> reset_stats_flag_{false};

  mutable std::mutex stats_mu_;
  TableStats stats_;
};

std::vector<TableEngine*> engines;  // leaked on purpose (detached worker threads)
std::mutex engines_mu;

TableEngine& get_engine(int64_t handle) {
  std::lock_guard<std::mutex> g(engines_mu);
  TORCH_CHECK(handle >= 0 && handle < static_cast<int64_t>(engines.size()),
              "engram_io: bad table handle ", handle);
  return *engines[handle];
}

// ---------------------------------------------------------------------------
// Fast C++ CPU n-gram Hasher (bit-exact with common/engram.py _hash_ids_kernel)
// ---------------------------------------------------------------------------
inline int64_t fast_mod_pos(int64_t val, uint64_t p, uint64_t inv) noexcept {
  if (__builtin_expect(val >= 0, 1)) {
    const uint64_t u = static_cast<uint64_t>(val);
    const uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(u) * inv) >> 64);
    uint64_t r = u - q * p;
    while (r >= p) r -= p;
    return static_cast<int64_t>(r);
  }
  int64_t r = val % static_cast<int64_t>(p);
  if (r < 0) r += static_cast<int64_t>(p);
  return r;
}

}  // namespace

bool probe_io_uring() {
  struct io_uring_params p;
  std::memset(&p, 0, sizeof(p));
  int fd = sys_io_uring_setup(16, &p);
  if (fd >= 0) {
    close(fd);
    return true;
  }
  return false;
}

int64_t create_table(const std::string& w_path, int64_t w_offset, int64_t w_row_bytes,
                     int64_t w_total_rows, const std::string& s_path, int64_t s_offset,
                     int64_t s_row_bytes, int64_t s_total_rows,
                     c10::optional<torch::Tensor> s_res, int64_t head_start, int64_t local_heads,
                     int64_t total_heads, int64_t vocab_start, int64_t vocab_end,
                     int64_t cache_bytes, int64_t qd, int64_t spin_us, int64_t keepalive_ms,
                     bool use_direct) {
  const uint8_t* s_res_ptr = nullptr;
  if (s_res.has_value()) {
    TORCH_CHECK(s_res->device().is_cpu() && s_res->is_contiguous() &&
                    s_res->scalar_type() == torch::kUInt8 && s_res->dim() == 2,
                "engram_io: s_res must be contiguous CPU [local_rows, s_row_bytes] uint8");
    TORCH_CHECK(s_res->size(0) == (vocab_end - vocab_start) && s_res->size(1) == s_row_bytes,
                "engram_io: s_res shape mismatch");
    s_res_ptr = s_res->data_ptr<uint8_t>();
  }
  auto* eng = new TableEngine(w_path, w_offset, w_row_bytes, w_total_rows, s_path, s_offset,
                              s_row_bytes, s_total_rows, s_res_ptr, head_start, local_heads,
                              total_heads, vocab_start, vocab_end, cache_bytes, qd, spin_us,
                              keepalive_ms, use_direct);
  std::lock_guard<std::mutex> g(engines_mu);
  engines.push_back(eng);
  return static_cast<int64_t>(engines.size()) - 1;
}

int64_t start_gather(int64_t handle, const torch::Tensor& hashes_2d, const torch::Tensor& w_host,
                     const torch::Tensor& s_host, const torch::Tensor& ids_host,
                     c10::optional<torch::Tensor> ready_flag_opt,
                     c10::optional<torch::Tensor> hash_seq_flag_opt,
                     int64_t wait_hash_seq) {
  TORCH_CHECK(hashes_2d.device().is_cpu() && hashes_2d.dim() == 2 &&
                  hashes_2d.scalar_type() == torch::kInt32 && hashes_2d.stride(1) == 1,
              "engram_io: hashes_2d must be CPU [T, C] int32 with stride(1)==1");
  TORCH_CHECK(w_host.device().is_cpu() && w_host.is_contiguous() && w_host.dim() == 2 &&
                  w_host.scalar_type() == torch::kUInt8,
              "engram_io: w_host must be contiguous CPU uint8 2D");
  TORCH_CHECK(s_host.device().is_cpu() && s_host.is_contiguous() && s_host.dim() == 2 &&
                  s_host.scalar_type() == torch::kUInt8,
              "engram_io: s_host must be contiguous CPU uint8 2D");
  TORCH_CHECK(ids_host.device().is_cpu() && ids_host.is_contiguous() && ids_host.dim() == 1 &&
                  ids_host.scalar_type() == torch::kInt32,
              "engram_io: ids_host must be contiguous CPU int32 1D");

  DemandDesc desc;
  desc.hashes = hashes_2d.data_ptr<int32_t>();
  desc.t = hashes_2d.size(0);
  desc.hashes_stride0 = hashes_2d.stride(0);
  desc.hashes_cols = hashes_2d.size(1);
  desc.w_host = w_host.data_ptr<uint8_t>();
  desc.s_host = s_host.data_ptr<uint8_t>();
  desc.ids_host = ids_host.data_ptr<int32_t>();
  if (ready_flag_opt.has_value() && ready_flag_opt->defined()) {
    TORCH_CHECK(ready_flag_opt->device().is_cpu() && ready_flag_opt->is_contiguous() &&
                    ready_flag_opt->scalar_type() == torch::kInt32 && ready_flag_opt->numel() >= 1,
                "engram_io: ready_flag must be contiguous CPU int32[>=1]");
    desc.ready_flag = reinterpret_cast<uint32_t*>(ready_flag_opt->data_ptr<int32_t>());
  }
  if (hash_seq_flag_opt.has_value() && hash_seq_flag_opt->defined()) {
    TORCH_CHECK(hash_seq_flag_opt->device().is_cpu() && hash_seq_flag_opt->is_contiguous() &&
                    hash_seq_flag_opt->scalar_type() == torch::kInt32 &&
                    hash_seq_flag_opt->numel() >= 1,
                "engram_io: hash_seq_flag must be contiguous CPU int32[>=1]");
    desc.hash_seq_flag = reinterpret_cast<const uint32_t*>(hash_seq_flag_opt->data_ptr<int32_t>());
    desc.wait_hash_seq = static_cast<uint32_t>(wait_hash_seq);
  }

  pybind11::gil_scoped_release release;
  TableEngine& eng = get_engine(handle);
  const int64_t need_rows = desc.t * eng.local_heads();
  TORCH_CHECK(w_host.size(0) >= need_rows && w_host.size(1) == eng.w_row_bytes(),
              "engram_io: w_host shape too small or row_bytes mismatch");
  TORCH_CHECK(s_host.size(0) >= need_rows && s_host.size(1) == eng.s_row_bytes(),
              "engram_io: s_host shape too small or row_bytes mismatch");
  TORCH_CHECK(ids_host.size(0) >= need_rows, "engram_io: ids_host too small");
  return eng.start_demand(desc);
}

void set_flag_u32(const torch::Tensor& flag_t, int64_t val) {
  TORCH_CHECK(flag_t.device().is_cpu() && flag_t.is_contiguous() &&
                  flag_t.scalar_type() == torch::kInt32 && flag_t.numel() >= 1,
              "engram_io: flag must be contiguous CPU int32[>=1]");
  auto* p = reinterpret_cast<uint32_t*>(flag_t.data_ptr<int32_t>());
  std::atomic_thread_fence(std::memory_order_release);
  __atomic_store_n(p, static_cast<uint32_t>(val), __ATOMIC_RELEASE);
}

void wait_flag_eq(const torch::Tensor& flag_t, int64_t target, int64_t timeout_ms) {
  TORCH_CHECK(flag_t.device().is_cpu() && flag_t.is_contiguous() &&
                  flag_t.scalar_type() == torch::kInt32 && flag_t.numel() >= 1,
              "engram_io: flag must be contiguous CPU int32[>=1]");
  const auto* p = reinterpret_cast<const uint32_t*>(flag_t.data_ptr<int32_t>());
  const uint32_t want = static_cast<uint32_t>(target);
  pybind11::gil_scoped_release release;
  if (__atomic_load_n(p, __ATOMIC_ACQUIRE) == want) return;
  const auto t0 = std::chrono::steady_clock::now();
  while (__atomic_load_n(p, __ATOMIC_ACQUIRE) != want) {
    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
    if (elapsed_us < 1000) {
      cpu_relax();
    } else if (timeout_ms > 0 && elapsed_us >= timeout_ms * 1000) {
      throw std::runtime_error("engram_io: wait_flag_eq timed out after " +
                               std::to_string(timeout_ms) + " ms (got=" +
                               std::to_string(__atomic_load_n(p, __ATOMIC_RELAXED)) +
                               ", want=" + std::to_string(want) + ")");
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
}

void wait_gather(int64_t handle, int64_t seq) {
  pybind11::gil_scoped_release release;
  get_engine(handle).wait_demand(seq);
}

int64_t start_prefetch(int64_t handle, const torch::Tensor& hashes_2d) {
  TORCH_CHECK(hashes_2d.device().is_cpu() && hashes_2d.dim() == 2 &&
                  hashes_2d.scalar_type() == torch::kInt32 && hashes_2d.stride(1) == 1,
              "engram_io: prefetch hashes_2d must be CPU [T, C] int32 with stride(1)==1");
  const int32_t* ptr = hashes_2d.data_ptr<int32_t>();
  const int64_t t = hashes_2d.size(0);
  const int64_t stride0 = hashes_2d.stride(0);
  const int64_t cols = hashes_2d.size(1);
  pybind11::gil_scoped_release release;
  return get_engine(handle).start_prefetch(ptr, t, stride0, cols);
}

std::unordered_map<std::string, int64_t> table_stats(int64_t handle) {
  return get_engine(handle).stats();
}

void reset_stats(int64_t handle) { get_engine(handle).reset_stats(); }

// Compute n-gram hashes on CPU for a list of (tokens_1d_int32, start_pos, length) spans.
// Bit-identical to vllm.models.deepseek_v41.common.engram._hash_ids_kernel.
void hash_spans(const std::vector<torch::Tensor>& token_arrays, const std::vector<int64_t>& starts,
                const std::vector<int64_t>& lengths, const torch::Tensor& token_map,
                const torch::Tensor& multipliers, const torch::Tensor& primes,
                const torch::Tensor& offsets, int64_t pad_id, int64_t dead_id,
                int64_t image_sentinel_id, torch::Tensor out_hashes) {
  const size_t nspans = token_arrays.size();
  TORCH_CHECK(starts.size() == nspans && lengths.size() == nspans, "hash_spans: span length mismatch");
  TORCH_CHECK(token_map.device().is_cpu() && token_map.is_contiguous() &&
                  token_map.scalar_type() == torch::kInt32 && token_map.dim() == 1,
              "hash_spans: token_map must be 1D contiguous CPU int32");
  TORCH_CHECK(multipliers.device().is_cpu() && multipliers.is_contiguous() &&
                  multipliers.scalar_type() == torch::kInt64 && multipliers.dim() == 2,
              "hash_spans: multipliers must be 2D contiguous CPU int64");
  TORCH_CHECK(primes.device().is_cpu() && primes.is_contiguous() &&
                  primes.scalar_type() == torch::kInt64 && primes.dim() == 3,
              "hash_spans: primes must be 3D contiguous CPU int64");
  TORCH_CHECK(offsets.device().is_cpu() && offsets.is_contiguous() &&
                  offsets.scalar_type() == torch::kInt64 && offsets.dim() == 2,
              "hash_spans: offsets must be 2D contiguous CPU int64");

  const int64_t num_layers = multipliers.size(0);
  const int64_t max_ngram = multipliers.size(1);
  const int64_t num_heads = primes.size(2);
  const int64_t n_hash_cols = (max_ngram - 1) * num_heads;
  TORCH_CHECK(primes.size(0) == num_layers && primes.size(1) == max_ngram - 1 &&
                  offsets.size(0) == num_layers && offsets.size(1) == n_hash_cols,
              "hash_spans: primes/offsets shape mismatch");
  TORCH_CHECK(max_ngram <= 8, "hash_spans: max_ngram > 8 unsupported");

  int64_t total_tokens = 0;
  struct SpanView {
    const int32_t* ptr;
    int64_t arr_len;
    int64_t start;
    int64_t len;
  };
  std::vector<SpanView> spans;
  spans.reserve(nspans);
  for (size_t i = 0; i < nspans; ++i) {
    const auto& arr = token_arrays[i];
    TORCH_CHECK(arr.device().is_cpu() && arr.is_contiguous() &&
                    arr.scalar_type() == torch::kInt32 && arr.dim() == 1,
                "hash_spans: token arrays must be 1D contiguous CPU int32");
    TORCH_CHECK(starts[i] >= 0 && lengths[i] >= 0 && starts[i] + lengths[i] <= arr.size(0),
                "hash_spans: span out of bounds");
    spans.push_back({arr.data_ptr<int32_t>(), arr.size(0), starts[i], lengths[i]});
    total_tokens += lengths[i];
  }

  TORCH_CHECK(out_hashes.device().is_cpu() && out_hashes.is_contiguous() &&
                  out_hashes.scalar_type() == torch::kInt32 && out_hashes.dim() == 3 &&
                  out_hashes.size(0) >= total_tokens && out_hashes.size(1) == num_layers &&
                  out_hashes.size(2) == n_hash_cols,
              "hash_spans: out_hashes shape mismatch");
  if (total_tokens == 0) return;

  const int32_t* tmap = token_map.data_ptr<int32_t>();
  const int64_t vocab_size = token_map.size(0);
  const int64_t* mult_ptr = multipliers.data_ptr<int64_t>();
  const int64_t* prime_ptr = primes.data_ptr<int64_t>();
  const int64_t* off_ptr = offsets.data_ptr<int64_t>();
  int32_t* out_ptr = out_hashes.data_ptr<int32_t>();

  // Precompute Barrett reciprocals once per call (only num_layers * n_hash_cols <= 48 entries).
  const int64_t total_cols = num_layers * n_hash_cols;
  std::vector<uint64_t> inv_primes(static_cast<size_t>(total_cols));
  for (int64_t c = 0; c < total_cols; ++c) {
    const uint64_t p = static_cast<uint64_t>(prime_ptr[c]);
    TORCH_CHECK(p > 1, "hash_spans: prime must be > 1");
    inv_primes[static_cast<size_t>(c)] =
        static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) / p);
  }

  pybind11::gil_scoped_release release;

  int64_t out_tok = 0;
  for (const SpanView& sp : spans) {
    for (int64_t j = 0; j < sp.len; ++j) {
      const int64_t pos = sp.start + j;
      // Map the up-to-max_ngram lookback tokens once and reuse across all layers.
      int64_t vals[8];
      bool blocked = false;
      for (int64_t shift = 0; shift < max_ngram; ++shift) {
        const int64_t lb = pos - shift;
        if (lb < 0) {
          blocked = true;
        } else if (!blocked) {
          const int32_t tid = sp.ptr[lb];
          if (tid == image_sentinel_id || tid < 0 || tid >= vocab_size) {
            blocked = true;
          } else {
            const int32_t mapped = tmap[tid];
            if (mapped == dead_id) {
              blocked = true;
            } else {
              vals[shift] = static_cast<int64_t>(mapped);
              continue;
            }
          }
        }
        vals[shift] = pad_id;
      }

      for (int64_t layer = 0; layer < num_layers; ++layer) {
        const int64_t* m = mult_ptr + layer * max_ngram;
        const int64_t p_base = layer * n_hash_cols;
        const int64_t* prm = prime_ptr + p_base;
        const uint64_t* inv = inv_primes.data() + p_base;
        const int64_t* off = off_ptr + p_base;
        int32_t* dst = out_ptr + ((out_tok + j) * num_layers + layer) * n_hash_cols;

        int64_t rolling = vals[0] * m[0];
        for (int64_t shift = 1; shift < max_ngram; ++shift) {
          rolling ^= vals[shift] * m[shift];
          const int64_t col_base = (shift - 1) * num_heads;
          for (int64_t h = 0; h < num_heads; ++h) {
            const int64_t c = col_base + h;
            const int64_t rem = fast_mod_pos(rolling, static_cast<uint64_t>(prm[c]), inv[c]);
            dst[c] = static_cast<int32_t>(rem + off[c]);
          }
        }
      }
    }
    out_tok += sp.len;
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("probe_io_uring", &probe_io_uring);
  m.def("create_table", &create_table);
  m.def("start_gather", &start_gather,
        pybind11::arg("handle"), pybind11::arg("hashes_2d"), pybind11::arg("w_host"),
        pybind11::arg("s_host"), pybind11::arg("ids_host"),
        pybind11::arg("ready_flag") = c10::nullopt,
        pybind11::arg("hash_seq_flag") = c10::nullopt,
        pybind11::arg("wait_hash_seq") = 0);
  m.def("wait_gather", &wait_gather);
  m.def("set_flag_u32", &set_flag_u32);
  m.def("wait_flag_eq", &wait_flag_eq,
        pybind11::arg("flag_t"), pybind11::arg("target"),
        pybind11::arg("timeout_ms") = 30000);
  m.def("start_prefetch", &start_prefetch);
  m.def("table_stats", &table_stats);
  m.def("reset_stats", &reset_stats);
  m.def("hash_spans", &hash_spans);
}
