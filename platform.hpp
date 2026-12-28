#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#endif

namespace vela {

enum class MmapAdvice {
    WillNeed,
    DontNeed,
};

struct MappedFile {
    const uint8_t* base = nullptr;
    size_t         size = 0;

#if defined(_WIN32)
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    HANDLE map_handle  = nullptr;
#else
    int    fd          = -1;
#endif

    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    bool open(const std::string& path) {
        close();
#if defined(_WIN32)
        file_handle = CreateFileA(
            path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (file_handle == INVALID_HANDLE_VALUE) {
            close();
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(file_handle, &li) || li.QuadPart <= 0) {
            close();
            return false;
        }
        size = static_cast<size_t>(li.QuadPart);
        map_handle = CreateFileMappingA(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!map_handle) {
            close();
            return false;
        }
        void* ptr = MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0);
        if (!ptr) {
            close();
            return false;
        }
        base = static_cast<const uint8_t*>(ptr);
        return true;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close();
            return false;
        }
        size      = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            close();
            return false;
        }
        base = static_cast<const uint8_t*>(ptr);
        return true;
#endif
    }

    void advise(uint64_t offset, uint64_t length, MmapAdvice advice) const {
        if (!base || length == 0 || offset >= size) return;
        uint64_t end = offset + length;
        if (end > size) end = size;
#if defined(_WIN32)
        if (advice == MmapAdvice::WillNeed) {
            using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            static PrefetchFn pfn = reinterpret_cast<PrefetchFn>(
                GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
            if (pfn) {
                WIN32_MEMORY_RANGE_ENTRY entry{};
                entry.VirtualAddress = const_cast<uint8_t*>(base + offset);
                entry.NumberOfBytes  = static_cast<SIZE_T>(end - offset);
                pfn(GetCurrentProcess(), 1, &entry, 0);
            }
        }
        // DontNeed on read-only file mappings is managed by the Windows standby list.
#else
        uint64_t pa = (offset + 4095ull) & ~4095ull;
        uint64_t pb = end & ~4095ull;
        if (pb > pa) {
            int flag = (advice == MmapAdvice::WillNeed) ? MADV_WILLNEED : MADV_DONTNEED;
            ::madvise(const_cast<uint8_t*>(base + pa), static_cast<size_t>(pb - pa), flag);
        }
#endif
    }

    void close() {
#if defined(_WIN32)
        if (base) UnmapViewOfFile(base);
        if (map_handle) CloseHandle(map_handle);
        if (file_handle != INVALID_HANDLE_VALUE) CloseHandle(file_handle);
        file_handle = INVALID_HANDLE_VALUE;
        map_handle  = nullptr;
#else
        if (base && size) ::munmap(const_cast<uint8_t*>(base), size);
        if (fd >= 0) ::close(fd);
        fd = -1;
#endif
        base = nullptr;
        size = 0;
    }

    ~MappedFile() { close(); }
};

inline uint64_t available_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullAvailPhys);
    }
    return 0;
#elif defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
            kb = static_cast<uint64_t>(v);
            break;
        }
    }
    std::fclose(f);
    return kb * 1024ull;
#elif defined(__APPLE__)
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_size = 4096;
    host_page_size(mach_host_self(), &page_size);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        return static_cast<uint64_t>(vm_stat.free_count + vm_stat.inactive_count) * page_size;
    }
    return 0;
#else
    return 0;
#endif
}

inline bool read_exact_file_parallel(const std::string& path, uint8_t* dst,
                                     size_t expected_bytes, size_t chunk_bytes) {
#if defined(_WIN32)
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li) || static_cast<size_t>(li.QuadPart) != expected_bytes) {
        CloseHandle(fh);
        return false;
    }
    size_t off = 0;
    while (off < expected_bytes) {
        DWORD to_read = static_cast<DWORD>(
            (expected_bytes - off > 64ull * 1024 * 1024) ? (64ull * 1024 * 1024) : (expected_bytes - off));
        DWORD got = 0;
        if (!ReadFile(fh, dst + off, to_read, &got, nullptr) || got == 0) {
            CloseHandle(fh);
            return false;
        }
        off += static_cast<size_t>(got);
    }
    CloseHandle(fh);
    (void)chunk_bytes;
    return true;
#else
    int cfd = ::open(path.c_str(), O_RDONLY);
    if (cfd < 0) return false;
    struct stat cst{};
    if (fstat(cfd, &cst) != 0 || static_cast<size_t>(cst.st_size) != expected_bytes) {
        ::close(cfd);
        return false;
    }
    size_t n_chunks = (chunk_bytes > 0) ? ((expected_bytes + chunk_bytes - 1) / chunk_bytes) : 1;
    bool ok = true;
    #pragma omp parallel for schedule(static) num_threads(4) reduction(&& : ok)
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        size_t off = ci * chunk_bytes;
        size_t rem = (off + chunk_bytes <= expected_bytes) ? chunk_bytes : (expected_bytes - off);
        uint8_t* p = dst + off;
        while (rem > 0) {
            ssize_t r = ::pread(cfd, p, rem, static_cast<off_t>(off));
            if (r <= 0) { ok = false; break; }
            p += static_cast<size_t>(r);
            off += static_cast<size_t>(r);
            rem -= static_cast<size_t>(r);
        }
    }
    ::close(cfd);
    return ok;
#endif
}

inline bool write_file_atomic(const std::string& path, const uint8_t* data, size_t bytes) {
    std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = (bytes - off > 16ull * 1024 * 1024) ? (16ull * 1024 * 1024) : (bytes - off);
        size_t w = std::fwrite(data + off, 1, chunk, f);
        if (w == 0) {
            std::fclose(f);
            std::remove(tmp.c_str());
            return false;
        }
        off += w;
    }
    std::fclose(f);
#if defined(_WIN32)
    return MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return std::rename(tmp.c_str(), path.c_str()) == 0;
#endif
}

} // namespace vela
