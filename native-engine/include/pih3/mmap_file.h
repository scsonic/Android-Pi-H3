#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace pih3 {

// Zero-copy read-only POSIX mmap file with madvise(WILLNEED/DONTNEED) page lifecycle control
// for streaming 11.8 GB Tela INT4/W4A8 safetensors under < 2.5 GB RAM on Qualcomm Android devices.
class MappedFile {
public:
    MappedFile() = default;
    explicit MappedFile(const std::string& path);
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    const std::uint8_t* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    int fd() const noexcept { return fd_; }
    const std::string& path() const noexcept { return path_; }
    bool valid() const noexcept { return data_ != nullptr && size_ > 0; }

    // Async kernel page-cache prefetch for upcoming layer weights (layer L+1 while L computes)
    void advise_willneed(std::size_t offset, std::size_t bytes) const noexcept;

    // Immediately drop OS page-cache pages for finished layer weights so Android LMK never kills us
    void advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept;

    // Direct pread into aligned staging buffer (useful for O_DIRECT / ring buffer streaming)
    bool read_at(std::size_t offset, void* dst, std::size_t bytes) const noexcept;

private:
    void close_file() noexcept;

    std::string path_;
    int fd_ = -1;
    std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace pih3
