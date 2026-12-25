#include "pih3/mmap_file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace pih3 {

MappedFile::MappedFile(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("MappedFile: failed to open '" + path + "': " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("MappedFile: invalid size for '" + path + "'");
    }
    size_ = static_cast<std::size_t>(st.st_size);
    void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
        ::close(fd_);
        fd_ = -1;
        size_ = 0;
        throw std::runtime_error("MappedFile: mmap failed for '" + path + "': " + std::strerror(errno));
    }
    data_ = static_cast<std::uint8_t*>(p);
    // Enable aggressive sequential kernel readahead (MADV_RANDOM disables readahead -> 74k 4KB IOPS/layer = 10s stall!)
    ::madvise(data_, size_, MADV_SEQUENTIAL);
}

MappedFile::~MappedFile() { close_file(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)), fd_(other.fd_), data_(other.data_), size_(other.size_) {
    other.fd_ = -1;
    other.data_ = nullptr;
    other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close_file();
        path_ = std::move(other.path_);
        fd_ = other.fd_;
        data_ = other.data_;
        size_ = other.size_;
        other.fd_ = -1;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void MappedFile::close_file() noexcept {
    if (data_ && size_ > 0) {
        ::munmap(data_, size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    data_ = nullptr;
    size_ = 0;
    fd_ = -1;
}

void MappedFile::advise_willneed(std::size_t offset, std::size_t bytes) const noexcept {
    if (!data_ || bytes == 0 || offset >= size_) return;
    const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const std::size_t aligned_off = offset & ~(page - 1);
    const std::size_t end = std::min(size_, offset + bytes);
    if (end > aligned_off) {
        ::madvise(data_ + aligned_off, end - aligned_off, MADV_WILLNEED);
    }
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
    if (!data_ || bytes == 0 || offset >= size_) return;
    const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const std::size_t aligned_off = offset & ~(page - 1);
    const std::size_t end = std::min(size_, offset + bytes);
    if (end > aligned_off) {
        ::madvise(data_ + aligned_off, end - aligned_off, MADV_DONTNEED);
    }
}

bool MappedFile::read_at(std::size_t offset, void* dst, std::size_t bytes) const noexcept {
    if (fd_ < 0 || offset + bytes > size_) return false;
    auto* out = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd_, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

} // namespace pih3
