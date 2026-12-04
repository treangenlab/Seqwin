#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>

namespace seqwin {

/**
 * @brief Move-only, fixed-size owning array with contiguous storage.
 *
 * Elements are default-initialized with `new T[size]`, avoiding unnecessary
 * value-initialization. Elements or members with indeterminate values must be
 * assigned before being read.
 */
template <typename T>
class Array {
public:
    using value_type = T;

    Array() noexcept = default;

    explicit Array(std::size_t size)
        : size_(size)
        , data_(size == 0 ? nullptr : new T[size])
    {}

    Array(std::size_t size, const T& value)
        : Array(size)
    {
        std::fill(begin(), end(), value);
    }

    Array(const Array&) = delete;
    Array& operator=(const Array&) = delete;

    Array(Array&& other) noexcept
        : size_(other.size_)
        , data_(std::move(other.data_))
    {
        other.size_ = 0;
    }

    Array& operator=(Array&& other) noexcept {
        if (this != &other) {
            data_ = std::move(other.data_);
            size_ = other.size_;
            other.size_ = 0;
        }
        return *this;
    }

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    T* data() noexcept { return data_.get(); }
    const T* data() const noexcept { return data_.get(); }
    T* begin() noexcept { return data_.get(); }
    const T* begin() const noexcept { return data_.get(); }
    T* end() noexcept { return data_.get() + size_; }
    const T* end() const noexcept { return data_.get() + size_; }
    const T* cbegin() const noexcept { return data_.get(); }
    const T* cend() const noexcept { return data_.get() + size_; }

    T& operator[](std::size_t i) noexcept { return data_[i]; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }

    T& front() noexcept { return data_[0]; }
    const T& front() const noexcept { return data_[0]; }
    T& back() noexcept { return data_[size_ - 1]; }
    const T& back() const noexcept { return data_[size_ - 1]; }

    void swap(Array& other) noexcept {
        std::swap(size_, other.size_);
        std::swap(data_, other.data_);
    }

    friend void swap(Array& a, Array& b) noexcept { a.swap(b); }

    void reset() noexcept {
        data_.reset();
        size_ = 0;
    }

private:
    std::size_t size_ = 0;
    std::unique_ptr<T[]> data_;
};

/**
 * @brief Read-only, non-owning view over a contiguous array.
 *
 * The underlying array must remain valid for the lifetime of the view.
 */
template <typename T>
class ArrayView {
public:
    using value_type = T;

    ArrayView(const T* data, std::size_t size) noexcept
        : data_(data)
        , size_(size)
    {}

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    const T* data() const noexcept { return data_; }
    const T* begin() const noexcept { return data_; }
    const T* end() const noexcept { return size_ == 0 ? data_ : data_ + size_; }
    const T* cbegin() const noexcept { return begin(); }
    const T* cend() const noexcept { return end(); }

    const T& operator[](std::size_t i) const noexcept { return data_[i]; }

    const T& front() const noexcept { return data_[0]; }
    const T& back() const noexcept { return data_[size_ - 1]; }

private:
    const T* data_;
    std::size_t size_;
};

} // namespace seqwin
