#pragma once

#include <cstddef>
#include <mutex>

namespace seg::api {

// Counts running segmentation jobs against a fixed limit. Must outlive every JobGuard on it.
class JobLimiter {
public:
    explicit JobLimiter(std::size_t limit = 2) : limit_(limit) {}

private:
    friend class JobGuard;
    std::mutex mutex_;
    std::size_t active_ = 0;
    const std::size_t limit_;
};

// Holds one job slot for its lifetime if one was free at construction; never waits.
// The mutex is held only while the counter is read or changed.
class JobGuard {
public:
    explicit JobGuard(JobLimiter& limiter) : limiter_(limiter) {
        const std::lock_guard<std::mutex> lock(limiter_.mutex_);
        if (limiter_.active_ < limiter_.limit_) {
            ++limiter_.active_;
            acquired_ = true;
        }
    }
    ~JobGuard() {
        if (!acquired_) return;
        const std::lock_guard<std::mutex> lock(limiter_.mutex_);
        --limiter_.active_;
    }
    JobGuard(const JobGuard&) = delete;
    JobGuard& operator=(const JobGuard&) = delete;
    JobGuard(JobGuard&&) = delete;
    JobGuard& operator=(JobGuard&&) = delete;

    bool acquired() const noexcept { return acquired_; }

private:
    JobLimiter& limiter_;
    bool acquired_ = false;
};

}  // namespace seg::api
