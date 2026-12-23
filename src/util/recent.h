// The last few results of an expensive step, by a key that holds everything that shaped them. In RAM only: a restart computes them anew.
// Used from the job queue's worker thread only.
#pragma once
#include <deque>
#include <string>
#include <utility>

template <class V>
class Recent {
public:
    explicit Recent(size_t entries) : entries_(entries) {}
    const V* find(const std::string& key) const {
        for (auto& e : q_) if (e.first == key) return &e.second;
        return nullptr;
    }
    void put(const std::string& key, V value) {
        q_.emplace_front(key, std::move(value));
        if (q_.size() > entries_) q_.pop_back();
    }
private:
    std::deque<std::pair<std::string, V>> q_;                        // newest first
    size_t entries_;
};
