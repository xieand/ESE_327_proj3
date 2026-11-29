// Each record is encoded as one (feature index, value) pair per attribute.
// This represents one-hot categories without storing a dense one-hot table.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "dataset.h"

namespace ml {

class Encoder {
public:
    // Fit means, standard deviations, and category vocabularies using train rows.
    // Each categorical column gets one extra indicator for unseen values.
    void fit(const Dataset& train);
    int num_features() const { return n_features_; }

    // Row-major by default: pair (r, a) is at r * num_attrs + a.
    // With column_major, the pair is at a * num_rows + r.
    void transform(const Dataset& data, std::vector<int32_t>& index, std::vector<float>& value,
                   bool column_major = false) const;

private:
    struct Column {
        std::string name;
        bool numeric = false;
        int32_t offset = 0;  // Numeric feature or reserved unseen-category indicator.
        double mean = 0;
        double scale = 1;
        std::unordered_map<std::string, int32_t> categories;
    };

    int n_features_ = 0;
    std::vector<Column> columns_;
};

}  // namespace ml
