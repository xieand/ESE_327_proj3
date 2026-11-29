#include "encode.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ml {

void Encoder::fit(const Dataset& train) {
    std::vector<Column> fitted(train.num_attrs());
    int n_features = 0;
    const size_t n = train.num_rows();
    for (int a = 0; a < train.num_attrs(); ++a) {
        const Attribute& attr = train.attrs[a];
        Column& column = fitted[a];
        column.name = attr.name;
        column.numeric = attr.numeric;
        column.offset = n_features++;
        const float* col = train.column(a);

        if (!attr.numeric) {
            // Subsets retain the source dictionary. Learn only the categories
            // actually present in the training rows.
            std::vector<bool> seen(attr.values.size());
            for (size_t i = 0; i < n; ++i) {
                const auto code = static_cast<size_t>(col[i]);
                if (seen[code]) continue;
                seen[code] = true;
                column.categories.emplace(attr.values[code], n_features++);
            }
            continue;
        }

        double sum = 0;
        size_t count = 0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isnan(col[i])) continue;
            sum += col[i];
            ++count;
        }
        if (count == 0) continue;
        column.mean = sum / count;

        double squared_deviations = 0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isnan(col[i])) continue;
            const double diff = col[i] - column.mean;
            squared_deviations += diff * diff;
        }
        const double sd = std::sqrt(squared_deviations / count);
        if (sd > 0) column.scale = sd;
    }
    columns_ = std::move(fitted);
    n_features_ = n_features;
}

void Encoder::transform(const Dataset& data, std::vector<int32_t>& index, std::vector<float>& value,
                        bool column_major) const {
    const size_t n_attrs = columns_.size();
    if (data.attrs.size() != n_attrs) throw std::invalid_argument("encoder schema has a different attribute count");
    for (size_t a = 0; a < n_attrs; ++a) {
        if (columns_[a].name != data.attrs[a].name || columns_[a].numeric != data.attrs[a].numeric)
            throw std::invalid_argument("encoder schema mismatch at attribute " + data.attrs[a].name);
    }

    const size_t n = data.num_rows();
    index.resize(n * n_attrs);
    value.resize(n * n_attrs);
    for (size_t a = 0; a < n_attrs; ++a) {
        const Column& column = columns_[a];
        const float* col = data.column(static_cast<int>(a));
        std::vector<int32_t> remap;
        if (!column.numeric) {
            const auto& labels = data.attrs[a].values;
            remap.assign(labels.size(), column.offset);
            for (size_t code = 0; code < labels.size(); ++code) {
                const auto it = column.categories.find(labels[code]);
                if (it != column.categories.end()) remap[code] = it->second;
            }
        }

        for (size_t i = 0; i < n; ++i) {
            const size_t k = column_major ? a * n + i : i * n_attrs + a;
            if (column.numeric) {
                index[k] = column.offset;
                value[k] = std::isnan(col[i]) ? 0.0f : static_cast<float>((col[i] - column.mean) / column.scale);
            } else {
                index[k] = remap[static_cast<size_t>(col[i])];
                value[k] = 1.0f;
            }
        }
    }
}

}  // namespace ml
