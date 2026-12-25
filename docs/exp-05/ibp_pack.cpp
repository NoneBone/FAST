#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using Words = py::array_t<int32_t, py::array::c_style>;

int64_t pack_rows(const Words& table, const Words& lengths, const Words& ids,
                  Words& payload, Words& row_ends) {
    const auto rows = table.unchecked<2>();
    const auto sizes = lengths.unchecked<1>();
    const auto requests = ids.unchecked<1>();
    auto ends = row_ends.mutable_unchecked<1>();
    if (sizes.size() != rows.shape(0) || ends.size() != requests.size() ||
        payload.ndim() != 1) {
        throw std::invalid_argument("Inconsistent IBP staging buffers");
    }

    int64_t offset = 0;
    int32_t* destination = payload.mutable_data();
    for (py::ssize_t i = 0; i < requests.size(); ++i) {
        const int32_t id = requests(i);
        if (id < 0 || id >= rows.shape(0)) {
            throw std::out_of_range("Feature row ID is outside the IBP table");
        }
        const int32_t words = sizes(id);
        if (words <= 0 || words > rows.shape(1) || words > payload.size() - offset ||
            offset + words > std::numeric_limits<int32_t>::max()) {
            throw std::out_of_range("IBP row exceeds the staging buffer");
        }
        std::memcpy(destination + offset, &rows(id, 0), words * sizeof(int32_t));
        offset += words;
        ends(i) = static_cast<int32_t>(offset);
    }
    return offset;
}

PYBIND11_MODULE(ibp_pack, module) {
    module.def("pack_rows", &pack_rows);
}
