// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

// How a card is connected, as Linux reports it. No device calls, so tests/test-pcie-link.cpp checks it with a made-up folder.
struct ggml_pcie_link {
    bool   external = false; // below a Thunderbolt or USB4 port
    double gbps     = 0.0;   // GB/s one way of the slowest link up to the processor, 0: not known
};

// "16.0 GT/s PCIe" and 4 lanes -> 7.9
static inline double ggml_pcie_gbps(const double gts, const int lanes) {
    return gts*lanes/8.0*(gts < 8.0 ? 0.8 : 128.0/130.0);
}

// bus: "0000:0a:00.0" in small letters
static inline ggml_pcie_link ggml_pcie_link_read(const std::string & bus, const std::string & root = "/sys/bus/pci/devices") {
    ggml_pcie_link res;
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::canonical(root + "/" + bus, ec);
    if (ec) {
        return res;
    }
    {
        std::ifstream file(dir / "removable");
        std::string   word;
        res.external = (file >> word) && word == "removable";
    }
    // the largest speed and not the current one: an idle card lowers its link
    for (; dir.has_relative_path(); dir = dir.parent_path()) {
        std::ifstream f_speed(dir / "max_link_speed");
        std::ifstream f_width(dir / "max_link_width");
        std::string   word; // a part of a processor can say "Unknown"
        int           lanes = 0;
        if (!(f_speed >> word) || !(f_width >> lanes) || lanes <= 0 || lanes > 32) {
            continue;
        }
        const double gbps = ggml_pcie_gbps(atof(word.c_str()), lanes);
        if (gbps > 0.0) {
            res.gbps = res.gbps == 0.0 ? gbps : std::min(res.gbps, gbps);
        }
    }
    return res;
}
