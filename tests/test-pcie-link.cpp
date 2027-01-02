// SPDX-License-Identifier: AGPL-3.0-only
// The link of a card as Linux reports it, read from made-up folders.

#ifdef __linux__

#include "../ggml/src/ggml-cuda/pcie-link.h"

#include <cmath>
#include <cstdio>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;

struct node {
    const char * name;
    const char * speed; // nullptr: no link files
    const char * width;
    const char * removable;
};

static int n_bad = 0;

static void check(const fs::path & base, const char * what, const std::vector<node> & path, const bool external, const double gbps) {
    const fs::path root = base / what;
    fs::path dir = root / "devices" / "pci0000:00";
    for (const node & n : path) {
        dir /= n.name;
        fs::create_directories(dir);
        if (n.speed != nullptr) {
            std::ofstream(dir / "max_link_speed") << n.speed << "\n";
            std::ofstream(dir / "max_link_width") << n.width << "\n";
            std::ofstream(dir / "current_link_speed") << "2.5 GT/s PCIe\n"; // idle
            std::ofstream(dir / "current_link_width") << "1\n";
        }
        if (n.removable != nullptr) {
            std::ofstream(dir / "removable") << n.removable << "\n";
        }
    }
    fs::create_directories(root / "bus");
    fs::create_directory_symlink(dir, root / "bus" / path.back().name);
    const ggml_pcie_link link = ggml_pcie_link_read(path.back().name, (root / "bus").string());
    const bool ok = link.external == external && std::fabs(link.gbps - gbps) < 0.05;
    printf("%-44s external %d, %.2f GB/s: %s\n", what, link.external, link.gbps, ok ? "OK" : "FAIL");
    n_bad += !ok;
}

int main() {
    const fs::path base = fs::temp_directory_path() / ("test-pcie-link-" + std::to_string(getpid()));
    fs::remove_all(base);
    // the R9700 of the measurement: the card's own bridge says 32 GT/s, the slot has 16
    check(base, "PCIe 4.0 x16", { { "0000:00:03.1", "16.0 GT/s PCIe", "16", nullptr }, { "0000:08:00.0", "32.0 GT/s PCIe", "16", nullptr },
            { "0000:09:00.0", "32.0 GT/s PCIe", "16", nullptr }, { "0000:0a:00.0", "32.0 GT/s PCIe", "16", nullptr } }, false, 31.51);
    check(base, "slot with PCIe 3.0 x4", { { "0000:00:1c.0", "8.0 GT/s PCIe", "4", nullptr }, { "0000:03:00.0", "16.0 GT/s PCIe", "16", nullptr } }, false, 3.94);
    check(base, "slot with PCIe 4.0 x4", { { "0000:00:1c.0", "16.0 GT/s PCIe", "4", nullptr }, { "0000:03:00.0", "16.0 GT/s PCIe", "16", nullptr } }, false, 7.88);
    check(base, "slot with PCIe 2.0 x1", { { "0000:00:1c.0", "5.0 GT/s PCIe", "1", "fixed" }, { "0000:03:00.0", "16.0 GT/s PCIe", "16", "fixed" } }, false, 0.50);
    check(base, "Thunderbolt", { { "0000:00:07.0", "2.5 GT/s PCIe", "4", "fixed" }, { "0000:04:00.0", "32.0 GT/s PCIe", "16", "removable" } }, true, 1.00);
    check(base, "a port without a known speed", { { "0000:00:01.0", "Unknown", "255", nullptr }, { "0000:01:00.0", "16.0 GT/s PCIe", "8", nullptr } }, false, 15.75);
    check(base, "no link files", { { "0000:00:08.1", nullptr, nullptr, nullptr } }, false, 0.0);
    const ggml_pcie_link none = ggml_pcie_link_read("0000:ff:00.0", (base / "bus").string());
    n_bad += none.external || none.gbps != 0.0;
    fs::remove_all(base);
    printf("%d failed\n", n_bad);
    return n_bad == 0 ? 0 : 1;
}

#else

#include <cstdio>

int main() {
    printf("Linux only, skipped\n");
    return 0;
}

#endif
