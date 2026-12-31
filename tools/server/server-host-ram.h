// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>

// Keeps the prompt cache and the context checkpoints from taking the last RAM of the host. Their size limits (--cache-ram,
// --ctx-checkpoints) are set at launch and know nothing about programs that start later.
//
// LLAMA_SERVER_RAM_GUARD=0 turns the check off. With a ROCm device it is on only on Linux: when the kernel takes back pages of a registered model file, the
// driver stops the GPU until they are back. Not measured with ROCm on Windows, LLAMA_SERVER_RAM_GUARD=1 turns it on there.
// LLAMA_SERVER_RAM_MARGIN_MIB sets the margin (default: 1.5 GiB, at most 1/8 of the RAM)

// bytes that the system can still give, -1 if unknown or without a limit worth a check
// Linux:   MemAvailable or the room in the memory cgroup, less the file pages that a GPU driver has locked (both count them as available)
// Windows: available RAM plus the file pages of this process that Windows can take back (server_host_ram_missing also keeps 256 MiB of commit charge)
// macOS:   0 while the kernel reports critical memory pressure (free memory says little there, the system compresses and swaps)
int64_t server_host_ram_room();

// bytes missing to hold `need` more and keep the margin free, 0 if there is room, if the room is unknown or if the check is off
// margin_max: a smaller margin than the default for what a chat cannot do without, -1 = the default
int64_t server_host_ram_missing(size_t need, int64_t margin_max = -1);

// the margin for the last checkpoints of a chat, see make_checkpoint_room() in server-context.cpp
static constexpr int64_t SERVER_HOST_RAM_MARGIN_CHAT = INT64_C(512)*1024*1024;

// for tests: what server_host_ram_missing() reads, and its margin in bytes (negative: the default)
extern int64_t (*server_host_ram_room_fn)();
extern int64_t server_host_ram_margin;
