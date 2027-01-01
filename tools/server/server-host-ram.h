// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>

// Keeps the prompt cache and the context checkpoints from taking the last RAM of the host. Their size limits (--cache-ram,
// --ctx-checkpoints) are set at launch and know nothing about programs that start later.
//
// LLAMA_SERVER_RAM_GUARD=0 turns the check off. It matters most with a ROCm device: when Linux takes back pages of a registered model file, the driver stops
// the GPU until they are back. ROCm on Windows was measured with a GPU that shares the RAM, not with a separate card.
// LLAMA_SERVER_RAM_MARGIN_MIB sets the margin (default: 1.5 GiB, at most 1/8 of the RAM)

// bytes that the system can still give, -1 if unknown or without a limit worth a check
// Linux:   MemAvailable or the room in the memory cgroup, less the file pages that a GPU driver has locked (both count them as available)
// Windows: available RAM plus the file pages of this process that Windows can take back (server_host_ram_missing also keeps 256 MiB of commit charge)
// macOS:   0 while the kernel reports critical memory pressure (free memory says little there, the system compresses and swaps)
//          LLAMA_SERVER_RAM_GUARD_MAC=1: from the warning on, which comes before it. 2: also what macOS can give without compressing or swapping
//          (free pages, pages of files, purgeable ones). 0 is the default
int64_t server_host_ram_room();

// the rule for macOS. guard: LLAMA_SERVER_RAM_GUARD_MAC, level: 1 normal, 2 warning, 4 critical, ready: bytes that need no compressing, -1 if unknown
int64_t server_host_ram_room_mac(int guard, int level, int64_t ready);

// bytes missing to hold `need` more and keep the margin free, 0 if there is room, if the room is unknown or if the check is off
// margin_max: a smaller margin than the default for what a chat cannot do without, -1 = the default
int64_t server_host_ram_missing(size_t need, int64_t margin_max = -1);

// the margin for the last checkpoints of a chat, see make_checkpoint_room() in server-context.cpp
static constexpr int64_t SERVER_HOST_RAM_MARGIN_CHAT = INT64_C(512)*1024*1024;

// Windows: the free space that a chat saved to the prompt cache leaves on the drives with a page file that Windows makes larger by itself.
// LLAMA_SERVER_PAGEFILE_DRIVES="C:\=20480;D:\=10240": each drive and the MiB to leave free on it. Without the variable (the default) no drive is looked at.
// LLAMA_SERVER_PAGEFILE_AHEAD_MIB: how much commit is still left when Windows makes a page file larger (default: a tenth of the limit, at least 1 GiB).
// LLAMA_SERVER_RAM_GUARD=0 turns this off too, a ROCm device does not

// bytes missing to save `need` more without a page file that takes the drives below that, at most `need`. 0 if there is room or no check
int64_t server_host_drive_missing(size_t need);

// "C:\=20480;D:\=10240" -> bytes that the drives can still give in all, a drive that cannot be read gives nothing. -1: not in this form
int64_t server_host_drive_room(const char * drives);

// for tests: what server_host_drive_missing() reads, bytes and -1 if unknown
extern int64_t (*server_host_commit_left_fn)();
extern int64_t (*server_host_drive_room_fn)(const char * drives);

// for tests: what server_host_ram_missing() reads, and its margin in bytes (negative: the default)
extern int64_t (*server_host_ram_room_fn)();
extern int64_t server_host_ram_margin;
