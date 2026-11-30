// The machine's memory, for celv2enc's --memory-limit.
#pragma once
#include <cstdint>

// The installed RAM in bytes (GlobalMemoryStatusEx), or CELV2_TEST_TOTAL_RAM_MB's when set (tests).
uint64_t installed_memory_bytes();
// The available physical RAM in bytes now (GlobalMemoryStatusEx's ullAvailPhys), or CELV2_TEST_FREE_RAM_MB's when set
// (tests: a fixed value, which callers reduce by what they committed since).
uint64_t available_memory_bytes();
bool test_free_memory();  // CELV2_TEST_FREE_RAM_MB is set

// This process, and tools it starts, below normal priority (--priority below).
void lower_process_priority();
