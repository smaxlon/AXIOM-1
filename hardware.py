"""Windows system and process measurements for the CPU trainer."""

import ctypes as c
from ctypes import wintypes as w
import os
import sys
import time


class MemoryStatus(c.Structure):
    _fields_ = [
        ("length", w.DWORD), ("load", w.DWORD),
        *((name, c.c_ulonglong) for name in (
            "physical", "available", "page", "page_available", "virtual",
            "virtual_available", "virtual_extended",
        )),
    ]


class ProcessMemory(c.Structure):
    _fields_ = [
        ("length", w.DWORD), ("faults", w.DWORD),
        *((name, c.c_size_t) for name in (
            "peak_working_set", "working_set", "peak_paged", "paged",
            "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
        )),
    ]


def filetime_ticks(value: w.FILETIME) -> int:
    return (value.dwHighDateTime << 32) + value.dwLowDateTime


class HardwareSampler:
    def __init__(self):
        self.cores = os.cpu_count() or 1
        self.kernel = c.WinDLL("kernel32") if sys.platform == "win32" else None
        if self.kernel:
            self.kernel.GetCurrentProcess.restype = w.HANDLE
            self.kernel.K32GetProcessMemoryInfo.argtypes = [
                w.HANDLE, c.POINTER(ProcessMemory), w.DWORD,
            ]
        self.previous_system = self.system_ticks()
        self.previous_process = (time.perf_counter(), time.process_time())

    def system_ticks(self) -> tuple[int, int] | None:
        if self.kernel:
            idle, kernel, user = w.FILETIME(), w.FILETIME(), w.FILETIME()
            if self.kernel.GetSystemTimes(c.byref(idle), c.byref(kernel), c.byref(user)):
                return filetime_ticks(idle), filetime_ticks(kernel) + filetime_ticks(user)
        return None

    def sample(self) -> dict:
        wall, cpu = time.perf_counter(), time.process_time()
        prev_wall, prev_cpu = self.previous_process
        self.previous_process = wall, cpu
        process_cpu = 100 * (cpu - prev_cpu) / ((wall - prev_wall) * self.cores)
        current = self.system_ticks()
        system_cpu = None
        if current and self.previous_system:
            idle = current[0] - self.previous_system[0]
            total = current[1] - self.previous_system[1]
            if total:
                system_cpu = 100 * (total - idle) / total
        self.previous_system = current
        memory = MemoryStatus(length=c.sizeof(MemoryStatus))
        process = ProcessMemory(length=c.sizeof(ProcessMemory))
        system_memory = None
        process_memory = None
        if self.kernel:
            if self.kernel.GlobalMemoryStatusEx(c.byref(memory)):
                system_memory = memory.physical - memory.available
            if self.kernel.K32GetProcessMemoryInfo(
                self.kernel.GetCurrentProcess(), c.byref(process), process.length
            ):
                process_memory = process.working_set
        return {
            "system_cpu": system_cpu, "process_cpu": process_cpu,
            "system_ram_gib": system_memory / 2**30 if system_memory is not None else None,
            "process_ram_mib": process_memory / 2**20 if process_memory is not None else None,
        }
