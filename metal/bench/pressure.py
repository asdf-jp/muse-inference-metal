"""Small macOS measurement and stop policy for serial benchmark workers."""
import ctypes as ct
import re
import subprocess

system = ct.CDLL(None)
GiB = 2**30


class Swap(ct.Structure):
    _fields_ = [("total", ct.c_uint64), ("avail", ct.c_uint64), ("used", ct.c_uint64),
                ("page", ct.c_uint32), ("encrypted", ct.c_int32)]


class RUsage(ct.Structure):
    # proc_pid_rusage(RUSAGE_INFO_V2) prefix from <sys/resource.h>.
    _fields_ = [("uuid", ct.c_uint8 * 16), ("start", ct.c_uint64 * 6),
                ("resident_size", ct.c_uint64), ("phys_footprint", ct.c_uint64),
                ("tail", ct.c_uint64 * 32)]


def sysval(name, kind=ct.c_int):
    x = kind()
    size = ct.c_size_t(ct.sizeof(x))
    if system.sysctlbyname(name, ct.byref(x), ct.byref(size), None, 0):
        raise OSError(name)
    return x


def pressure():
    return (sysval(b"kern.memorystatus_vm_pressure_level").value,
            sysval(b"vm.swapusage", Swap).used / 2**20)


def process_memory(pids):
    phy = rss = 0
    for pid in pids:
        r = RUsage()
        if system.proc_pid_rusage(pid, 2, ct.byref(r)):
            raise RuntimeError(f"No footprint for pid {pid}")
        phy += r.phys_footprint
        rss += r.resident_size
    return phy / GiB, rss / GiB


def vm():
    text = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    pagesize = int(re.search(r"page size of (\d+)", text)[1])
    stats = {s.split(":")[0]: int(s.split(":")[1].strip().strip("."))
             for s in text.splitlines()[1:] if ":" in s}
    return [stats[k] * pagesize / GiB for k in
            ("Pages free", "File-backed pages", "Pages occupied by compressor")] + [
                stats["Swapouts"] * pagesize / 2**20]


def budget(initial, level, long_stock, estimate, disk):
    capacity = initial[0] + initial[1]  # reserve indicator, not guaranteed reclaimable
    limit = min(140 if long_stock else 132, capacity - 28)
    if level != 1 or disk < 10 or limit < estimate:
        raise RuntimeError(f"Cannot reserve {estimate} GiB: capacity={capacity:.2f}, "
                           f"pressure={level}, disk={disk:.2f}")
    return limit


def exceeded(initial, sample, level, used, limit, disk, swap_delta):
    return (level != 1 or disk < 10 or used > limit or sample[0] + sample[1] < 28
            or swap_delta > 32 or sample[3] - initial[3] > 32 or sample[2] - initial[2] > 6)

