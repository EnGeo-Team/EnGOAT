"""
Computer resources that a calculation may use: CPU cores and free memory.

On a computer cluster (Slurm, PBS, ...), a job may only use part of a node. os.cpu_count() and the free memory
of the operating system describe the whole node, so a job that relies on them starts too many threads or
processes and is killed by the queueing system when it exceeds its memory ("oom_kill"). Both functions below
therefore also look at the limits of the job itself:

    usable_cpus         the cores this process may run on (CPU affinity, set by Slurm and most other systems),
                        and at most SLURM_CPUS_PER_TASK if it is set
    available_memory    the free physical memory, and at most the memory left below the limit of the control
                        group (cgroup v2 memory.max, cgroup v1 memory.limit_in_bytes), which is how Slurm
                        enforces --mem
"""
import os


def usable_cpus():
    """Number of CPU cores this process may use (at least 1)"""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit():
        cpus = min(cpus, int(slurm))
    return max(1, cpus)


def available_memory():
    """Memory in bytes that this process can still use (None if it cannot be found out)"""
    free = system_memory()
    limit = cgroup_memory()
    if limit is None:
        return free
    if free is None:
        return limit
    return min(free, limit)


def system_memory():
    """Free physical memory of the computer in bytes (None if it cannot be found out)"""
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                           [(name, ctypes.c_ulonglong) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                                    "ullAvailPageFile", "ullTotalVirtual",
                                                                    "ullAvailVirtual", "ullAvailExtendedVirtual")]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.ullAvailPhys)
        try:                                                            #Linux: MemAvailable includes the page cache
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def cgroup_memory():
    """Memory left below the memory limit of this process's control group (Linux), in bytes; None if there is no
    limit or it cannot be read"""
    for folder in cgroup_folders():
        for limit_file, usage_file in (("memory.max", "memory.current"),                         #cgroup v2
                                       ("memory.limit_in_bytes", "memory.usage_in_bytes")):     #cgroup v1
            limit = read_number(os.path.join(folder, limit_file))
            usage = read_number(os.path.join(folder, usage_file))
            if limit is not None and limit < 2 ** 60 and usage is not None:                    #v1 "no limit" is huge
                return max(0, limit - usage)
    return None


def cgroup_folders():
    """The memory control group folders of this process, innermost first (Slurm sets the limit on the job or step)"""
    folders = []
    try:
        with open("/proc/self/cgroup") as f:
            lines = f.read().splitlines()
    except OSError:
        return folders
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        controllers, path = parts[1], parts[2]
        if controllers == "":                                           #cgroup v2
            root = "/sys/fs/cgroup"
        elif "memory" in controllers.split(","):                        #cgroup v1
            root = os.path.join("/sys/fs/cgroup", "memory")
        else:
            continue
        path = path.strip("/")
        while True:                                                     #the group itself, then its parents
            folders.append(os.path.join(root, path) if path else root)
            if not path:
                break
            path = os.path.dirname(path)
    return folders


def read_number(path):
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def peak_memory_reset():
    """Linux: reset the peak memory (VmHWM) of this process, so that peak_memory() measures from now on.
    Returns False if this is not possible."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def peak_memory():
    """Linux: peak resident memory (VmHWM) of this process in bytes since the last peak_memory_reset(); else None"""
    return status_value("VmHWM:")


def current_memory():
    """Linux: resident memory (VmRSS) of this process in bytes; else None"""
    return status_value("VmRSS:")


def status_value(key):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None
