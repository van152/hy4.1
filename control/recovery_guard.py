"""One CLOCK_BOOTTIME budget, one fresh systemd scope, one owner at a time."""
import base64
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from .verify_recovery import (
    DEVICES,
    GIB,
    MIB,
    VRAM,
    counter,
    expect,
    fields,
    require,
    strict_json,
    vector,
)

WINDOWS = dict(zip("GABCDEFH", (120, 230, 330, 455, 580, 695, 840, 900)))
LOCK = Path("/mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py")
SCRIPT = ["bash", "control/recover_oak.sh"]
BOOT = Path("/proc/sys/kernel/random/boot_id")
STAGES = ("L18", "L19", "L21", "L22", "L24")
ORDER = "engine/target/build/l5-order/k1.order"
CACHE = "engine/core/build/cold.hycb"
SAFE = "engine/target/build/safe"
TARGET = "engine/target/build/target"


def now():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False)+"\n", encoding="utf-8")


def digest(path, deadline):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            remaining(deadline)
            h.update(block)
    return h.hexdigest()


def artifacts(stages):
    paths = {ORDER, SAFE, TARGET, "engine/core/build/test-affinity", "engine/core/build/test-loader",
             "engine/target/build/test_kv", "engine/target/build/test_decode", "engine/runtime/build/measure"}
    if "L19" in stages:
        paths.add("engine/vision/build/libhy4_vit.so")
    if "L21" in stages:
        paths.add("engine/target/build/profiles.bin")
    if "L24" in stages:
        paths.add(CACHE)
    return paths


def manifest(raw, oid, stages):
    m = strict_json(raw)
    fields(m, "oid boot_id t0 previous_sha256 temp_limit_mc lock_file lock_sha256 artifacts stages")
    expect(m, oid=oid, stages=stages)
    require(stages == [s for s in STAGES if s in stages] and
            re.fullmatch(r"[0-9a-f]{40}", oid) and
            re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", m["boot_id"]) and
            counter(m["t0"]) > 0 and 0 < counter(m["temp_limit_mc"]) <= 100000 and
            re.fullmatch(r"/[a-zA-Z0-9_./-]+", m["lock_file"]), "bad site manifest")
    require(type(m["artifacts"]) is dict and set(m["artifacts"]) == artifacts(stages),
            "wrong bundle inventory")
    for sha in [m["previous_sha256"], m["lock_sha256"], *m["artifacts"].values()]:
        require(re.fullmatch("[0-9a-f]{64}", sha), "expected SHA-256")
    return m


def text(path):
    return path.read_text(encoding="ascii").strip()


def uint(path):
    s = text(path)
    require(s.isdecimal(), f"invalid telemetry: {path}")
    return int(s)


def pairs(path):
    return dict(line.split() for line in text(path).splitlines())


def scope():
    root = Path("/sys/fs/cgroup")
    require(any(line.split()[3:5] == ["/", str(root)] and " - cgroup2 " in line
                for line in text(Path("/proc/self/mountinfo")).splitlines()), "unknown cgroup mount")
    group, = [s[4:] for s in text(Path("/proc/self/cgroup")).splitlines() if s.startswith("0::/")]
    leaf = (root/group).resolve(strict=True)
    require(leaf != root and leaf.is_relative_to(root) and
            text(leaf/"cpuset.cpus.effective") == "0-8,12-20" and
            uint(leaf/"memory.high") == 56*GIB and uint(leaf/"memory.max") == 57*GIB and
            uint(leaf/"memory.swap.max") == 0 and uint(leaf/"memory.swap.current") == 0,
            "missing dedicated nine-core / 57 GiB / no-swap scope")
    node = leaf.parent
    while node != root:
        for key, limit in (("memory.high", 56*GIB), ("memory.max", 57*GIB)):
            file = node/key
            if text(file) != "max":
                require(uint(file) >= limit, f"tighter ancestor: {file}")
        node = node.parent
    return leaf


def lock_owners(file):
    # No probe acquisition (even in H). Read the specific audited inode and
    # require a matching kernel WRITE lock on the wrapper's ancestor in-lease.
    stat = Path(file).stat()
    inode = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
    return [int(row[4]) for row in map(str.split, text(Path("/proc/locks")).splitlines())
            if len(row) >= 6 and row[5] == inode and row[3] == "WRITE"]


def verified_owner():
    env = os.environ
    require(text(BOOT) == env["boot_id"], "boot changed")
    owner, = lock_owners(env["lock_file"])
    # gpu_lock.py -> timeout -> bash inner -> witness
    pid = os.getppid()
    while pid > 1 and pid != owner:
        status = text(Path(f"/proc/{pid}/status"))
        pid = int(re.search(r"(?m)^PPid:\s+(\d+)$", status)[1])
    require(pid == owner and str(LOCK).encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"),
            "unverified shared lock owner")
    return owner


def witness():
    env = os.environ
    owner = verified_owner()
    stamp = now()
    require(stamp < float(env["latest_entry"]), "late lock; refusing to launch")
    write(Path(env["stamp"]), dict(start=stamp, owner=owner))


def hip_order():
    # Called once by G under the shared lock, never by a host-only check.
    import ctypes as c

    verified_owner()
    hip = c.CDLL("libamdhip64.so")
    count = c.c_int()
    require(hip.hipGetDeviceCount(c.byref(count)) == 0 and count.value == 2, "wrong HIP device count")
    for i, expected in enumerate(DEVICES):
        bdf = c.create_string_buffer(64)
        require(hip.hipDeviceGetPCIBusId(bdf, len(bdf), i) == 0 and
                bdf.value.decode("ascii").lower() == expected, "wrong HIP device order")
    print(" ".join(DEVICES))


def snapshot(site):
    leaf = scope()
    mem = {s[0].rstrip(":"): int(s[1])*1024 for s in map(str.split, text(Path("/proc/meminfo")).splitlines())}
    used, busy, temperatures = [], [], []
    for address, total in zip(DEVICES, VRAM):
        d = Path("/sys/bus/pci/devices")/address
        require(text(d/"vendor") == "0x1002" and uint(d/"mem_info_vram_total") == total,
                f"wrong device or capacity: {address}")
        used.append(uint(d/"mem_info_vram_used"))
        busy.append(uint(d/"gpu_busy_percent"))
        sensors = list(d.glob("hwmon/hwmon*/temp*_input"))
        require(sensors, f"missing hwmon: {address}")
        for sensor in sensors:
            value = uint(sensor)
            crit = sensor.with_name(sensor.name.replace("_input", "_crit"))
            alarm = sensor.with_name(sensor.name.replace("_input", "_crit_alarm"))
            require(0 < value < site["temp_limit_mc"] and (not crit.exists() or value < uint(crit))
                    and (not alarm.exists() or not uint(alarm)), f"thermal guard: {sensor}")
            temperatures.append(value)
    counts = pairs(leaf/"memory.events")
    return dict(boot=text(BOOT), total=mem["MemTotal"], available=mem["MemAvailable"],
                used=used, busy=busy, temperature_mc=max(temperatures), aio=uint(Path("/proc/sys/fs/aio-nr")),
                owners=lock_owners(site["lock_file"]), peak=uint(leaf/"memory.peak"),
                anon=int(pairs(leaf/"memory.stat")["anon"]),
                events=sum(int(counts[k]) for k in ("high", "max", "oom", "oom_kill")),
                descendants=int(pairs(leaf/"cgroup.stat")["nr_descendants"]),
                processes=sorted(map(int, text(leaf/"cgroup.procs").split())),
                threads=sorted(map(int, text(leaf/"cgroup.threads").split())))


def drained(sample, base, site):
    fields(sample, "boot total available used busy temperature_mc aio owners peak anon events "
           "descendants processes threads")
    expect(sample, boot=site["boot_id"], total=base["total"], aio=base["aio"], owners=[],
           processes=[os.getpid()], threads=[os.getpid()], descendants=0, events=0)
    require(57*GIB <= counter(sample["total"]) <= 60*GIB and
            55*GIB <= counter(sample["available"]) <= sample["total"] and
            sample["available"] >= base["available"]-GIB and
            0 < counter(sample["anon"]) <= base["anon"]+128*MIB and
            sample["anon"] <= counter(sample["peak"]) <= 57*GIB, "RAM not drained")
    require(0 < counter(sample["temperature_mc"]) < site["temp_limit_mc"] and
            max(vector(sample["busy"], 2)) <= 30 and
            all(x < 3072*MIB and x <= y+256*MIB
                for x, y in zip(vector(sample["used"], 2), vector(base["used"], 2))),
            "GPU not drained")


def remaining(deadline, reserve=0):
    left = deadline-now()
    require(left > reserve, f"deadline exceeded or insufficient time ({left:.3f}s)")
    return left


def schedule(site, action):
    """Failure goes straight to emergency H, never to the next launch window."""
    t0 = site["t0"]
    require(0 <= now()-t0 < WINDOWS["G"], "stale or future T0")
    start = t0
    normal = False
    try:
        for phase, end in WINDOWS.items():
            if phase == "H":
                break
            time.sleep(max(0, start-now()))
            deadline = t0+end
            remaining(deadline)
            action(phase, deadline)
            remaining(deadline)
            start = deadline
        time.sleep(max(0, start-now()))
        normal = True
    finally:
        # Never trade a failed stage for a successful cleanup verdict.
        action("H", t0+900 if normal else min(now()+60, t0+900))
    remaining(t0+900)


class Guard:
    def __init__(self, site, root):
        self.site, self.root = site, root
        self.base = None
        self.deadline = site["t0"]+WINDOWS["G"]

    def bundle(self):
        require(text(BOOT) == self.site["boot_id"], "wrong boot")
        scope()
        for args, expected in ((["rev-parse", "HEAD"], self.site["oid"]),
                               (["status", "--porcelain", "--untracked-files=all"], "")):
            result = subprocess.run(["git", *args], check=True, stdout=subprocess.PIPE,
                                    timeout=min(5, remaining(self.deadline)), text=True)
            require(result.stdout.strip() == expected, "changed or dirty remote checkout")
        for name, sha in self.site["artifacts"].items():
            path = Path(name)
            if name == CACHE:
                require(path.stat().st_size == 20992*2379776, "wrong HYCB cache length")
            require(path.resolve().is_relative_to(Path.cwd()) and path.is_file()
                    and path.stat().st_size and digest(path, self.deadline) == sha, f"wrong artifact: {name}")
        require(digest(LOCK, self.deadline) == self.site["lock_sha256"], "wrong gpu_lock.py")
        remaining(self.deadline)

    def call(self, tag, command, *, env=None, append=False, limit=None):
        timeout = remaining(self.deadline)
        if limit is not None:
            timeout = min(timeout, limit)
        with (self.root/(tag+".jsonl")).open("ab" if append else "xb") as out, \
                (self.root/(tag+".stderr")).open("ab" if append else "xb") as err:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                    start_new_session=True, env=dict(os.environ, **(env or {})))
            try:
                if env and "latest_entry" in env:
                    try:
                        proc.wait(timeout=remaining(float(env["latest_entry"])))
                    except subprocess.TimeoutExpired:
                        require(Path(env["stamp"]).is_file(), "GPU lock wait expired")
                        timeout = min(30, remaining(self.deadline))
                status = proc.wait(timeout=timeout)
            except BaseException:
                # Only our session. Never kill an existing GPU owner or delete
                # its lock. A surviving child keeps the recovery latch closed.
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=2)
                raise
        require(status == 0, f"{tag} exit {status}; see {self.root}")
        remaining(self.deadline)

    def sample(self, tag):
        data = snapshot(self.site)
        write(self.root/tag, data)
        drained(data, self.base or data, self.site)
        if self.base is None:
            self.base = data

    def release(self, tag):
        # Run both fences even on a bad RAS read, verifier error, 75 or 124.
        try:
            self.call(tag+".ras", [*SCRIPT, "ras", tag+".after"], limit=5)
        finally:
            self.sample(tag+".release")
        remaining(self.deadline)

    def gpu(self, tag, command, env):
        self.sample(tag+".before")
        remaining(self.deadline, 40)  # <=5 wait + 30 in lock + cleanup
        stamp = self.root/(tag+".lock")
        begin = now()
        try:
            self.call(tag, [*SCRIPT, "locked", *command], limit=35,
                      env=dict(env, stamp=str(stamp), latest_entry=str(begin+5),
                               boot_id=self.site["boot_id"], lock_file=self.site["lock_file"]))
            lease = strict_json(text(stamp))
            fields(lease, "start owner")
            require(type(lease["start"]) in (int, float) and 0 <= lease["start"]-begin <= 5 and 0 < now()-lease["start"] <= 30 and
                    counter(lease["owner"]) > 1, "invalid lock timing")
        finally:
            self.release(tag)
        return self.root/(tag+".jsonl")


def pin_t0(folder, site):
    # A new run id or edited manifest never grants more time on the same boot.
    path = folder / (site["boot_id"]+".t0")
    try:
        with path.open("x") as file:
            file.write(str(site["t0"])+"\n")
    except FileExistsError:
        require(uint(path) == site["t0"], "T0 reset on the same boot")


def interrupted(signum, frame):
    raise InterruptedError(f"supervisor interrupted: signal {signum}")


def run(oid, requested, encoded):
    from .recovery_suite import Suite

    site = manifest(base64.b64decode(encoded, validate=True).decode("utf-8-sig"),
                    oid, [] if requested == "none" else requested.split(","))
    root = Path(os.environ["run"])
    guard = Guard(site, root)
    suite = Suite(guard)
    latch = root.parent/"NEEDS-REVIEW"
    with latch.open("x") as file:
        file.write(str(root)+"\n")
    write(root/"manifest.json", site)
    require(text(BOOT) == site["boot_id"], "wrong boot")
    pin_t0(root.parent, site)
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupted)
    schedule(site, suite.phase)
    # Completion is not a promotion. No Git network operation inside T0+900.
    time.sleep(max(0, site["t0"]+900-now()))
    require(text(latch) == str(root), "recovery latch changed")
    latch.unlink()
    print(f"RECOVERY-PASS {oid} {root.name} GABCDEFH", flush=True)


def main(args):
    if args == ["locked"]:
        witness()
    elif args == ["devices"]:
        hip_order()
    elif len(args) == 4 and args[0] == "suite":
        run(*args[1:])
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
