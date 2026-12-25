"""No host telemetry, clocks, locks, candidate binaries, Git or SSH needed."""
import asyncio
import base64
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from . import recovery_guard as guard
from . import recovery_service as service
from .recovery_suite import Suite
from .test_recovery import exercise, paired
from .verify_recovery import GIB, MIB, require


def fake_site(oid):
    return dict(boot_id="a"*8+"-aaaa-aaaa-aaaa-"+"a"*12, temp_limit_mc=85000, t0=100,
                lock_file="/site/gpu.lock", stages=[], oid=oid, previous_sha256="a"*64,
                lock_sha256="c"*64, artifacts=dict.fromkeys(guard.artifacts([]), "e"*64))


def shell():
    bash = os.getenv("HY4_TEST_BASH")
    if not bash:
        bash = Path(shutil.which("git")).parents[1]/"bin/bash.exe" if os.name == "nt" else "bash"
    return bash, Path(__file__).with_name("recover_oak.sh").read_text(encoding="utf-8")


def offline_start(case, command):
    """PS mock transport: run real start, supervisor dispatch and E verdict without Oak."""
    script, *args = shlex.split(command)
    require(script == "control/recover_oak.sh" and args[0] == "start", "wrong recovery entry")
    bash, source = shell()
    mocks = r"""
PWD=/mnt/z/aiproject/hy4-infra/wt/L25-recovery-hardening-and-gate
oid=$2
mountpoint() { [[ $2 == /mnt/z ]]; }
git() { if [[ $1 == rev-parse ]]; then echo "$oid"; else [[ $1 == status ]]; fi; }
mkdir() { :; }
exec() { printf '%s\n' "$@"; }
"""
    result = subprocess.run([bash, "-s", "--", *args], input=mocks+source, text=True,
                            capture_output=True, check=True, timeout=10)
    launch = result.stdout.splitlines()
    require(launch[0] == "systemd-run" and launch[-8:-4] == [args[3], "-B", "-m", "control.recovery_guard"]
            and launch[-4:] == ["suite", args[1], args[4], args[5]]
            and f"run=/mnt/z/aiproject/hy4-infra/wt/L25-recovery-hardening-and-gate/build/recovery/{args[2]}"
            in launch, "wrong supervisor launch")
    cases = {"w16-split": ("hit", "matched"), "w16-miss": ("main", "hit", "matched", "main"),
             "w16-ok": ("main", "hit", "miss", "main")}[case]
    real_phase = Suite.phase

    def phase(suite, name, deadline):
        if name == "A":
            suite.target("post1")
        elif name in ("E", "H"):
            real_phase(suite, name, deadline)

    def gpu(tag, cmd, env):
        path = root/(tag+".jsonl")
        if tag == "beam":
            path.write_text("".join(f"LC control exact ctx={n} B={b} logits=845824 ids+confidence=7\n"
                                    for n in (64, 2048) for b in (2, 4)), encoding="utf-8")
        else:
            require(cmd[:4] == [guard.TARGET, "model", "check8", "17"], "wrong target mode")
            beam, swap = int(env["HY4_LC_BEAM"]), int(env["HY4_LC_LEAF_SWAP"])
            require((beam, swap) == {"post1": (1, 0), "post2": (2, 0), "post4": (4, 0),
                                     "swap": (2, 1)}[tag], "wrong beam/swap settings")
            events = paired(beam=beam, swap=swap, cases=cases if swap else ["main"]*len(cases))
            path.write_text("".join(json.dumps(e)+"\n" for e in events), encoding="utf-8")
        return path

    with tempfile.TemporaryDirectory(dir="build") as folder:
        root = Path(folder)/args[2]
        root.mkdir()
        boot = root/"boot"
        boot.write_text(fake_site(args[1])["boot_id"], encoding="ascii")
        latch = root.parent/"NEEDS-REVIEW"
        with (patch.dict(os.environ, run=str(root), MODEL="model"), patch.object(guard, "BOOT", boot),
              patch.object(guard.signal, "signal"), patch.object(guard.signal, "SIGHUP", 1, create=True),
              patch.object(guard, "now", return_value=100), patch.object(guard.time, "sleep"),
              patch("control.recovery_suite.now", return_value=100), patch.object(Suite, "phase", phase),
              patch.object(guard.Guard, "gpu", side_effect=gpu), patch.object(guard.Guard, "bundle"),
              patch.object(guard.Guard, "sample"), patch.object(guard.Guard, "release") as release):
            try:
                guard.main(launch[-4:])
            except ValueError as exc:
                release.assert_called_once_with("H")
                require(latch.exists() and not (root/"swap.metrics").exists(), "failure not latched")
                print(exc)
                raise SystemExit(1) from exc
            release.assert_called_once_with("H")
            stats = json.loads((root/"swap.metrics").read_text(encoding="utf-8"))
            require(not latch.exists() and stats["eligible_misses"] == stats["hits"] == 1,
                    "missing positive coverage")


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        site = fake_site("b"*40)
        self.g = guard.Guard(site, self.root)
        self.site = site
        self.base = dict(boot=site["boot_id"], total=60*GIB, available=57*GIB, used=[60*MIB, 850*MIB],
                         busy=[0, 0], temperature_mc=43000, aio=0, owners=[], peak=55*GIB, anon=28*MIB,
                         events=0, descendants=0, processes=[os.getpid()], threads=[os.getpid()])
        self.clock = 100
        for name, fake in [("now", lambda: self.clock), ("time.sleep", self.tick)]:
            mock = patch("control.recovery_guard."+name, fake)
            mock.start()
            self.addCleanup(mock.stop)

    def tick(self, seconds):
        self.clock += seconds

    def test_manifest(self):
        def verify(**changes):
            guard.manifest(json.dumps(dict(self.site, **changes)), self.site["oid"], [])
        verify()
        for change in [dict(stages=["L19"]), dict(t0=False), dict(oid="0"*40), dict(lock_sha256=""),
                       dict(artifacts={}), dict(boot_id="boot"), dict(temp_limit_mc=100001)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(**change)
        with self.assertRaises(ValueError):
            guard.manifest(json.dumps(self.site), self.site["oid"], ["L22"])

    def test_t0_persists_across_run_ids(self):
        guard.pin_t0(self.root, self.site)
        guard.pin_t0(self.root, self.site)
        with self.assertRaisesRegex(ValueError, "reset"):
            guard.pin_t0(self.root, dict(self.site, t0=self.site["t0"]+1))

    def test_no_borrow_or_reset(self):
        seen = []

        def phase(name, deadline):
            seen.append((name, self.clock-100, deadline-100))
            self.tick(deadline-self.clock if name == late else 1)

        late = None
        guard.schedule(self.site, phase)
        self.assertEqual(seen, list(zip("GABCDEFH", [0, 120, 230, 330, 455, 580, 695, 840],
                                        [120, 230, 330, 455, 580, 695, 840, 900])))
        for i, late in enumerate("GABCDEFH"):
            self.clock = 100
            seen.clear()
            with self.subTest(late=late), self.assertRaisesRegex(ValueError, "deadline"):
                guard.schedule(self.site, phase)
            self.assertEqual("".join(x[0] for x in seen), "GABCDEF"[:i+1]+"H")
        for self.clock in (99, 220, 1000):
            with self.assertRaisesRegex(ValueError, "T0"):
                guard.schedule(self.site, phase)

    def test_emergency_cleanup(self):
        seen = []

        def phase(name, deadline):
            seen.append(name)
            if name == "A":
                raise RuntimeError("verifier failed")

        with self.assertRaisesRegex(RuntimeError, "verifier failed"):
            guard.schedule(self.site, phase)
        self.assertEqual(seen, ["G", "A", "H"])

    def test_receipt_requires_h_and_latch(self):
        boot = self.root/"boot"
        boot.write_text(self.site["boot_id"])
        payload = base64.b64encode(json.dumps(self.site).encode())
        for fail in ("A", "H", ""):
            self.clock = 100
            root = self.root/(fail or "ok")/"run-id"
            root.mkdir(parents=True)
            output = StringIO()
            latch = root.parent/"NEEDS-REVIEW"

            def phase(name, deadline, fail=fail):
                if name == fail:
                    raise ValueError("probe failure")

            with patch.object(guard, "BOOT", boot), patch.dict(os.environ, run=str(root), MODEL="model"), \
                    patch.object(guard.signal, "signal"), patch.object(guard.signal, "SIGHUP", 1, create=True), \
                    patch("control.recovery_suite.Suite.phase", side_effect=phase) as probe, redirect_stdout(output):
                args = (self.site["oid"], "none", payload)
                if fail:
                    with self.assertRaisesRegex(ValueError, "probe failure"):
                        guard.run(*args)
                    self.assertTrue(latch.exists())
                    self.assertEqual(output.getvalue(), "")
                    with self.assertRaises(FileExistsError):
                        guard.run(*args)
                else:
                    guard.run(*args)
                    self.assertFalse(latch.exists())
                    self.assertEqual(self.clock, self.site["t0"]+900)
                    self.assertEqual(output.getvalue(), f"RECOVERY-PASS {self.site['oid']} run-id GABCDEFH\n")
                self.assertEqual(probe.call_args.args[0], "H")

    def test_incomplete_drain(self):
        def validate(**changes):
            guard.drained(dict(self.base, **changes), self.base, self.site)

        validate(used=[316*MIB, 1106*MIB], busy=[30, 30], available=56*GIB)
        for bad in [dict(used=[317*MIB, 850*MIB]), dict(used=[0, 3072*MIB]), dict(used=[0]),
                    dict(used=[60*MIB, 1107*MIB]), dict(busy=[0, 31]), dict(busy=[True, 1]),
                    dict(available=56*GIB-1), dict(available=61*GIB), dict(anon=157*MIB),
                    dict(temperature_mc=85000), dict(peak=57*GIB+1), dict(boot="other"),
                    dict(owners=[42]), dict(aio=1), dict(events=1), dict(descendants=1),
                    dict(threads=[os.getpid(), 42]), dict(processes=[])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(**bad)
        for field in self.base:
            with self.subTest(field=field), self.assertRaises(ValueError):
                guard.drained({k: v for k, v in self.base.items() if k != field}, self.base, self.site)

    def test_launcher_deadline_and_finally(self):
        for tag in ("ok", "busy", "timeout", "missing", "late", "overrun", "ras", "leak"):
            self.clock = 100
            calls = []

            def launch(name, cmd, calls=calls, tag=tag, **kwargs):
                calls.append(name)
                if cmd[2] == "ras":
                    if tag == "ras":
                        raise ValueError("kernel")
                    return
                self.assertEqual(cmd[2:], ["locked", "target"])
                if tag in ("busy", "timeout"):
                    raise ValueError(tag)
                if tag != "missing":
                    guard.write(Path(kwargs["env"]["stamp"]), dict(start=106 if tag == "late" else 101, owner=42))
                self.tick(32 if tag == "overrun" else 8)

            after = dict(self.base, owners=[42]) if tag == "leak" else self.base
            with patch.object(self.g, "call", launch), patch.object(guard, "snapshot", side_effect=[self.base, after]):
                if tag == "ok":
                    self.g.gpu(tag, ["target"], {})
                else:
                    with self.subTest(tag=tag), self.assertRaises((ValueError, FileNotFoundError)):
                        self.g.gpu(tag, ["target"], {})
            self.assertEqual(calls, [tag, tag+".ras"])
            self.assertTrue((self.root/(tag+".release")).exists())
        self.clock = self.g.deadline-39
        with patch.object(guard, "snapshot", return_value=self.base), patch.object(self.g, "call") as launch:
            with self.assertRaisesRegex(ValueError, "insufficient time"):
                self.g.gpu("short", ["target"], {})
            launch.assert_not_called()

    def test_lock_wait_timeout_reaps_launcher(self):
        with patch.object(guard.subprocess, "Popen") as start, patch.object(guard.os, "killpg", create=True) as stop:
            proc = start.return_value
            proc.poll.return_value = None
            proc.wait.side_effect = [subprocess.TimeoutExpired("locked", 5), 1]
            with self.assertRaisesRegex(ValueError, "lock wait expired"):
                self.g.call("locked", ["locked"], env={"latest_entry": "105", "stamp": str(self.root/"missing")})
            self.assertEqual(proc.wait.call_args_list[0].kwargs["timeout"], 5)
            stop.assert_called_once_with(proc.pid, guard.signal.SIGTERM)
            self.assertEqual(proc.wait.call_args_list[1].kwargs["timeout"], 2)

    def test_shell_boundary(self):
        bash, source = shell()
        subprocess.run([bash, "-n"], input=source.encode(), check=True, timeout=10)
        # Intercept only the platform edges. Both idle guards are mandatory.
        mocks = r"""
source() { [[ $1 == engine/core/gpu_idle.sh ]]; }
idle() { echo idle; return "$idle_status"; }
exec() { echo exec "$@"; }
fakepy() { echo witness "$@"; }
py=fakepy
"""
        for stage, launch in [("locked", ("exec python3 /mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py "
                               "--owner L25-recovery-hardening-and-gate -- timeout 30s bash "
                               "control/recover_oak.sh inner target check8")),
                              ("inner", ("witness -B -m control.recovery_guard locked\n"
                               "exec engine/target/build/safe target check8"))]:
            for rc in (0, 1):
                program = f"idle_status={rc}\n"+mocks+source
                p = subprocess.run([bash, "-s", "--", stage, "target", "check8"], input=program,
                                   capture_output=True, text=True, check=False, timeout=10)
                self.assertEqual(p.returncode, 75 if rc else 0, p.stderr)
                self.assertEqual(p.stdout.strip(), "idle" if rc else "idle\n"+launch)

    @patch.dict(os.environ, MODEL="model")
    def test_coalesced_engram(self):
        suite = Suite(self.g)
        events = exercise()
        events.insert(1, dict(events[1], mode="prefill", tokens=5, top1=[0]*5, calls_us=[1]))
        suite.replay = events[3]["top1"]
        for e in events[1:4]:
            n = len(e["calls_us"])
            e.update(engram_aio=dict(rows=e["tokens"]*64, raw_pages=350, pages=320, reads=314,
                                     rounds=n, submits=n, late_rounds=1, pending_after_l0=10),
                     us=dict.fromkeys(("embed engram_io engram_compute ihc swa_proj swa_mla dsa_proj "
                                       "dsa_index dsa_mla dense_shared router_latent dispatch parallel_moe "
                                       "pcie_sync lm_head other").split(), 0),
                     nested_moe_us=[1]*3, unique_jobs=[1]*3, cold_m_1_to_8=[1]*8, pcie_bytes=1)
        path = self.root/"bench.jsonl"
        with patch.object(self.g, "gpu", return_value=path):
            path.write_text("\n".join(map(json.dumps, events)))
            suite.target("engram", "bench")
            events[3]["engram_aio"]["reads"] = 321
            path.write_text("\n".join(map(json.dumps, events)))
            with self.assertRaisesRegex(ValueError, "Engram"):
                suite.target("engram", "bench")


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_loopback_contract(self):
        from engine.server.test_http import ByteCodec, Scripted

        worker = Scripted()
        worker.vision = True
        app = service.Service(worker, ByteCodec())
        images = []

        def prompt(chat, *args):
            images.append(chat.image is not None)
            return [11]

        with patch("engine.server.service.prepare", prompt):
            async with await app.listen(0) as listener:
                await asyncio.to_thread(service.requests, listener.sockets[0].getsockname()[1], app.model)
        self.assertEqual(images, [False, False, True])
        self.assertEqual(worker.calls, 3)

    async def test_prefix_requires_hit_and_ack(self):
        class Peer:
            ready = True
            cached = 0

            async def run(self, tokens, limit, domain, consume, deliver):
                await consume(self.cached, [12, 13, 14])

        peer = Peer()
        peer.scheduler = peer
        self.assertEqual(await service.session(peer, 0, False), [12, 13, 14])
        with self.assertRaisesRegex(ValueError, "prefix"):
            await service.session(peer, 0, True)
        peer.cached = 64
        self.assertEqual(await service.session(peer, 0, True), [12, 13, 14])
        peer.ready = False
        with self.assertRaisesRegex(ValueError, "incomplete"):
            await service.session(peer, 0, True)


if __name__ == "__main__":
    unittest.main()
