"""Bounded R1 smoke cases. Commands run from a clean, prebuilt Oak checkout."""
import os
import sys
from pathlib import Path

from .recovery_guard import CACHE, DEVICES, ORDER, SAFE, SCRIPT, TARGET, now, write
from .verify_recovery import check, expect, fields, matrix, number, require, strict_json

IDS = "48 25 3477 341 269 8778 299 12749 2472 32 25".split()
PY = [sys.executable, "-B"]


class Suite:
    def __init__(self, guard):
        self.g = guard
        self.root = guard.root
        self.model = os.environ["MODEL"]
        self.stages = guard.site["stages"]
        self.baseline = self.replay = None
        self.env = dict(HY4_GRAPH="0", HY4_LC_BEAM="1", HY4_LC_LEAF_SWAP="0", HY4_PRE_NORM="0",
                        HY4_TOPOLOGY="A0", HY4_VRAM_CASCADE="0", HY4_CHUNK="0", HY4_KV="fp32",
                        HY4_GREEDY="host", HY4_OVERLAP="0", HY4_COLD_FORMAT="w4",
                        HY4_EXPERT_ORDER=str(Path(ORDER).resolve()))

    def log(self, tag, ext="jsonl"):
        return (self.root/f"{tag}.{ext}").read_text(encoding="utf-8")

    def target(self, tag, mode="check8", *, topology="A0", cascade=0, chunk=0, beam=1, swap=0,
               fusion="post", cap=17, feature=""):
        env = dict(self.env, HY4_TOPOLOGY=topology, HY4_VRAM_CASCADE=str(cascade),
                   HY4_CHUNK=str(chunk), HY4_LC_BEAM=str(beam), HY4_LC_LEAF_SWAP=str(swap),
                   HY4_PRE_NORM=str(int(fusion == "pre")))
        args = [TARGET]
        if feature == "code":
            del env["HY4_EXPERT_ORDER"]
            args += ["--profile", "code"]
        if feature == "mixedbit":
            env.update(HY4_COLD_FORMAT="mixedbit", HY4_COLD="cpu",
                       HY4_COLD_CACHE=str(Path(CACHE).resolve()))
        if feature in ("check", "device"):
            env["HY4_GREEDY"] = feature
        if mode == "parity":
            capture = self.root/(tag+".trace")
            capture.mkdir()
            params = [str(capture)]
        elif mode in ("bench", "speed"):
            params = ["1"]
        else:
            params = [str(cap), *IDS]
        path = self.g.gpu(tag, [*args, self.model, mode, *params], env)
        if mode == "parity":
            self.g.call(tag, [*PY, "engine/target/compare.py", *params, os.environ["GOLD"]], append=True)
        stats = check(path, mode, 9, topology, cascade, chunk, beam, swap, fusion, len(IDS), cap, feature)
        if tag == "post1":
            self.baseline = stats["output"]
        if mode == "check8" and feature != "mixedbit":
            require(stats["output"] == self.baseline, f"{tag}: different tokens from A0 host")
        if tag == "parity":
            self.replay = stats["top1"]
        if mode in ("parity", "bench", "speed"):
            require(stats["top1"] == self.replay, f"{tag}: replay IDs differ from A0 host")
        write(self.root/(tag+".metrics"), stats)

    def cpu(self):
        self.g.call("loader", [SAFE, "engine/core/build/test-loader", "tracks/hotset/profiles.bin"])
        loader = self.log("loader")
        require(loader.count("policies=5 PASS") == 5 and loader.count("rejected and drained ") == 7,
                "incomplete loader checks")
        self.g.call("decode", [SAFE, "engine/target/build/test_decode"])
        for marker in ("L9->L10 44 handoffs PASS", "cascade 64 cases, 28 rollback cases, 224 first-round rows pruned PASS"):
            require(marker in self.log("decode").splitlines(), marker)
        self.g.call("kv", [SAFE, "engine/target/build/test_kv"])
        require("full-touch legs A0=" in self.log("kv"), "missing KV checks")
        self.g.call("server-tests", [*PY, "-m", "unittest", "discover", "-s", "engine/server", "-v"],
                    env=dict(HY4_TEST_MODEL=self.model, HY4_TEST_SDK="1",
                             HY4_TEST_CPU=str(Path("engine/target/build/test_decode").resolve())))
        log = self.log("server-tests", "stderr")
        require("OK" in log.splitlines() and all(name+" (" in log for name in (
            "test_sdk_roundtrip", "test_native_profile", "test_native_cpu_turns", "test_native_vision", "test_every_tool_cut",
            "test_messages_tools_thinking_and_replay")), "missing SDK, tool or native pipe checks")

    def vision(self):
        env = dict(HY4_VIT=self.model)
        self.g.call("vision", [SAFE, *PY, "-m", "unittest", "-v", "engine.vision.test_vision"], env=env)
        log = self.log("vision", "stderr")
        require("OK" in log.splitlines() and "test_oracle (" in log, "missing vision oracle")
        if "L19" in self.stages:
            self.target("engram", "bench")
            ref = str(self.root/"reference.npz")
            self.g.call("reference", [SAFE, *PY, "-m", "engine.vision", "--model", self.model,
                                      "--fixture", "64x96", "--out", ref])
            env.update(HY4_VIT_DEVICE="0", HY4_VIT_MATH="fp16x2", HY4_VIT_REFERENCE=ref)
            self.g.gpu("wmma", [*PY, "-m", "unittest", "-v", "engine.vision.test_hip.Native.test_small"], env)
            proof = strict_json(self.log("wmma"))
            fields(proof, "size backend precision errors sha256")
            expect(proof, size=[64, 96], backend="HipTower", precision="fp16x2")
            errors = proof["errors"]
            require("OK" in self.log("wmma", "stderr").splitlines() and type(errors) is dict
                    and {"vision_patches", "image_features"} <= errors.keys() and len(errors) >= 5,
                    "missing WMMA parity")
            for maximum, relative in errors.values():
                require(number(maximum) <= .01 and number(relative) <= 2e-4, "WMMA divergence")

    def phase(self, name, deadline):
        self.g.deadline = deadline
        print(f"{name}: {deadline-now():.1f}s remaining", file=sys.stderr, flush=True)
        if name == "G":
            self.g.bundle()
            self.g.call("health", [*SCRIPT, "health"], env={"previous_sha256": self.g.site["previous_sha256"]})
            self.g.sample("baseline")
            self.cpu()
            self.g.gpu("devices", [*PY, "-m", "control.recovery_guard", "devices"], {})
            require(self.log("devices").splitlines() == [" ".join(DEVICES)], "missing PCI/HIP mapping")
        elif name == "A":
            self.target("post1")
            self.target("adaptive", "check", cap=9)
            self.target("audit", "audit")
            self.g.call("audit-report", [*PY, "engine/target/audit.py", str(self.root/"audit.jsonl")])
        elif name == "B":
            self.target("parity", "parity")
            self.target("parity-B25", "parity", topology="B25")
            if "L18" in self.stages:
                self.target("same-head", "speed", feature="check")
                self.target("compact", "speed", feature="device")
        elif name == "C":
            for topology in ("A0", "B25"):
                for c in (0, 1):
                    self.target(f"{topology}-c{c}", topology=topology, chunk=3, cascade=c)
            write(self.root/"matrix.metrics", matrix(self.root, 9))
        elif name == "D":
            self.vision()
            if "L21" in self.stages:
                self.target("profile-code", feature="code")
            if "L24" in self.stages:
                self.target("cold-mixedbit", feature="mixedbit")
        elif name == "E":
            self.g.gpu("beam", ["engine/runtime/build/measure", "beam", self.model], self.env)
            for ctx in (64, 2048):
                for b in (2, 4):
                    require(f"LC control exact ctx={ctx} B={b} logits=845824 ids+confidence=7"
                            in self.log("beam").splitlines(), "missing LC control")
            for b in (2, 4):
                self.target(f"post{b}", beam=b)
            self.target("swap", beam=2, swap=1)
        elif name == "F":
            self.target("pre", fusion="pre")
            for width in ([1, 2] if "L22" in self.stages else [1]):
                tag = f"service{width}"
                env = dict(self.env, HY4_MAX_BATCH=str(width))
                if "L22" in self.stages:
                    env.update(COMPARE_C2="1")
                if width == 2:
                    env.update(HY4_DFLY="0", HY4_PREFIX_MIB="256")
                self.g.gpu(tag, [*PY, "-m", "control.recovery_service", str(width)], env)
                require(self.log(tag).splitlines() == [f"ACK drained C={width}"], f"no {tag} ACK")
        elif name == "H":
            self.g.release("H")
            self.g.bundle()
            self.g.sample("H.final")
        else:
            raise ValueError("unknown window")
        write(self.root/(name+".window"), {"end": now(), "deadline": deadline})
