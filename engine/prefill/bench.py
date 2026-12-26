r"""Run with NumPy and Hugging Face tokenizers. GPU calls always go via run.sh.
Use --segment to fit each load + computation inside the 60 s GPU lease.
HY4_PREFILL_OVERLAP=1 tests shared FFN overlap; the default is original order.

HY4_SAFE_CORES=9 HY4_KV=q8_0 HY4_CHUNK=512 HY4_COLD_FORMAT=w4 HY4_COLD=split \
    taskset -c 0-8,12-20 python bench.py needle --length 32768 --segment 2 --checkpoint blue32
Repeat a failed command with the same tag to resume. A resumed run never reports TTFT.
On success build/checkpoint-TAG retains result.json and prefill.f32. Use a fresh tag to repeat.

python bench.py trace  # offline; compile check.cpp first with make check
python bench.py parity --exact  # require bitwise equality, not just L4 tolerances
python bench.py sweep
python bench.py prefill --length 512 --batch 512  # or --ids prompt.txt
python bench.py needle --length 4096 --batch 511 --segment 4 --audit --word blue --control-word green
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
GOLD = Path("/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec/build-gold/full.npz")
MODEL = Path("/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4")


def emit(**obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def trace(check):
    # L5 is a collection of short prompts, not one long sequence. The
    # concatenations test the scheduler only, never model speed or recall.
    with np.load(HERE.parents[1]/"tracks/hotset/routes.npz", allow_pickle=False) as p:
        r, lengths = p["routes"], p["lengths"]
        digest = hashlib.sha256(r.tobytes()).hexdigest()
        if (r.shape != (int(lengths.sum()),41,16) or
                digest != json.loads(str(p["metadata"]))["route_sha256"]):
            raise ValueError("bad L5 trace")
    subprocess.run([check], check=True)

    def replay(blocks, label):
        text = "".join(str(len(a))+" "+" ".join(map(str,a.ravel()))+"\n" for a in blocks)
        result = subprocess.run([check, "--trace"], input=text, text=True,
                                capture_output=True, check=True)
        emit(trace=label, route_sha256=digest, schedule=result.stdout.strip())

    requests = np.split(r,np.cumsum(lengths)[:-1])
    replay((a[:,l,:] for a in requests for l in range(41)), "request boundaries")
    for b in (128,256,512,1024):
        replay((r[:b,l,:] for l in range(41)), "concatenated prefix " + str(b))


def make_prompt(tok, n, word, depth):
    enc = lambda text: tok.encode(text, add_special_tokens=False).ids
    # Hold the number of tokens and every non-answer ID fixed across trials.
    anchor = "The secret word for the north lighthouse is"
    answer = enc(" " + word)
    if not word.isalpha() or len(answer) != 1 or enc(anchor + " " + word) != enc(anchor) + answer:
        raise ValueError("choose a single-token word including the leading space")
    question = enc("\n\nQuestion: What is the secret word for the north lighthouse?\nAnswer: " + anchor)
    needle = enc("\n\nImportant record. " + anchor + " " + word + ". Remember it.\n\n")
    intro = enc("Read the following records and answer the question at the end.\n")
    start = int(depth*n)
    if not len(intro) <= start <= n-len(needle)-len(question):
        raise ValueError("needle outside available context")
    rng = random.Random(917)
    pool = []
    while len(pool) < n:
        port = rng.choice(("Dover", "Boston", "Seattle", "Oslo", "Lisbon", "Sydney"))
        cargo = rng.choice(("cotton", "timber", "beans", "coffee", "wheat", "rice", "salt"))
        pool += enc(f"Record {rng.randrange(1000, 9999)}: The ship left {port} with "
                    f"{rng.randrange(10, 500)} crates of {cargo}. The crew checked the weather.\n")
    ids = intro + pool[len(intro):start] + needle + pool[start+len(needle):n-len(question)] + question
    if len(ids) != n or ids.count(answer[0]) != 1 or needle.count(answer[0]) != 1:
        raise ValueError("answer must occur exactly once, inside the needle")
    if n > 2048 and n-ids.index(answer[0]) <= 512:
        raise ValueError("needle must be outside the final SWA window")
    return ids, answer[0]


def compare(work, fixture, exact=False):
    sys.path.insert(0, str(HERE.parent / "target"))
    from compare import metrics
    expected = fixture["logits"]
    baseline = (work / "cpu.f32").read_bytes()
    mismatched = []
    for key in ("cpu", "ragged", "split", "stream"):
        got = np.fromfile(work / (key + ".f32"), dtype="<f4").reshape(expected.shape)
        stat = metrics(got, expected, True)
        identical = got.tobytes() == expected.tobytes()
        if not identical:
            mismatched.append(key)
        emit(parity=key, bit_exact=identical, **stat)
        if key == "ragged" and got.tobytes() != baseline:
            raise ValueError("fixed-placement 3+2 does not reproduce 5-row logits bit for bit")
        if (stat["max_abs"] > .01 or stat["rel_l2"] > 5e-4 or
                min(stat["top1"], stat["top5_set"], stat["top5_ordered"]) != len(expected)):
            raise ValueError(key + " failed L4's L0 gate")
    emit(l4_tolerance_pass=True, ragged_bit_exact=True, l0_bit_exact=not mismatched,
         differs_from_l0=mismatched)
    if exact and mismatched:
        raise ValueError("not bit-exact against L0: " + ", ".join(mismatched))


def launch(args, work, mode, batch, lo, hi, *, snapshot=False):
    command = ["bash", "run.sh", str(args.model.resolve()), mode, str(work), str(batch),
               str(lo), str(hi), args.policy, str(int(args.audit))]
    if snapshot:
        command.insert(2, "--snapshot")
    # A busy admission gate (75) has not entered the model. Never repeat a
    # failed or timed-out model run, or advance an incomplete checkpoint.
    for attempt in range(31):
        data = []
        with subprocess.Popen(command, cwd=HERE, stdout=subprocess.PIPE, text=True) as p:
            for line in p.stdout:
                print(line, end="", flush=True)
                if line.startswith("{"):
                    data.append(json.loads(line))
        if p.returncode == 0:
            break
        if p.returncode != 75 or data or attempt == 30:
            raise subprocess.CalledProcessError(p.returncode, command)
        time.sleep(2)
    if not any("vram_peak_bytes" in x for x in data):
        raise ValueError("missing telemetry")
    return data


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_stamp(model):
    # Linux ctime changes on in-place writes, even when mtime is restored.
    # An inode change also invalidates an equal-sized replacement shard.
    shards = []
    for path in sorted(model.glob("*.safetensors")):
        s = path.stat()
        shards.append([path.name, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns])
    return dict(model=str(model), config=digest(model/"config.json"),
                index=digest(model/"model.safetensors.index.json"), shards=shards)


class Checkpoint:
    """Keep one verified iHC prefix across interrupted W4 prefix-policy runs."""

    def __init__(self, root, work, args, batch, prompt):
        if os.getenv("HY4_COLD_FORMAT", "w4") != "w4" or any(
                key in os.environ for key in ("HY4_EXPERT_PROFILE", "HY4_EXPERT_ORDER",
                                               "HY4_EXPERT_MAP", "HY4_BASE_SLOTS")):
            raise ValueError("checkpoint requires W4 and default expert placement")
        self.state = root/"resume.json"
        if (root/"result.json").exists():
            raise ValueError("completed checkpoint; use a fresh tag")
        # A different tag can relink build/prefill while we queue for the GPU.
        # Keep and execute the exact private image that the manifest identifies.
        self.binary = root/"prefill"
        program = work/"prefill"
        if not self.state.exists():
            shutil.copy(HERE/"build"/"prefill", program)
            if os.name == "posix":
                program.chmod(0o500)
            program.replace(self.binary)
        program.hardlink_to(self.binary)
        self.model = args.model.resolve()
        self.key = dict(weights=model_stamp(self.model),
                        binary=digest(program), ids=prompt, batch=batch,
                        policy=args.policy, mode=args.mode, audit=args.audit,
                        kv=os.getenv("HY4_KV"), thp=os.getenv("HY4_THP", "1"),
                        overlap=os.getenv("HY4_PREFILL_OVERLAP", "0"))
        self.current = None

    def check_weights(self):
        if model_stamp(self.model) != self.key["weights"]:
            raise ValueError("checkpoint weights changed during run")

    def restore(self, work, n):
        if not self.state.exists():
            return []
        saved = json.loads(self.state.read_text())
        if saved["key"] != self.key:
            raise ValueError("checkpoint input, configuration or executable changed")
        end = saved["intervals"][-1][1]["end"]
        if type(end) is not int or not 0 < end < 42:
            raise ValueError("invalid checkpoint layer")
        path = self.state.with_name(f"ihc-{end}.bin")
        if path.stat().st_size != n*4*3072*4 or digest(path) != saved["ihc_sha256"]:
            raise ValueError("corrupt iHC checkpoint")
        (work/"in.bin").hardlink_to(path)
        self.current = path
        return saved["intervals"]

    def publish(self, work, intervals):
        # The previous manifest and its payload remain usable until the new
        # manifest is atomically published. Never link a native output in flight.
        end = intervals[-1][1]["end"]
        path = self.state.with_name(f"ihc-{end}.bin")
        payload = work/"in.bin"
        temp = work/"next"
        temp.write_text(json.dumps(dict(key=self.key, intervals=intervals,
                                        ihc_sha256=digest(payload)), allow_nan=False))
        link = work/"payload"
        link.hardlink_to(payload)
        link.replace(path)
        temp.replace(self.state)
        if self.current:
            self.current.unlink()
        self.current = path

    def finish(self, work, result, intervals):
        # Keep the final logits and all accepted records even if the remote
        # console disconnects before the driver receives the summary.
        temp = work/"result.json"
        temp.write_text(json.dumps(dict(key=self.key, intervals=intervals,
                                        result=result), allow_nan=False) + "\n")
        (work/"prefill.f32").replace(self.state.with_name("prefill.f32"))
        temp.replace(self.state.with_name("result.json"))
        self.state.unlink()
        self.current.unlink()
        self.binary.unlink()


def execute(args, work, ids, answer, tok, fixture, checkpoint=None):
    mode = "prefill" if args.mode == "needle" else args.mode
    n = len(ids)
    if not 1 <= n <= 131072 or any(i < 0 or i >= 120832 or i in (120002, 120120, 120124) for i in ids):
        raise ValueError("invalid unpadded prompt")
    batch = {"parity": 5, "sweep": 1024}.get(mode, min(args.batch,n))
    (work / "ids.txt").write_text(" ".join(map(str, ids)))
    prompt = hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()
    emit(mode=args.mode, tokens=n, batch=batch, policy=args.policy, audit=args.audit,
         ids_sha256=prompt,
         needle_position=ids.index(answer) if answer is not None else None)
    if mode == "parity":
        launch(args, work, mode, batch, 0, 42)
        return compare(work, fixture, args.exact)
    if mode == "sweep":
        data = launch(args, work, mode, batch, 0, 2)
        grid = [x for x in data if "B" in x]
        if [x["B"] for x in grid] != [128, 256, 512, 1024]:
            raise ValueError("incomplete crossover")
        emit(vii_wins_mean=[x["B"] for x in grid if sum(x["vii_us"]) < sum(x["avx2_us"])])
        return

    runs, peaks, loads = [], [], []
    requested_kv = os.getenv("HY4_KV")
    cold_format = os.getenv("HY4_COLD_FORMAT", "w4")
    overlap = int(os.getenv("HY4_PREFILL_OVERLAP", "0"))
    state = Checkpoint(checkpoint, work, args, batch, prompt) if checkpoint else None
    saved = state.restore(work, n) if state else []

    def accept(lo, hi, load, run, peak):
        nonlocal requested_kv
        if (type(hi) is not int or not 0 <= lo < hi <= 42 or
                (run["first"], run["end"], run["n"]) != (lo, hi, n)):
            raise ValueError("wrong interval")
        if (run["run"], run["batch"], run["policy"]) != ("prefill", batch, args.policy):
            raise ValueError("unexpected native batch or policy")
        if not 0 < load["host_charge"] <= load["host_limit"] <= 57 << 30:
            raise ValueError("invalid host admission")
        pci = load["gpu_pci"]
        if (len(pci) != 2 or not all(pci) or pci[0] == pci[1] or
                (loads and pci != loads[0]["gpu_pci"])):
            raise ValueError("missing or changed GPU PCI order")
        if state and hi > 1 and load["gpu_experts"] != [32, 96]:
            raise ValueError("checkpoint expert placement changed")
        sparse = sum(i == 0 or i % 4 == 1 for i in range(lo, hi))
        if (run["dsa_ranked"] != sparse*max(n-2048, 0) or
                run["swa_evicted"] != (hi-lo-sparse)*max(n-512, 0)):
            raise ValueError("wrong interval sparse query or eviction count")
        if requested_kv is None:
            requested_kv = load["kv"]
        if load["cold_format"] != cold_format:
            raise ValueError("unexpected cold format")
        if load["kv"] != requested_kv or run["shared_overlap"] != overlap:
            raise ValueError("unexpected KV format or overlap setting")
        timings = [load["load_s"], run["init_ms"], run["wall_us"], run["io_wait_us"],
                   run["router_ready_us"], run["moe_path_us"], run["cpu_us"], run["peer_wait_us"]]
        if run["wall_us"] <= 0 or any(not math.isfinite(v) or v < 0 for v in timings):
            raise ValueError("invalid interval timing")
        hits = run["hits"]
        if (run["blocks"] != (n+batch-1)//batch or len(hits) != 3 or
                any(type(x) is not int or x < 0 for x in hits) or
                sum(hits) != n*16*(hi-max(lo, 1)) or
                not 0 <= run["streamed"] <= run["cold"] <= sum(hits)):
            raise ValueError("incomplete blocks or expert routes")
        if args.policy == "cpu" and run["streamed"]:
            raise ValueError("streamed experts under CPU policy")
        if (peak["samples"] <= 0 or len(peak["vram_peak_bytes"]) != 2 or
                min(peak["vram_peak_bytes"]) <= 0 or peak["min_available_bytes"] <= 0):
            raise ValueError("incomplete peak telemetry")
        if not 0 < peak["maxrss_KiB"] <= 57*1024*1024:
            raise ValueError("invalid RSS or exceeds 57 GiB")
        if hi < 42 and (run["first_token"] != -1 or run["argmax_ns"] != 0):
            raise ValueError("unexpected token before last layer")
        runs.append(run)
        peaks.append(peak)
        loads.append(load)

    resume_at = 0
    for load, run, peak in saved:
        accept(resume_at, run["end"], load, run, peak)
        resume_at = run["end"]
    if resume_at:
        emit(resume_from_layer=resume_at, ids_sha256=prompt)
    started = time.monotonic_ns()
    for lo in range(resume_at, 42, args.segment):
        hi = min(lo+args.segment, 42)
        data = launch(args, work, mode, batch, lo, hi, snapshot=bool(state))
        if state:
            state.check_weights()
        load, = [x for x in data if "load_s" in x]
        run, = [x for x in data if x.get("run") == "prefill"]
        peak, = [x for x in data if "vram_peak_bytes" in x]
        accept(lo, hi, load, run, peak)
        if hi < 42:
            path = work / "out.bin"
            if path.stat().st_size != n*4*3072*4:
                raise ValueError("short iHC checkpoint")
            path.replace(work / "in.bin")
            if state:
                state.publish(work, list(zip(loads, runs, peaks)))
    finished = time.monotonic_ns()
    ready = runs[-1]["argmax_ns"]
    if not started <= ready <= finished:
        raise ValueError("invalid native first-token timestamp")
    process_s = (finished-started)/1e9
    total = lambda key: sum(x[key] for x in runs)
    if total("dsa_ranked") != 12*max(n-2048, 0) or total("swa_evicted") != 30*max(n-512, 0):
        raise ValueError("wrong sparse query or eviction count")
    if args.audit and ((n>2048 and total("checked_dsa") < 12) or (n>512 and total("checked_swa") < 30)):
        raise ValueError("missing live checks")
    y = np.fromfile(work / "prefill.f32", dtype="<f4")
    if y.shape != (120832,) or not np.isfinite(y).all() or int(y.argmax()) != runs[-1]["first_token"]:
        raise ValueError("inconsistent final prediction")
    sec = total("wall_us")/1e6
    result = dict(mode=args.mode, policy=args.policy, tokens=n, batch=batch, audit=args.audit,
                  segments=len(runs), kv=requested_kv, cold_format=cold_format, shared_overlap=overlap,
                  ids_sha256=prompt, checkpointed=bool(state), gpu_pci=loads[0]["gpu_pci"],
                  active_s=sec, io_wait_us=total("io_wait_us"),
                  load_s=sum(x["load_s"] for x in loads), init_ms=total("init_ms"),
                  router_ready_us=total("router_ready_us"), moe_path_us=total("moe_path_us"),
                  cpu_us=total("cpu_us"), peer_wait_us=total("peer_wait_us"),
                  vram_peak_bytes=np.max([x["vram_peak_bytes"] for x in peaks], axis=0).tolist(),
                  max_host_charge_bytes=max(x["host_charge"] for x in loads),
                  maxrss_KiB=max(x["maxrss_KiB"] for x in peaks),
                  min_available_bytes=min(x["min_available_bytes"] for x in peaks),
                  ranked=total("dsa_ranked"), evictions=total("swa_evicted"),
                  streamed=total("streamed"), cold=total("cold"),
                  checked_dsa=total("checked_dsa"), checked_swa=total("checked_swa"),
                  first_token=int(y.argmax()), logits_sha256=hashlib.sha256(y.tobytes()).hexdigest())
    if resume_at:
        result.update(resume_from_layer=resume_at, tail_process_s=process_s)
    else:
        result.update(process_wall_s=process_s)
    if args.audit:
        result.update(audit_active_tok_s=n/sec, max_mla_abs=max(x["max_mla_abs"] for x in runs))
    elif resume_at:
        result.update(segmented_active_tok_s=n/sec)
    elif len(runs) == 1:
        result.update(warm_ttft_s=sec, prefill_tok_s=n/sec)
    else:
        # Includes admission, loads and iHC exchanges through native argmax,
        # not final file/log delivery or the warm TTFT of a resident model.
        result.update(segmented_ttft_s=(ready-started)/1e9,
                      segmented_active_tok_s=n/sec, segmented_process_tok_s=n/process_s)
    if answer is not None:
        result.update(expected=answer, word=args.word, predicted=tok.decode([int(y.argmax())]),
                      recall_at_1=int(answer == int(y.argmax())))
    if state:
        state.finish(work, result, list(zip(loads, runs, peaks)))
    emit(**result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["trace", "parity", "sweep", "prefill", "needle"])
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--gold", type=Path, default=GOLD)
    parser.add_argument("--ids", type=Path, help="whitespace-separated unpadded text IDs")
    parser.add_argument("--length", type=int, help="generate a deterministic tokenized prompt")
    parser.add_argument("--batch", type=int, default=os.getenv("HY4_CHUNK", "1024"))
    parser.add_argument("--segment", type=int, help="layers per independently locked interval")
    parser.add_argument("--checkpoint", metavar="TAG",
                        help="save/resume a segmented W4 run in build/checkpoint-TAG until success")
    parser.add_argument("--policy", choices=["split", "cpu", "stream"],
                        default=os.getenv("HY4_COLD", "split"))
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--exact", action="store_true", help="fail parity on any L0 byte mismatch")
    parser.add_argument("--word", default="blue")
    parser.add_argument("--control-word", help="repeat with only the answer token changed")
    parser.add_argument("--depth", type=float, default=.2)
    args = parser.parse_args()
    if os.getenv("HY4_PREFILL_OVERLAP", "0") not in ("0", "1"):
        parser.error("invalid HY4_PREFILL_OVERLAP")
    if args.policy not in ("split", "cpu", "stream"):
        parser.error("invalid HY4_COLD")
    if args.exact and args.mode != "parity":
        parser.error("--exact requires parity")
    if args.audit and args.mode not in ("prefill", "needle"):
        parser.error("--audit requires prefill or needle")
    if args.checkpoint is not None:
        if not args.checkpoint.replace("-", "").replace("_", "").isalnum():
            parser.error("checkpoint tag must use letters, numbers, hyphens or underscores")
        if args.mode not in ("prefill", "needle") or args.control_word:
            parser.error("use one checkpoint tag per prefill or needle prompt")
    if args.mode == "trace":
        return trace(HERE / "build" / ("check.exe" if sys.platform == "win32" else "check"))
    if args.control_word and args.mode != "needle":
        parser.error("--control-word requires needle")
    if args.ids and (args.mode != "prefill" or args.length is not None):
        parser.error("--ids requires prefill and cannot be combined with --length")
    if args.length is None:
        args.length = 4096 if args.mode=="needle" else 512
    if args.segment is None:
        args.segment = 4 if args.mode == "needle" else 42
    if args.checkpoint and args.segment >= 42:
        parser.error("--checkpoint requires a segmented run")
    if not (1 <= args.batch <= 1024 and 1 <= args.segment <= 42 and 1 <= args.length <= 131072):
        parser.error("invalid batch/segment/length")
    tok = answer = fixture = None
    if args.mode == "parity":
        fixture = np.load(args.gold, allow_pickle=False)
        spec = json.loads((HERE.parents[1] / "oracle/golden.json").read_text())["full"]
        for key in ("logits", "ids"):
            if hashlib.sha256(fixture[key].tobytes()).hexdigest() != spec["sha256"][key]:
                raise ValueError("wrong L0 golden: " + key)
        ids = fixture["ids"].tolist()
    elif args.ids:
        ids = [int(x) for x in args.ids.read_text().split()]
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        n = 1024 if args.mode == "sweep" else args.length
        if args.mode == "needle" and n <= 2048:
            parser.error("needle requires >2048 tokens")
        ids, target = make_prompt(tok, n, args.word, args.depth)
        if args.mode == "needle":
            answer = target
    if args.control_word:
        alt, control = make_prompt(tok, n, args.control_word, args.depth)
        if answer == control or [i for i in range(n) if ids[i] != alt[i]] != [ids.index(answer)]:
            raise ValueError("control must change only the single needle token")
    def build():
        subprocess.run(["taskset", "-c", "0-8,12-20", "make", "-s", "-j4"], cwd=HERE,
                       env=dict(os.environ, HY4_SAFE_CORES="9"), check=True)

    if args.checkpoint:
        import fcntl
        root = HERE/"build"/("checkpoint-"+args.checkpoint)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (root/"lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Do not relink the original executable during recovery. Its hash
            # must still match, even when the segment width is reduced.
            if not (root/"resume.json").exists() and not (root/"result.json").exists():
                build()
            with tempfile.TemporaryDirectory(dir=HERE/"build") as work:
                return execute(args, Path(work), ids, answer, tok, fixture, root)
    build()
    with tempfile.TemporaryDirectory(dir=HERE/"build") as work:
        original = execute(args, Path(work), ids, answer, tok, fixture)
    if args.control_word:
        args.word = args.control_word
        with tempfile.TemporaryDirectory(dir=HERE/"build") as work:
            changed = execute(args, Path(work), alt, control, tok, fixture)
        emit(hits=original["recall_at_1"]+changed["recall_at_1"], trials=2,
             prediction_changed=original["first_token"] != changed["first_token"])


if __name__ == "__main__":
    main()
