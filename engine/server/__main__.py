"""Single-sequence Hy4.1 Chat / Messages (one inline PNG/JPEG, 1 MiB JSON; 2 MiB for >128K text) on 127.0.0.1. On oak-direct use
bin/hy4-server defaults to a guarded W4 code worker (use --vision for images). Reuse
requires the same trusted X-Hy-Session header, endpoint and profile epoch. Both APIs use high reasoning.
With --profile NAME --allow-profile-morph, POST {"profile":"zh"} as JSON to /v1/expert-profile
between requests to replace the resident profile (invalidates prefix reuse).
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .backend import PROFILES, Worker
from .codec import HyCodec
from .service import Service


async def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--target", type=Path, default=Path(__file__).resolve().parents[1]/"target/build/target")
    p.add_argument("--host", default=os.getenv("HY4_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--capacity", "--max-ctx", type=int, default=os.getenv("HY4_MAX_CTX", "4096"))
    p.add_argument("--profile", choices=PROFILES, action="append")
    p.add_argument("--text-only", action="store_true",
                   help="reject images and use the smaller W4 text worker budget")
    p.add_argument("--allow-profile-morph", action="store_true",
                   help="enable trusted loopback profile changes while idle")
    p.add_argument("--vision-url", default=None,
                   help="remote vision tower: URL, 'auto' (probe laptop links), or 'off' "
                        "(default: HY4_VISION_URL if set, else auto for --vision workers; "
                        "fall back to the local CPU tower when unreachable)")
    args = p.parse_args()
    if args.profile and len(args.profile) != 1:
        p.error("duplicate --profile")
    args.profile = args.profile[0] if args.profile else os.getenv("HY4_EXPERT_PROFILE")
    compact = (args.model / "gguf_experts.json").is_file()
    if args.allow_profile_morph and (compact or os.getenv("HY4_COLD_FORMAT", "w4") != "w4"):
        p.error("--allow-profile-morph requires w4 cold experts")
    if args.allow_profile_morph and not args.profile:
        p.error("--allow-profile-morph requires a profile")
    if args.profile and any(os.getenv(k) for k in ("HY4_EXPERT_MAP", "HY4_EXPERT_ORDER", "HY4_RANKS")):
        p.error("profile conflicts with explicit order, map or ranks")
    if args.profile is not None and args.profile not in PROFILES:
        p.error("invalid HY4_EXPERT_PROFILE")
    if not 2 <= args.capacity <= 204800:
        p.error("capacity must be 2..204800")
    codec = HyCodec(args.model)
    tower = None
    spec = args.vision_url if args.vision_url is not None else os.environ.get("HY4_VISION_URL")
    spec = (spec or "").strip()
    if args.text_only or spec.lower() in ("off", "none", "local", "0"):
        vision_url = ""
    elif spec.lower() in ("", "auto") or spec.lower() == "default":
        from engine.vision.remote import resolve_auto_url
        vision_url = resolve_auto_url()
        if vision_url:
            print("hy4 vision: auto selected %s" % (vision_url,), file=sys.stderr, flush=True)
        else:
            print("hy4 vision: auto found no remote vision tower; using the local CPU tower",
                  file=sys.stderr, flush=True)
    else:
        vision_url = spec
    if vision_url:
        from engine.vision.remote import RemoteTower
        tower = RemoteTower(vision_url, timeout=float(os.getenv("HY4_VISION_TIMEOUT", "300")),
                            token=os.getenv("HY4_VISION_TOKEN") or None,
                            pixels=os.getenv("HY4_VISION_PIXELS", "auto"))
        try:
            health = tower.health()
            print("hy4 vision: remote %s (%s, %s)" % (vision_url, health.get("device"), health.get("precision")),
                  file=sys.stderr, flush=True)
        except RuntimeError as exc:
            print("hy4 vision: WARNING remote unavailable at startup: %s" % (exc,), file=sys.stderr, flush=True)
    mode = "serve-text" if args.text_only else "serve"
    command = [str(args.target.resolve()), str(args.model), mode, str(args.capacity)]
    if args.profile:
        command += ["--profile", args.profile]
    worker = await Worker.launch(command, args.capacity)
    try:
        if worker.profile != args.profile:
            raise RuntimeError("Target profile mismatch")
        if worker.info.get("vision") is not (not args.text_only):
            raise RuntimeError("Target vision capability mismatch")
        if worker.info.get("resident_draft") is not True or worker.info.get("fusion") != "post":
            raise RuntimeError("Expected resident post-norm DFly")
        fields = ("profile", "topology", "cold_format", "cores", "capacity", "chunk", "vision",
                  "greedy", "stack", "graph", "overlap", "veff", "fusion", "resident_draft",
                  "draft_policy", "check_serial", "sampling",
                  "kv", "mla_bytes", "cache_bytes", "prefix_chunk", "agent_heat", "agent_continue", "agent_mla_tile",
                  "agent_vii_pace", "agent_verify", "agent_hc", "agent_io", "agent_reuse", "agent_draft", "kv_credit", "reinvest", "expert_slots", "host_no_thp", "host_slack")
        print("hy4 target:", json.dumps({k: worker.info.get(k) for k in fields}),
              file=sys.stderr, flush=True)
        public_model = "hy4.1-flash-gsq-rco" if compact else "Hy4.1-flash-INT4"
        service = Service(worker, codec, model=public_model, tower=tower,
                          allow_profile_morph=args.allow_profile_morph)
        async with await service.listen(args.port, args.host) as listener:
            print("hy_v4 ready:", listener.sockets[0].getsockname(), flush=True)
            await listener.serve_forever()
    finally:
        await worker.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
