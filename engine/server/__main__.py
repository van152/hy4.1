"""Single-sequence greedy Hy4.1 text chat on 127.0.0.1. On oak-direct use
bash engine/target/run.sh serve [capacity] for a guarded 30s smoke. Reuse
requires the same trusted X-Hy-Session header and reasoning_effort.
With --profile NAME, POST {"profile":"zh"} as JSON to /v1/expert-profile
between requests to replace the resident profile (invalidates prefix reuse).
"""
import argparse
import asyncio
import os
from pathlib import Path

from .backend import PROFILES, Worker
from .codec import HyCodec
from .service import Service


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--target", type=Path, default=Path(__file__).resolve().parents[1]/"target/build/target")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--capacity", type=int, default=4096)
    p.add_argument("--profile", choices=PROFILES, default=os.getenv("HY4_EXPERT_PROFILE"))
    args = p.parse_args()
    if args.profile is not None and args.profile not in PROFILES:
        p.error("invalid HY4_EXPERT_PROFILE")
    if not 2 <= args.capacity <= 131072:
        p.error("capacity must be 2..131072")
    codec = HyCodec(args.model)
    command = [str(args.target.resolve()), str(args.model), "serve", str(args.capacity)]
    if args.profile:
        command += ["--profile", args.profile]
    worker = await Worker.launch(command, args.capacity)
    try:
        if worker.profile != args.profile:
            raise RuntimeError("Target profile mismatch")
        service = Service(worker, codec)
        async with await service.listen(args.port) as listener:
            print("hy_v4 ready:", listener.sockets[0].getsockname(), flush=True)
            await listener.serve_forever()
    finally:
        await worker.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
