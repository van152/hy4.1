"""Greedy Hy4.1 text chat on 127.0.0.1. On oak-direct use
bash engine/target/run.sh serve [capacity] for a guarded 30s smoke.
HY4_MAX_BATCH=2 requests no-draft paired decode (A0, capacity <=4096,
chunk=0). HY4_DFLY=1 or cascade forces serial; HY4_DFLY=0 disables draft.
HY4_PREFIX_MIB=256 bounds shared snapshots, 0 disables. The loader may
shrink the pool or fall back to one slot. Only trusted local clients with
the same X-Hy-Session (sharing domain) and reasoning_effort reuse prefixes.
"""
import argparse
import asyncio
from pathlib import Path

from .backend import Worker
from .codec import HyCodec
from .service import Service


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--target", type=Path, default=Path(__file__).resolve().parents[1]/"target/build/target")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--capacity", type=int, default=4096)
    args = p.parse_args()
    if not 2 <= args.capacity <= 131072:
        p.error("capacity must be 2..131072")
    codec = HyCodec(args.model)
    worker = await Worker.launch([str(args.target.resolve()), str(args.model), "serve", str(args.capacity)],
                                 args.capacity)
    try:
        service = Service(worker, codec)
        async with await service.listen(args.port) as listener:
            print("hy_v4 ready:", listener.sockets[0].getsockname(), "slots:", worker.max_batch, flush=True)
            await listener.serve_forever()
    finally:
        await worker.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
