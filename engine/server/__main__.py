"""Single-sequence greedy Hy4.1 Chat / Messages (one inline PNG/JPEG, 1 MiB total JSON) on 127.0.0.1. On oak-direct use
bash engine/target/run.sh serve [capacity] for a guarded 30s smoke. Reuse
requires the same trusted X-Hy-Session header and reasoning_effort.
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
            print("hy_v4 ready:", listener.sockets[0].getsockname(), flush=True)
            await listener.serve_forever()
    finally:
        await worker.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
