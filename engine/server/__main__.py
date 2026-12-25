"""Single-sequence greedy Hy4.1 chat on 127.0.0.1. For guarded smoke tests use
bash engine/target/run.sh serve [capacity] (text) or bash engine/vision/run.sh
0 serve (one inline image). Only text turns can reuse a trusted X-Hy-Session.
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
    p.add_argument("--vision-device", type=int, choices=(0, 1),
                   help="enable one inline PNG/JPEG image_url (1 MiB total JSON; requires CPU torch, Pillow, numpy)")
    args = p.parse_args()
    mode = "serve"
    maximum = 4096
    if args.vision_device is not None:
        import torch

        torch.set_num_threads(4)
        mode = f"serve-v{args.vision_device}"
        maximum = 4608
    if not 2 <= args.capacity <= maximum:
        p.error(f"capacity must be 2..{maximum}")
    codec = HyCodec(args.model)
    worker = await Worker.launch([str(args.target.resolve()), str(args.model), mode, str(args.capacity)],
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
