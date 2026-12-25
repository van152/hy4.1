"""Short native loopback and optional paired-session smoke, inside the single GPU lease."""
import asyncio
import base64
import http.client
import json
import os
import sys
from io import BytesIO
from pathlib import Path

from engine.server.backend import Worker
from engine.server.codec import HyCodec
from engine.server.service import Service

from .recovery_guard import TARGET, verified_owner, write
from .verify_recovery import expect, load_check, require, strict_json, vector


class Observed(Worker):
    async def _read(self, *args):
        line = await super()._read(*args)
        if not hasattr(self, "load"):
            self.load = strict_json(line)
        return line


def requests(port, model):
    from PIL import Image

    def call(path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=6)
        try:
            conn.request("GET" if payload is None else "POST", path,
                         None if payload is None else json.dumps(payload), {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                require(response.status == 200, f"{path} returned {response.status}")
                return strict_json(response.read().decode())
        finally:
            conn.close()

    require(call("/health/ready") == {"ok": True} and call("/v1/models")["data"][0]["id"] == model,
            "bad readiness")
    payload = dict(model=model, max_tokens=2, messages=[dict(role="user", content="Say hello")])
    msg = call("/v1/messages", payload)
    require(msg["type"] == "message" and msg["stop_reason"] in ("max_tokens", "end_turn") and
            0 < msg["usage"]["output_tokens"] <= 2, "missing Messages terminal")
    buf = BytesIO()
    Image.new("RGB", (96, 64), "red").save(buf, format="PNG")
    url = "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
    parts = [dict(type="image_url", image_url=dict(url=url)), dict(type="text", text="Color?")]
    for content in ("Say hello", parts):
        payload["messages"][0]["content"] = content
        chat = call("/v1/chat/completions", dict(payload, reasoning_effort="no_think"))
        require(chat["object"] == "chat.completion" and chat["choices"][0]["finish_reason"] in ("length", "stop")
                and 0 < chat["usage"]["completion_tokens"] <= 2, "missing Chat terminal")


async def session(worker, index, reuse):
    prompt = [48, 25, 3477, 341, 269, 8778, 299, 12749]*10 + [2472+index]
    output = []
    domain = (f"test{index}".encode(), "no_think")

    async def consume(cached, ids):
        require(64 <= cached < len(prompt) if reuse else cached == 0, "bad prefix reuse")
        output.extend(ids)
        return True

    async def deliver():
        return True

    scheduler = getattr(worker, "scheduler", None)
    if scheduler:
        await scheduler.run(prompt, 3, domain, consume, deliver)
    else:
        await worker.run(prompt, 3, False, consume)
    require(len(output) == 3 and worker.ready, "incomplete session")
    return output


async def main(width):
    env = os.environ
    require(width in (1, 2), "invalid batch size")
    verified_owner()
    model, root = Path(env["MODEL"]), Path(env["run"])
    worker = await Observed.launch([TARGET, str(model), "serve", "512"], 512)
    try:
        load = dict(worker.load)
        write(root/f"serve{width}.load", load)
        if width == 2:
            expect(load, protocol=2, max_batch=2, dfly=0, topology="A0")
            require(0 < sum(vector(load["prefix_bytes"], 2)) <= 256 << 20 and
                    worker.max_batch == 2, "C2 disabled or no prefix pool")
        if "protocol" in load:
            expect(load, protocol=2, max_batch=width)
            for key in ("protocol", "max_batch", "dfly", "prefix_bytes"):
                del load[key]
        load_check(load, dict(cores=9, topology="A0", vram_cascade=0, chunk=0, lc_beam=1, leaf_swap=0,
                              kv="fp32", full_prefill=True, vision=True, async_load=1, ring_slots=8))
        if width == 1:
            service = Service(worker, HyCodec(model))
            async with await service.listen(0) as listener:
                await asyncio.to_thread(requests, listener.sockets[0].getsockname()[1], service.model)
            if env.get("COMPARE_C2"):
                write(root/"serial.ids", [await session(worker, i, False) for i in range(2)])
        else:
            serial = json.loads((root/"serial.ids").read_bytes())
            for reuse in (False, True):
                ticks = worker.scheduler.pair_ticks
                pair = await asyncio.gather(*(session(worker, i, reuse) for i in range(2)))
                require(pair == serial and worker.scheduler.pair_ticks > ticks and
                        len(worker.scheduler.free) == 2, "missing paired decode, parity or ACK")
        require(worker.ready, "worker did not ACK")
    finally:
        await worker.close()
    require(worker.proc.returncode == 0, "worker did not exit cleanly")
    print(f"ACK drained C={width}")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1])))
