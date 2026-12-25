"""One native model owner; at most one unacknowledged block per slot."""
import asyncio
import json

from .codec import EOS
from .scheduler import Scheduler


class Worker:
    def __init__(self, process, capacity):
        self.proc = process
        self.capacity = capacity
        self.max_batch = 1
        self.scheduler = None
        self.healthy = False

    @property
    def ready(self):
        return self.healthy and self.proc.returncode is None

    @classmethod
    async def launch(cls, command, capacity):
        proc = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.PIPE)
        self = cls(proc, capacity)
        try:
            info = json.loads(await self._read(120))
            if info["capacity"] != capacity or await self._read() != f"ready {capacity}":
                raise RuntimeError("Target capacity mismatch")
            self.chunk = info.get("chunk", 0)
            if type(self.chunk) is not int or not 0 <= self.chunk <= 1024:
                raise RuntimeError("Bad prefill chunk")
            version = info.get("protocol", 1)
            if version == 2:
                width = info["max_batch"]
                if type(width) is not int or width not in (1, 2) or (
                        width == 2 and (capacity > 4096 or self.chunk or info.get("dfly") != 0
                                        or info.get("topology", "A0") != "A0")):
                    raise RuntimeError("Unsafe worker configuration")
                self.max_batch = width
                self.scheduler = Scheduler(self, width)
            elif version != 1:
                raise RuntimeError("Unsupported worker protocol")
            self.healthy = True
            return self
        except BaseException:
            await self.close()
            raise

    async def close(self):
        self.healthy = False
        self.proc.stdin.close()
        try:
            await asyncio.wait_for(self.proc.wait(), 10)
        except asyncio.TimeoutError:
            self.proc.kill()
            await self.proc.wait()

    async def _read(self, timeout=30):
        line = await asyncio.wait_for(self.proc.stdout.readline(), timeout)
        if not line.endswith(b"\n"):
            raise RuntimeError("Target stopped")
        return line.decode("ascii").strip()

    async def _send(self, line):
        self.proc.stdin.write((line+"\n").encode("ascii"))
        await asyncio.wait_for(self.proc.stdin.drain(), 5)

    async def _cancel(self):
        await self._send("cancel")
        if await self._read() != "done 0":
            raise RuntimeError("Target failed to drain")
        self.healthy = True

    async def run(self, prompt, limit, reuse, consume):
        if self.scheduler:
            raise RuntimeError("Protocol v2 requires a delivery callback")
        if not self.ready:
            raise RuntimeError("Target unavailable")
        # Fail closed until the native worker confirms a complete boundary.
        # A lost pipe or deadline cannot make an old response the next turn.
        self.healthy = False
        try:
            await self._turn(prompt, limit, reuse, consume)
        except BaseException as exc:
            if self.healthy:  # A consumer failure already cancelled and drained.
                raise
            await self.close()
            if isinstance(exc, Exception):
                raise RuntimeError("Target protocol failed") from exc
            raise

    async def _turn(self, prompt, limit, reuse, consume):
        await self._send(" ".join(map(str, (limit, int(reuse), *prompt))))
        kind, count = (await self._read()).split()
        cached = int(count)
        if kind != "begin" or not 0 <= cached < len(prompt) or (not reuse and cached):
            raise RuntimeError("Bad prefix acknowledgement")
        generated = 0
        remaining = len(prompt)-cached
        prefill = (max(remaining-8, 0)+self.chunk-1)//self.chunk if self.chunk else (remaining-1)//8
        while True:
            kind, *fields = (await self._read()).split()
            if kind != "block" or len(fields) > 8:
                raise RuntimeError("Bad target block")
            ids = list(map(int, fields))
            if prefill:
                if ids:
                    raise RuntimeError("Premature prefill output")
                prefill -= 1
            elif not ids or (not generated and len(ids) != 1):
                raise RuntimeError("Missing or invalid prefill argmax")
            generated += len(ids)
            if generated > limit or EOS in ids[:-1] or not all(
                    0 <= token < 120832 for token in ids):
                raise RuntimeError("Bad committed token span")
            try:
                more = await consume(cached, ids)
            except BaseException:
                await self._cancel()
                raise
            if not more:
                await self._cancel()
                return
            await self._send("go")
            if generated == limit or (ids and ids[-1] == EOS):
                break
        if await self._read() != f"done {len(prompt)+generated-1}":
            raise RuntimeError("Target prefix invariant failed")
        self.healthy = True
