"""One native model owner; at most one unacknowledged target block."""
import asyncio
import json

from .codec import EOS

PROFILES = ("global", "code", "math", "zh", "en", "chat", "code_zh")


class Worker:
    def __init__(self, process, capacity):
        self.proc = process
        self.capacity = capacity
        self.profile = None
        self.epoch = 0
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
            self.profile = info.get("profile")
            if self.profile is not None and (self.profile not in PROFILES or info.get("profile_epoch") != 0):
                raise RuntimeError("Bad initial profile")
            self.chunk = info.get("chunk", 0)
            if type(self.chunk) is not int or not 0 <= self.chunk <= 1024:
                raise RuntimeError("Bad prefill chunk")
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

    async def morph(self, name):
        if not self.ready or not self.profile or name not in PROFILES:
            raise RuntimeError("Profile unavailable")
        if self.profile == name:
            return dict(profile=name, epoch=self.epoch, swaps=[0, 0])
        self.healthy = False
        try:
            await self._send("profile " + name)
            line = await self._read(120)
            if line == "profile-error":
                self.healthy = True  # Native rollback completed, old profile is still valid.
                raise RuntimeError("Profile change rejected")
            kind, applied, epoch, a, b = line.split()
            swaps = [int(a), int(b)]
            if (kind != "profile" or applied != name or int(epoch) != self.epoch+1
                    or min(swaps) < 0 or sum(swaps) > 41*512//2):
                raise RuntimeError("Bad profile acknowledgement")
            self.profile, self.epoch = name, int(epoch)
            self.healthy = True
            return dict(profile=name, epoch=self.epoch, swaps=swaps)
        except BaseException:
            if not self.healthy:  # Indeterminate commit: never send another prompt.
                await self.close()
            raise

    async def run(self, prompt, limit, reuse, consume):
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
