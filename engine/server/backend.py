"""One native model owner; at most one unacknowledged target block."""
import asyncio

from .codec import EOS, loads
from .vision import ImagePrompt, warmup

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
            info = loads(await self._read(120))
            if info["capacity"] != capacity or await self._read() != f"ready {capacity}":
                raise RuntimeError("Target capacity mismatch")
            self.info = info
            self.profile = info.get("profile")
            if "profile" in info or "profile_epoch" in info:
                epoch = info.get("profile_epoch")
                slots = info.get("expert_slots")
                if (self.profile not in PROFILES or type(epoch) is not int or epoch != 0
                        or not isinstance(slots, list) or len(slots) != 3
                        or any(type(n) is not int or n < 0 for n in slots) or sum(slots) != 41*512):
                    raise RuntimeError("Bad initial profile")
                self.slots = slots
            self.chunk = info.get("chunk", 0)
            self.vision = info.get("vision") is True
            if self.vision:
                await asyncio.to_thread(warmup)
            self.full_prefill = info.get("full_prefill") is True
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
            await self._send(f"profile {name} {self.epoch}")
            line = await self._read()
            if line == f"profile-error {name} {self.epoch}":
                self.healthy = True  # Native rollback completed, old profile is still valid.
                raise RuntimeError("Profile change rejected")
            fields = line.split(" ")
            if (len(fields) != 5 or fields[:3] != ["profile", name, str(self.epoch+1)]
                    or not all(n.isdecimal() and len(n) <= 5 for n in fields[3:])):
                raise RuntimeError("Bad profile acknowledgement")
            swaps = list(map(int, fields[3:]))
            if any(n > self.slots[i] for i, n in enumerate(swaps)) or sum(swaps) > self.slots[2]:
                raise RuntimeError("Profile swap count exceeds capacity")
            self.profile, self.epoch = name, self.epoch+1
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
        if isinstance(prompt, ImagePrompt):
            if reuse or not self.vision:
                raise RuntimeError("Image protocol mismatch")
            await self._send(" ".join(map(str, ("image", prompt.start, *prompt.grid, limit, *prompt))))
            payload = memoryview(prompt.features).cast("B")
            for offset in range(0, len(payload), 65536):
                self.proc.stdin.write(payload[offset:offset+65536])
                await asyncio.wait_for(self.proc.stdin.drain(), 5)
        else:
            await self._send(" ".join(map(str, (limit, int(reuse), *prompt))))
        kind, count = (await self._read()).split()
        cached = int(count)
        if kind != "begin" or not 0 <= cached < len(prompt) or (not reuse and cached):
            raise RuntimeError("Bad prefix acknowledgement")
        generated = 0
        remaining = len(prompt)-cached
        if self.chunk and not self.full_prefill:
            prefill = (max(remaining-8, 0)+self.chunk-1)//self.chunk
        else:
            prefill = (remaining-1)//(self.chunk or 8)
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
        tip = 0 if isinstance(prompt, ImagePrompt) else len(prompt)+generated-1
        if await self._read() != f"done {tip}":
            raise RuntimeError("Target prefix invariant failed")
        self.healthy = True
