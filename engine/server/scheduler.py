"""One pipe owner. Socket writes and parser callbacks never hold up the pump."""
import asyncio

from .codec import EOS


class Turn:
    def __init__(self, slot, domain, prompt, limit, chunk):
        self.slot, self.limit, self.length = slot, limit, len(prompt)
        self.domain = "-" if not domain else domain[0].hex()+":"+domain[1]
        self.start = " ".join(map(str, ("start", slot, limit, self.domain, *prompt)))
        self.chunk = chunk
        self.generated = self.cached = 0
        self.done = False

    def receive(self, command, line, width):
        kind, index, *values = line.split()
        if int(index) != self.slot:
            raise RuntimeError("Wrong worker slot")
        if command == self.start:
            if kind != "begin" or len(values) != 1:
                raise RuntimeError("Bad worker start")
            self.cached = int(values[0])
            if not 0 <= self.cached < self.length or (self.domain == "-" and self.cached):
                raise RuntimeError("Bad cache count")
            n = self.length-self.cached
            self.prefill = ((max(n-8, 0)+self.chunk-1)//self.chunk if self.chunk else (n-1)//8)
            return
        if command != "step":
            size = self.length+self.generated-1 if command.endswith(" 1") else 0
            if kind != "done" or values != [str(size)]:
                raise RuntimeError("Bad worker drain")
            return
        if kind != "block" or len(values) > (1 if width == 2 else 8):
            raise RuntimeError("Bad block width")
        ids = list(map(int, values))
        if self.prefill:
            if ids:
                raise RuntimeError("Premature prefill output")
            self.prefill -= 1
            return []
        if (not ids or (not self.generated and len(ids) != 1) or EOS in ids[:-1]
                or not all(0 <= i < 120832 for i in ids)):
            raise RuntimeError("Bad token span")
        self.generated += len(ids)
        if self.generated > self.limit:
            raise RuntimeError("Overlong output")
        self.done = self.generated == self.limit or ids[-1] == EOS
        return ids


class Scheduler:
    def __init__(self, worker, width):
        self.worker, self.width = worker, width
        self.free = set(range(width))
        self.pending = {}
        self.pump = None
        self.pair_ticks = 0

    async def exchange(self, turn, command):
        if not self.worker.ready:
            raise RuntimeError("Target unavailable")
        future = asyncio.get_running_loop().create_future()
        self.pending[turn.slot] = turn, command, future
        if self.pump is None:
            self.pump = asyncio.create_task(self.drive())
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # Let the native block retire before 'end' or slot reuse.
            await future
            raise

    async def drive(self):
        w = self.worker
        jobs = {}
        try:
            while self.pending:
                if self.width == 2 and not self.free and len(self.pending) == 1:
                    # One bounded rendezvous, not an ACK barrier.
                    await asyncio.sleep(.001)
                jobs, self.pending = self.pending, {}
                steps = []
                for i, (turn, cmd, f) in jobs.items():
                    if cmd == "step":
                        steps.append(i)
                    else:
                        await w._send(cmd)
                        f.set_result(turn.receive(cmd, await w._read(), self.width))
                if steps:
                    mask = sum(1 << i for i in steps)
                    await w._send(f"step {mask}")
                    if mask == 3 and all(jobs[i][0].generated for i in steps):
                        self.pair_ticks += 1
                    for i in sorted(steps):
                        turn, cmd, f = jobs[i]
                        f.set_result(turn.receive(cmd, await w._read(), self.width))
        except BaseException as exc:
            # A framing error is global. Never feed a stale reply to a new turn.
            w.healthy = False
            for group in (jobs, self.pending):
                for _, _, f in group.values():
                    if not f.done():
                        error = RuntimeError("Target protocol failed")
                        error.__cause__ = exc
                        f.set_exception(error)
            self.pending.clear()
            await w.close()
        finally:
            self.pump = None

    async def run(self, prompt, limit, domain, consume, deliver):
        if not self.free or not self.worker.ready:
            raise RuntimeError("Target unavailable")
        slot = min(self.free)
        turn = Turn(slot, domain, prompt, limit, self.worker.chunk)
        self.free.remove(slot)
        commit = False
        try:
            await self.exchange(turn, turn.start)
            while not turn.done:
                ids = await self.exchange(turn, "step")
                if not await consume(turn.cached, ids):
                    await deliver()
                    return
            # Only a fully parsed and delivered response can publish its KV.
            commit = await deliver()
        finally:
            try:
                if self.worker.ready:
                    await self.exchange(turn, f"end {slot} {int(commit)}")
            finally:
                self.free.add(slot)
