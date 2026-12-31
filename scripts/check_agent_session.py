"""Exercise a live native Agent worker. No tool execution or external requests."""
import asyncio
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.server.agent_bench import HyCodec, context, request
from engine.server.backend import Worker
from engine.server.codec import EOS


async def check(target, model):
    codec = HyCodec(model)
    prompt = codec.encode(request([dict(role="system", content=context(codec, 3300)),
                                   dict(role="user", content="Inspect settings and report the default retry limit.")], 1))
    worker = await Worker.launch([target, model, "serve-text", "204800", "--profile", "code"], 204800)
    try:
        if not worker.info.get("agent_continue") or worker.chunk != 2048:
            raise RuntimeError("requires native 2048-row Agent continuation")

        async def turn(name, ids, cancel=None, limit=1):
            events = []
            generated = 0

            async def take(hit, tokens):
                nonlocal generated
                events.append((hit, list(tokens)))
                generated += len(tokens)
                # The first native token belongs to prefill. Wait for a
                # verified block so the per-turn VII worker is live.
                return cancel != "prefill" and not (cancel == "decode" and generated > 1)

            start = perf_counter()
            await worker.run(ids, 16 if cancel == "decode" else limit, True, take)
            hit = events[-1][0]
            tokens = [token for _, block in events for token in block]
            assert worker.ready and 0 <= hit < len(ids) and hit % 4 == 0
            assert cancel or (len(tokens) == limit or (len(tokens) > 1 and tokens[-1] == EOS))
            if cancel == "decode":
                assert generated > 1, "did not reach a verified block"
            print(json.dumps(dict(case=name, prompt=len(ids), cached=hit, output=generated,
                                  ms=round(1000*(perf_counter()-start), 2))), flush=True)
            return hit, tokens

        # At a sealed group boundary, compare a live-ring append with the
        # exact same append after both the ring and device backup roll over.
        n = len(prompt)
        cut = (n-64)//4*4
        branch = prompt[:cut] + [802 if prompt[cut] != 802 else 299] + prompt[cut+1:]
        initial, _ = await turn("initial", prompt)
        assert initial == 0
        live, reference = await turn("branch-live", branch)
        assert live == cut
        # A distinct later tip displaces the single device snapshot.
        longer = branch + prompt[10:2314] + [120029]
        hit, _ = await turn("advance", longer)
        assert hit == n//4*4
        restored, _ = await turn("branch-restore", prompt)
        # Replay the same fork again, now entirely from the restored window.
        again, predicted = await turn("branch-replay", branch)
        assert again == cut and predicted == reference, "restored fork changed the next token"
        before, _ = await turn("cancel-prefill", longer, cancel="prefill")
        after, _ = await turn("cancel-decode", prompt, cancel="decode")
        last, _ = await turn("after-cancel", prompt, cancel="prefill")
        assert before > 0 and after == last == 0
        assert restored == cut, "lost initial prompt anchor"

        # Interrupt after the first 2048 rows of a turn with an eligible
        # next tile. A changed second tile must not inherit the ticket.
        missed, _ = await turn("cancel-lookahead", longer, cancel="prefill")
        changed = list(longer)
        changed[2100] = 802 if changed[2100] != 802 else 299
        # Reuse the DFly graph captured before cancellation on a new
        # stream, with a different length and different sparse selections.
        # Compare every generated block, not just the prefill argmax.
        cold, response = await turn("changed-lookahead", changed, limit=24)
        assert missed == cold == 0
        keep, _ = await turn("cancel-warm", changed, cancel="prefill")
        fresh, replay = await turn("changed-replay", changed, limit=24)
        assert keep > 0 and fresh == 0 and replay == response
    finally:
        await worker.close()


if __name__ == "__main__":
    asyncio.run(check(*sys.argv[1:]))
