// Run under DSH Desktop with ELECTRON_RUN_AS_NODE=1. No profile changes,
// real credentials or tool execution. Pass one matching worker log for A/B.
"use strict";
const { readFileSync } = require("node:fs");
const { dirname, join } = require("node:path");
const { pathToFileURL } = require("node:url");
const { randomUUID } = require("node:crypto");
const { isDeepStrictEqual } = require("node:util");
const { performance } = require("node:perf_hooks");

const cases = ["read", "bash", "python", "hello"];
const expected = { read: {path: "engine/server/parser.py"}, bash: {command: "git status -sb"} };
const ms = n => Math.round(n * 10) / 10;
const rate = (tokens, elapsed) => Math.round(100000 * tokens / elapsed) / 100;

async function main() {
    const [source, port = "18941", log] = process.argv.slice(2);
    if (!source || !/^\d+$/.test(port) || +port < 1024 || +port > 65535 || process.argv.length > 5)
        throw Error("usage: bench_dsh_agent.cjs FIXTURE.json [PORT] [worker.log]");
    const fixture = JSON.parse(readFileSync(source === "-" ? 0 : source, "utf8").replace(/^\uFEFF/, ""));
    const { systemPrompt, tools, tasks } = fixture;
    if (!systemPrompt || !tools?.length || cases.some(k => !tasks?.[k])) throw Error("missing fixture fields");
    const ref = log ? readFileSync(log, "utf8").split(/\r?\n/)
        .filter(l => l.startsWith('{"case":')).map(line => JSON.parse(line)) : [];
    if (log && (ref.length !== cases.length || cases.some((k, i) => ref[i].case !== k || !ref[i].ok)))
        throw Error("invalid reference; expected read bash python hello, all passing");
    const dist = join(dirname(process.execPath), "resources", "app.asar", "dsh", "node_modules",
                      "@earendil-works", "pi-ai", "dist");
    const { normalizeContext, PI_AI_VERSION } = await import(pathToFileURL(join(dist, "index.js")));
    const { stream } = await import(pathToFileURL(join(dist, "api", "openai-completions.js")));
    const id = "hy4.1-flash-gsq-rco";
    const baseUrl = "http://127.0.0.1:" + port + "/v1";
    const models = await fetch(baseUrl + "/models", {signal: AbortSignal.timeout(5000), redirect: "error"});
    if (!models.ok || !(await models.json()).data.some(m => m.id === id)) throw Error("unexpected model");
    const model = { id, name: id, provider: "hy4-oak", api: "openai-completions", baseUrl,
        contextWindow: 204800, maxTokens: 4096, input: ["text"], reasoning: true,
        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0},
        compat: {maxTokensField: "max_tokens", supportsUsageInStreaming: true, supportsDeveloperRole: false} };
    const options = { apiKey: "local-only", maxRetries: 0, timeoutMs: 180000, reasoningEffort: "high",
                      maxTokens: 1200, headers: {"X-Hy-Session": randomUUID()} };
    const messages = [];
    let total = 0, wait = 0, tokens = 0;
    for (const [i, name] of cases.entries()) {
        messages.push({role: "user", content: tasks[name], timestamp: Date.now()});
        const start = performance.now();
        let first, visible, thought = false;
        const response = stream(model, normalizeContext({systemPrompt, tools, messages}), options);
        for await (const event of response) {
            if (event.type === "thinking_delta" && event.delta) thought = true;
            if (event.type === "toolcall_start" || (event.type === "thinking_delta" && event.delta) ||
                (event.type === "text_delta" && event.delta))
                first ??= performance.now();
            if (event.type === "text_delta" && event.delta?.trim()) visible ??= performance.now();
        }
        const a = await response.result();
        const end = performance.now();
        const calls = a.content.filter(c => c.type === "toolCall");
        const text = a.content.filter(c => c.type === "text").map(c => c.text).join("");
        const {input, cacheRead: cached, output} = a.usage;
        const prompt = input + cached;
        if (!thought || !first || !Number.isInteger(output) || output <= 1 || !(prompt > 0) ||
            (i === 0 ? cached !== 0 : !(cached > 0 && cached < prompt)))
            throw Error(name + ": invalid thinking, usage or session reuse (" + a.stopReason + ")");
        if (expected[name]) {
            if (a.stopReason !== "toolUse" || calls.length !== 1 || calls[0].name !== name ||
                !isDeepStrictEqual(calls[0].arguments, expected[name])) throw Error(name + ": unexpected tool call");
        } else if (a.stopReason !== "stop" || !visible || !text.trim() || calls.length) {
            throw Error(name + ": incomplete answer");
        }
        if (log && (prompt !== ref[i].prompt || cached !== ref[i].cached || output !== ref[i].output ||
                    text !== (ref[i].text ?? ""))) throw Error(name + ": client and reference differ");
        console.log(JSON.stringify({name, prompt, cached, output, ttft_ms: ms(first-start),
            usable_ms: ms((expected[name] ? end : visible)-start), total_ms: ms(end-start),
            post_first_tok_s: rate(output-1, end-first), answer: expected[name] ? calls[0].arguments : text}));
        total += end-start; wait += first-start; tokens += output;
        messages.push(a);
        for (const c of calls) messages.push({role: "toolResult", toolCallId: c.id, toolName: c.name,
            content: [{type: "text", text: "Tool execution skipped (replay)."}], isError: false, timestamp: Date.now()});
    }
    console.log(JSON.stringify({pi_ai: PI_AI_VERSION, reference_checked: !!log, total_ms: ms(total),
        output: tokens, post_first_tok_s: rate(tokens-cases.length, total-wait), e2e_tok_s: rate(tokens,total)}));
}

main().catch(e => { console.error(e.message); process.exitCode = 1; });
