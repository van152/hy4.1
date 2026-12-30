# Archived experiment branches (2026-12-30)

Before cleanup the remote had `main` plus 60 experiment branches (39 already merged into `main`, 21 archived as tags below). Branches whose tips were already reachable from `main` were removed; every unmerged branch tip is preserved as a lightweight tag `archive/branches/<old-branch>`.

To inspect an archived tip: `git show archive/branches/exp/L81-n1-n2-n4-rdna4-bandwidth` or `git switch -c restore/L81 archive/branches/exp/L81-n1-n2-n4-rdna4-bandwidth`.

| Archived branch | Tag | Commit |
| --- | --- | --- |
| `archive/windows/exp/L14-hip-vit-sub200ms` | `archive/branches/archive/windows/exp/L14-hip-vit-sub200ms` | `f7d34e6` |
| `archive/windows/exp/L22-prefix-tree-and-c2` | `archive/branches/archive/windows/exp/L22-prefix-tree-and-c2` | `0f31529` |
| `archive/windows/exp/L36-live-stack-bench-and-tree-spec` | `archive/branches/archive/windows/exp/L36-live-stack-bench-and-tree-spec` | `ce4950d` |
| `archive/windows/exp/L37-calibrated-cold-compression` | `archive/branches/archive/windows/exp/L37-calibrated-cold-compression` | `d82dc57` |
| `archive/windows/exp/L38-hugepages-prefill-and-hip-vit-server` | `archive/branches/archive/windows/exp/L38-hugepages-prefill-and-hip-vit-server` | `268034b` |
| `exp/F1-live-profile` | `archive/branches/exp/F1-live-profile` | `3b199ff` |
| `exp/L36-live-stack-bench-and-tree-spec` | `archive/branches/exp/L36-live-stack-bench-and-tree-spec` | `aa93a90` |
| `exp/L44-block-reuse-and-l10-veto` | `archive/branches/exp/L44-block-reuse-and-l10-veto` | `9800ed0` |
| `exp/L46-dfly-and-gpu-kernel-80toks` | `archive/branches/exp/L46-dfly-and-gpu-kernel-80toks` | `7bbc1ae` |
| `exp/L49-zh-en-60toks-and-cross-layer-pipe` | `archive/branches/exp/L49-zh-en-60toks-and-cross-layer-pipe` | `7cf12c4` |
| `exp/L53-zh-en-65toks-and-hard-quality` | `archive/branches/exp/L53-zh-en-65toks-and-hard-quality` | `f941b23` |
| `exp/L57-prefill-500toks-dedicated` | `archive/branches/exp/L57-prefill-500toks-dedicated` | `05738d7` |
| `exp/L64-fix-9070xt-pagefault-and-94k-hang` | `archive/branches/exp/L64-fix-9070xt-pagefault-and-94k-hang` | `94980c9` |
| `exp/L67-gpu0-shortk-graph-and-fusion` | `archive/branches/exp/L67-gpu0-shortk-graph-and-fusion` | `f514360` |
| `exp/L68b-zh-lc-affine-and-sideleaf` | `archive/branches/exp/L68b-zh-lc-affine-and-sideleaf` | `eebd8a7` |
| `exp/L69b-adaptive-fp6-071-and-early-router` | `archive/branches/exp/L69b-adaptive-fp6-071-and-early-router` | `828eec0` |
| `exp/L73-swa-dualhead-and-ihc-fusion` | `archive/branches/exp/L73-swa-dualhead-and-ihc-fusion` | `23a3272` |
| `exp/L79-dsa-q8-direct-and-index-opt` | `archive/branches/exp/L79-dsa-q8-direct-and-index-opt` | `133e54b` |
| `exp/L79b-agent-dsa-w64-and-n3-mla` | `archive/branches/exp/L79b-agent-dsa-w64-and-n3-mla` | `ed48a77` |
| `exp/L81-n1-n2-n4-rdna4-bandwidth` | `archive/branches/exp/L81-n1-n2-n4-rdna4-bandwidth` | `ae546a1` |
| `exp/L81b-h2-splitk-and-hc-edge` | `archive/branches/exp/L81b-h2-splitk-and-hc-edge` | `3b699fd` |

Full backup bundle from before cleanup is kept outside Git in the local archive (not pushed).

