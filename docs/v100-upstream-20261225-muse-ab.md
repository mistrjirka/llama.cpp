# Muse Glimmer V100 upstream A/B (25 Dec 2026)

Single SM70 V100 32 GB, same Q4_K target/drafter and vision projector, one sequence, target context 1,048,576, Q8_0 K/V, batch 2048 / ubatch 256, DFlash2 max 3. Other inactive GPU contexts occupied 2301 MiB throughout. Identical 32,768-token fixture and seven identical request payload hashes, greedy sampling, one pass per variant. Old is the *actual* deployed prior artifact (version metadata 6314f0cc1, later matched CUDA kernels); new is 2157f19c4 and corrected is exactly the same new artifact with only libllama rebuilt for 1a1c628b (revert upstream 58b4833a3). Static comparison shows the previous deployed artifact lacked the newly built D128 tile policy, so this is not a definitive attribution of all old-vs-new differences to the upstream merge alone.

| Test | Old | New | New grouping disabled | Corrected DFlash | Units |
|---|---:|---:|---:|---:|---|
| Cold 32K prefill | 728.83 | 717.10 | 723.02 | 728.02 | tok/s |
| Cached C++ prompt | 641.94 | 623.90 | 635.54 | 644.97 | tok/s |
| Cached C++ generation | 55.67 | 51.76 | 52.38 | 54.35 | tok/s |
| Cached Python prompt | 627.92 | 563.78 | 595.70 | 631.81 | tok/s |
| Cached Python generation | 60.63 | 55.07 | 56.66 | 59.84 | tok/s |
| Recall generation | 57.58 | 54.43 | 54.07 | 57.49 | tok/s |

All variants answer code smoke and distinguish image shapes/colors correctly, return a valid requested tool call, and retrieve both exact serial markers at 8K/24K. New and corrected draft acceptance counts are identical: for C++ 162/276 vs old 166/262; Python 171/251 vs old 174/240. Free-running greedy C++/Python raw token sequences differ between old and new; corrected uses the same counts/outputs as new. Do not equate this with a bit-exact target model. Disabling grouping does not explain the regression. Isolating just DFlash2 graph change 58b4833a3 restores most of the measured speed loss while retaining the other upstream changes and our existing optimized dispatch; changed draft acceptance persists (separate numerical question). The upstream commit explicitly said correctness/performance validation pending. Same verified old contiguous/repeat graph is restored for this fork. Peak sampled total GPU usage ~31,733 MiB corrected/new vs 31,673 old, includes unrelated contexts. Actual corrected production smoke at 1M context returned correct 42 and 22/27 accepted draft tokens; API was reachable from MyPC. No claim of measured full 1M retrieval: the measured test filled 32K within an allocated 1M context.

Candidate old D128 tile and exact premerge control are independent diagnostic branches/builds only, not part of this deployment. This release's prior tuned implementation and all other upstream changes remain intact.
