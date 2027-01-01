# Aster-R Technical Report

Aster-R and Birch-mini are FICTIONAL language models invented for this lab.

## Overview

Aster-R is a reasoning model with 48 billion parameters. It was trained in two
stages: supervised fine-tuning followed by reinforcement learning on problems
whose answers can be checked automatically.

## Evaluation on coding benchmarks

| Benchmark | Metric | Aster-R | Birch-mini |
|---|---|---|---|
| CodeArena-Live | Pass@1 (%) | 64.2 | 61.8 |
| PatchBench | Resolved (%) | 47.5 | 52.3 |
| PolyglotEdit | Accuracy (%) | 55.1 | 34.9 |
| ContestRating | Rating | 1980 | 1795 |

Aster-R leads on competitive programming and multi-language editing. Birch-mini is
stronger on PatchBench, which requires changing several files in a large repository.

## Evaluation on mathematics benchmarks

| Benchmark | Aster-R | Birch-mini |
|---|---|---|
| Olympiad-30 | 78.4 | 63.0 |
| GradeSchool-1K | 98.1 | 98.3 |

## Limitations

Aster-R sometimes produces very long reasoning chains, which increases cost and
delay. Its answers in languages other than English are noticeably weaker.
