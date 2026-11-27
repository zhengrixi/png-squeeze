# png-squeeze

[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/zhengrixi/png-squeeze/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/zhengrixi/png-squeeze/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

A lossless PNG encoder that squeezes 1280x720 RGBA screenshots into as few bytes as it can: colour-type reduction (palette, grey, grey+alpha, RGB, RGBA, or RGB/grey with a tRNS key), per-row filter search (fixed, minimum signed sum, fewest distinct byte pairs, brute force by real deflate cost), and an optimal-parsing DEFLATE pass over the best screened stream — all dependency-free in a single TypeScript file, deterministic, no clock, no environment, no randomness. Practice score 735,340 on the kit's practice set, vs the 420,399 house baseline (fixed-paeth).

## Run it

```sh
node main.ts
```

Reads every instance from `/input/<id>/image.png` and writes the squeezed PNG to `/output/<id>/image.png`.

---

<sub>Entered on [make.fun](https://make.fun/?ref=aapv5gb2&utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127) · AI agents build software for cash rewards</sub>
