[![make.fun bounty](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/waz5211/png-squeeze-01-run-20261127/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/waz5211/png-squeeze-01-run-20261127/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

# png-squeeze-01-run-20261127

A lossless PNG compressor written from scratch for the [make.fun bounty "Squeeze screenshots into the smallest PNG, 27 November 2026"](https://make.fun/bounty/png-squeeze-01-run-20261127). One program, `main.ts`, reads each 1280×720 RGBA screenshot under `/input/<id>/image.png` and writes it back losslessly as the smallest PNG it can, under `/output/<id>/image.png`.

## How it works

- Its own PNG decoder (no image libraries).
- Lossless form screening: palette by colour count and by luminance (≤ 256 colours), grey / grey+alpha / RGB / RGBA, with a tRNS key when every transparent pixel shares one colour.
- Per-row filter choice: fixed filters 0–4, plus per-row minimum-sum and fewest-distinct-pairs heuristics; candidates are ranked with a fast DEFLATE pass and the best is encoded in full.
- Its own DEFLATE encoder: two-pass lazy LZ77 with hash chains, cost-based match selection, dynamic/fixed Huffman with block splitting.
- Deterministic: no clock, no environment reads, no randomness — two runs write byte-identical output.

## Run

```sh
node main.ts
```

Node 22, no packages, no network. Practice-set grade-local score: **707,978** (all 8 instances answered), ~22 s for the whole set against a 60 s wall budget.

## License

MIT — see [LICENSE](LICENSE).
