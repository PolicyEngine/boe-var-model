# Two marks this model is scored against

29 December 2026. Neither finding changes the model, its data or any verdict.
Both are written by `scripts/check_paper_claims.py` to
`results/paper_claims.json`.

## 1. The legend of the paper's Figure 4 cannot be right

Figure 4 of Brignone and Piffer (2025) draws the variance decomposition. Its
legend calls the blue slab "UK demand".

In the first quarter blue is 19% of world GDP, 20% of world CPI and 21% of the
oil price. The paper imposes that UK shocks have no effect on world variables
in that quarter (Section 2.3), and its Figure 3 shows zeros. Blue cannot be a
UK shock. Cyan, yellow, orange and blue add to 100% there, and green and red
are exactly zero, so blue is what the paper calls the unexplained component of
global shocks.

That leaves green and red for two of the four UK shocks. We tried all 60 ways
to give the three colours to our five remaining shocks. The gap is the root
mean square over 8 variables and 21 quarters, on the paper's sample.

| Blue, green, red are | Gap, points of variance |
|---|--:|
| UK demand, UK supply, UK monetary (printed legend) | 7.3 |
| Unidentified global, UK demand, UK supply (best of 60) | 1.5 |
| Second best | 1.9 |

We have not seen the authors' code and do not know the cause. Blue follows from
the paper's own restriction. Green and red rest on the fit to our model, so
they are less certain.

What it means for our checks:

- **UK shocks' share of UK CPI (benchmark 40%, ours 25.7%).** The text on
  page 15 says "around 40%". After four quarters the three slabs labelled UK
  add to 29.7%. With blue read as global, everything that can be a UK shock,
  the unidentified one included, adds to 36.7%, so the three identified UK
  shocks have at most that. The figure does not support 40% on either reading.
- **Global shocks' share of UK GDP (benchmark 40%, ours 34.8%).** Not affected.
  The three identified global shocks add to about 41% in the figure, as the
  text says. Our gap is real.

## 2. A forecast with no error would fail the forecast rule

The check needs 32 of 64 forecasts to beat a random walk with drift with a
Benjamini-Hochberg q below 0.05. We scored a forecast with zero error at every
origin by the same rule. It passes 13 of 64 (8 of them for the oil price), and
29 without the multiple-test adjustment.

This does not hang on one formula. With a one-sided test it passes 29, with
longer lag windows 10 or 11, and with the Covid quarters left out 10. No
version reaches 32. The 51 forecast origins overlap, and the naive forecast's
errors are uneven, so few of the 64 tests can tell even perfect foresight from
the naive forecast.

So 0 of 64 is not evidence against this model. Nor is it evidence of skill: 35
of the 64 error ratios are below 1, with a median of 0.995. The model forecasts
about as well as a random walk with drift.

## What we tried that did not work

- **The Bank's own world series.** We read world GDP and world CPI off
  Figure A-1 and re-estimated. The UK share of CPI rose from 25.5% to 32%.
  Adding only chart-reading error to our own series raised it to between 27%
  and 34%, so the rise is not evidence about the Bank's data. Those readings
  are not in the repository.
- **Raw 90% bands.** With the same readings, coverage moved from 78.6% to
  80.1%. It still fails.
