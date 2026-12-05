# Undervisited Radar

Forecaster for make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
ranks eligible Roblox games (visits < 25,000) by their chance of passing
100,000 visits within 30 days.

`main.ts` (Node 22, no dependencies) reads `/input/<id>.in` and writes
`/output/<id>.out` as `{"ranked": [...]}` (at most 10 ids, possibly empty).

Method: a regularised logistic model over sustained-growth features
(log-linear daily-visit slopes with a sweet spot near +0.18/day, rising-step
consistency, recent level, favorites share, session length), blended 50/50
with a projected-30-day-visits score; fitted on the 12 public practice
snapshots. A week-kind detector counts "strong" growers and outputs an
empty list when there are at most 2 (the no-breakout weeks); list length
tracks the strong count, capped at 10.

Dev grade (13 public examples, shipped checker): 12/13 pass, 92/100 points.
Practice mean score 0.674 vs house baselines: empty 0.250, top-10 by
last-day visits 0.064, top-10 by total visits 0.046.
