# The shared job graph

What one person's map finds can help the next person. The graph keeps areas, jobs, things
to start, and tags (what work gives people), with the links between them. Code:
`src/career_coach/graph/`, tables: `migrations/009_job_graph.sql`.

## What goes in

Only general knowledge, such as "tax liens, held by property investing". A map offers names,
kinds, parent areas and tags; never quotes, readings or reasons written about the person. The
tables say neither who an idea came from nor when, since a time could be matched with a chat.

`JobGraph.offer` runs after a person's map has settled:

1. Names the graph already knows, in any wording, need no check. Neither do links it has.
2. For each other name, the closest stored ideas are found by meaning (embeddings).
3. `GraphChecker`, one model call, drops what is personal or untrue, cleans names, says which
   ideas repeat a stored one, and which links hold in general. What it does not pass is not stored.
4. Code checks again for owners ("my", "their"), contact details and made-up matches.

A repeated idea is saved as another wording of the same node. If the check or the
embeddings fail, nothing is stored.

## What comes out

`JobGraph.related(names, limit, reach)` returns work linked to those names, with its tags and
the path that led there. `reach` above 0 also goes through one shared idea. Equal matches come
in random order, so that popular ideas do not crowd out the rest. Any failure gives an empty list.

## Starting stock

An empty graph fills itself on the first offer from `kb/career_map.yaml` (fields and jobs, no
tags; `graph/seed.py`), so early finds have something to attach to.

## Cost and quality

A check costs under a tenth of a cent and takes a few seconds; finds the graph already knows
cost nothing. The live battery is `tests/quality/test_graph_checker_battery.py`.
