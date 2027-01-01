# The career atlas

Work towards v4, asked for by the product owner on 2027-01-01: a chat beside a lasting
map, where quality comes from how the system thinks and not from rules such as "4 to 6
ideas". Nothing here is live. We build several systems, run them on the same
conversations, and keep what works best.

## The shared map

`CareerMap` holds reasons (why something pulls or repels the person, with their own
words), and branches (areas, jobs, things to start), each tied to reasons. Agents share
this structure and do not pass prose along a chain. They send edits; code merges them:
nothing is deleted, invented quotes are dropped, and only the person's own words can turn
a branch down. There is no limit on how many branches there are.

## The systems (`atlas/systems.py`)

- **solo**: one call listens, maps and talks.
- **team**: listener, mapper, voice, and a devil's advocate who reads all of it and can send
  each one back once. Only the voice talks to the person.
- **scouts**: a companion answers at once. While the person reads, five scouts look through
  different lenses without seeing each other's work, and a sifter cuts and places what they bring.

The prompts share the same listening, branching and talking parts, and all agents use the
same model, so a test compares the systems and nothing else. None can search the web yet.

## The trial (`scripts/atlas_trial.py`)

Messages are fixed, so every system hears the same words. A judge on another model family
sees the conversations and final maps shuffled and unnamed, goes through the checks for each person,
and names each one's worst mistake. `team-advocate` runs the team without its advocate:
an agent stays only if leaving it out makes things worse.
