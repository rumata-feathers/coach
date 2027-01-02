# The career atlas

Work towards v4, asked for by the product owner on 2027-01-01: a chat beside a lasting
map, where quality comes from how the system thinks and not from rules such as "4 to 6
ideas". We build several systems, run them on the same conversations, and keep
what works best. The page is `frontend/map/`, served at `/map/`, where `/` leads. The coach
with career lists (v2) is at `/v2`, the mentor (v3) at `/?mentor`.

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

- **backstage** (in use): the mentor answers at once. While the person reads, a mapper
  looks over the whole map and proposes the next branches, and a devil's advocate judges how
  well each one holds up. It lowers a fit and adds a catch; it keeps out only repeats and what would
  wear the person out. Its note on the reply reaches the mentor before the next one. (Until
  v5 it could strike branches, and it struck everything wider than the person's own words.)
  The shared job graph (`docs/job_graph.md`) tells the mapper what others' maps connect to the
  same reasons, and is offered the names of what was found once the map has been sent.

  Beside the mentor a **lookout** reads the conversation from above: what the thing they named
  is an example of (one step up, with other members of that kind), and whether the talk has
  stayed in one corner. The mapper makes the kind the area and puts the named thing inside it.

The prompts share the same listening, branching and talking parts, and all agents use the
same model, so a test compares the systems and nothing else. In the product (`atlas/pipeline.py`) the
talker can look facts up first; the Critic reads those replies and the Supervisor reads all.
The map is saved with the newest turn, so there is no new table.

## The page: two maps and a chat

- **Place means something** (`layout.js`). The person is in the middle. Direction is the reason
  a branch serves, distance is how well it fits. Two other groupings were tried on a real map: reasons
  as separate islands lost the fit, and areas packed by size lost the why.
- **Fit** is 0 to 5, or null while there is too little to judge; null is drawn as a pale blob with an
  outline, and the number stands beside the colour. Maps saved with the older words still load.
- **What they see is a score** (`CareerMap.scores`), worked out in code from the agents' fit: how many
  of their reasons a branch serves, and their own taps. More or Less on a blob is stored as `liking`
  on the branch (`more`, `less` or null), beside `guess`, our score when they tapped, so that the two can be
  compared. A tap decides that branch and pulls branches of the same area or reasons along, up to 1.5.
  Agents see the taps and cannot change them.
- **Best so far**, under the map, lists the jobs that score 3.5 or more.
- **One card**, above the message box, says what the chosen blob is. Taps never write in the chat.
- **The chat is about the selected blob**, or the whole map. `about` goes with the message.
- **Scrolling** changes one number, how far apart places are drawn: out, blobs run into one drop;
  in, they part. Nothing is rearranged by it. Zooming in on a blob keeps what it is connected to
  on screen while the rest moves on. Dragging the ground moves the map. Dragging a blob moves it
  and what hangs from it; where it is put is kept on the device (`cc_places_…`). Pinching zooms, one
  tap opens, two taps branch, and two taps on an open question about them mean yes.
- **Drawing** (`liquid.js`) must not depend on what else is in view: blobs are drawn in the order
  of the map and each has its own phase, or outlines jump as the map moves.
- **A document** (`POST /added`) is read into notes for the mentor and short labels for the map.
  The labels are sent as a `map` step before the reply, and saved with the turn.
- **Branching** (`POST /atlas/branch`) is one quick call without the advocate. What grows is open
  and usually unrated. `reach`, 0 to 1, says how near to stay. It only adds.
- **The map of you** shows reasons, what puts them off and their situation. Branching there brings
  statements (`Offer`) to answer yes or no (`POST /atlas/answer`, no model call). A yes becomes
  something they said; a no is kept so that it is not asked again.

## Test people (`/try/`)

Invented people whose chat has already begun, so that branching can be judged at once. Each has
an answer: what drives them, what should open, and the easy mistake. The page is not linked from
the site. Opening someone copies a recorded chat to a new user marked `is_test`, at
`/map/?as=<user id>`, and leaves the visitor's own map alone. Invented people read the shared
job graph and never add to it.

People and answers are in `config/people/people.yaml`, recordings in a folder per version. After a
change to how the coach thinks, `scripts/record_people.py --version <v>` records everyone with it
(about $0.05 a person). `/try/` opens the newest recording.

## Is a version better? (`/compare/`)

Nobody can score a map in the abstract, but people can say what they would like more or less of.

- **Blind marks** (`atlas/compare.py`). The page shows a test person and the best suggestions of two
  versions, mixed and unnamed, to mark More or Less, and then asks which version understood the
  person better. Both versions put in the same number, so a bigger map does not win by size. An idea both
  had counts for both. The newest version meets a random older one. A winner is named after 8 rounds,
  if the lead is more than two standard errors. Marks are saved as a turn of a test user with flow
  `compare`; there is no new table.
- **Hidden answers** (`atlas/answers.py`, `scripts/check_people.py`). Likes favour what people already
  know. A judge on another model family says whether the version's 20 best suggestions opened the
  directions in the answer, found the drive and avoided the mistake. Code drops anything the judge
  credits that is not there. It is a warning light and does not decide.

Two limits. People judge for an invented person, not for themselves. And the messages were written in
answer to v5, so in other versions' chats a message may not follow neatly from the reply.

## The trial (`scripts/atlas_trial.py`)

Messages are fixed, so every system hears the same words. A judge on another model family
sees the conversations and final maps shuffled and unnamed, goes through the checks for each person,
and names each one's worst mistake. `team-advocate` runs the team without its advocate:
an agent stays only if leaving it out makes things worse.

First trial, 2027-01-01, four people, blind judge:

| System | Reply after | What it got wrong |
| --- | --- | --- |
| solo | 27 s | Long replies, many near-equal reasons, presses questions nobody answered |
| team | 42 s | Best thinking on one person, but 300 to 440 words a reply, and it nags |
| scouts | 12 s | Floods the map with near-copies |
| backstage | 18 s | Kept branches strong after the person corrected the reading |
| backstage without the advocate | 15 s | Threw its whole reading away on one "nah" |

The judge did not agree on a winner: team came first on one person, solo on another in a
reading that left two systems out. Backstage was picked for short replies and speed. The
advocate stays: without it the system ranked lower in both full readings.
