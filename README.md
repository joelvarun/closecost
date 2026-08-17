# closecost

Budget aware schema constrained decoding: the decoder tracks how many tokens it
would take to close the JSON document right now, and refuses to spend a token
that would make closing unaffordable.

## Problem

Structured output endpoints are called with a token cap (`max_tokens`, or a
server side cap on the decode slot). A grammar constrained decoder guarantees
that every prefix it emits is a legal prefix of the schema, which is not the
same thing as a legal document. When the cap lands in the middle of a long
string field, the caller gets this:

```
{"incident_id":30939,"severity":"sev3","affected_services":["topic target ca
```

That is a valid prefix and a useless response. The usual mitigations do not
solve it:

- Raising the cap moves the cliff instead of removing it, and pays for the
  headroom on every request.
- Repairing the truncated text after the fact restores the brackets, but a
  repair pass does not know that `root_cause` and `status` were never written,
  so the object still fails schema validation.
- Retrying costs a second full generation, and the retry is truncated for the
  same reason as the first.

In the benchmark below, at a 128 token cap, 42 percent of responses survive
truncation and post hoc repair recovers under one extra percentage point of
them, because the failure is missing required content, not missing brackets.

## What it does

`closecost` keeps one number alongside the parser state: the closing cost, the
minimum number of tokens needed to turn the current partial document into one
the schema accepts. Before accepting a token, the decoder asks what the closing
cost of the resulting state would be, and only accepts if the remaining budget
still covers it. When it no longer does, the decoder stops taking content and
emits the closing sequence instead.

The closing cost is computed in two steps:

1. The canonical completion. From any parser state, close the value being
   written, emit every still missing required property with a minimal
   placeholder value, and pop the open containers. For a state inside a
   timeline note this is `"}],"root_cause":"","status":"open"}`.
2. The cost of that string in tokens, not characters. Production vocabularies
   merge structure into single tokens (`"},` and `":"` are each one token in
   `cl100k_base`), so character length is the wrong unit. A shortest path DP
   over the vocabulary returns the exact minimum number of tokens that spell
   the completion.

Both are cached per parser state, so the steady state cost is a dictionary
lookup. Measured decode side overhead is 7.26 microseconds per token, against a
forward pass measured in milliseconds.

The guarantee: if the cap is at least the schema floor (the closing cost of the
empty state, 18 to 30 tokens for the schemas here), the output parses, validates
against the schema, and is never longer than the cap.

## Why it is interesting

Constrained decoding today answers "is this token legal here". That is a local
question. Landing a document inside a budget is a global one, and it needs a
lower bound on the remaining cost, which is exactly the closing cost. Framing it
that way turns "hope it fits" into a reservation with a proof: the decoder never
enters a state it cannot afford to leave.

Two details make it more than bookkeeping:

- The cost has to be measured in tokens over the real vocabulary. The canonical
  completion is a string, but the decoder spends tokens, and the mapping is not
  proportional. On 16776 sampled parser states, the DP optimum happened to match
  what tiktoken's merge order produces for the same string, so the DP is not
  buying tokens here; it is what makes the reservation a bound rather than a
  guess.
- The reservation is what lets the decoder spend the rest of the budget freely.
  Content is only given up at the very end, so the guarantee costs 0.9
  percentage points of content at a 128 token cap.

## Architecture

FigJam board: https://www.figma.com/board/gIwrcZGdDof3w74CWgtjpQ

The diagram shows the two halves that meet in the decode loop: the schema side
(compiled node table, incremental parser state, canonical completion) and the
tokenizer side (pruned vocabulary, shortest tokenisation DP), joined by the
cached closing cost that the accept test consults on every token.

Code level flow of a single decode step:

```mermaid
graph TD
  A["next token from the model"] --> B["feed token through the parser"]
  B --> C{"legal continuation"}
  C -->|"no"| F["close from the current state"]
  C -->|"yes"| D["closing cost of the next state"]
  D --> E{"used + 1 + cost <= cap"}
  E -->|"yes"| G["accept, advance, continue"]
  E -->|"no"| F
  F --> H["emit closing tokens, stop"]
```

## Results

![Before vs After](docs/before_after.png)

The metric on the left is the share of responses that pass full schema
validation (required properties present, enums respected, types correct) under a
token cap. The baseline is a grammar constrained decoder that stops at the cap,
which is what `max_tokens` does today; the second bar adds a schema blind repair
pass over the truncated text. Each bar is 1200 documents (400 each from three
schemas: support ticket triage, product record, incident report), decoded from
the same `cl100k_base` token stream, so the three methods see identical input.

| cap | truncate | repair | closecost | content kept, repair | content kept, closecost |
|-----|----------|--------|-----------|----------------------|-------------------------|
| 64  | 7.1%     | 7.2%   | 100%      | 41.4%                | 40.0%                   |
| 96  | 26.8%    | 27.1%  | 100%      | 60.0%                | 58.4%                   |
| 128 | 42.2%    | 42.7%  | 100%      | 71.7%                | 70.7%                   |
| 160 | 53.1%    | 53.3%  | 100%      | 79.2%                | 78.5%                   |
| 192 | 60.1%    | 60.1%  | 100%      | 84.6%                | 84.2%                   |
| 256 | 75.1%    | 75.1%  | 100%      | 91.9%                | 91.7%                   |
| 320 | 84.3%    | 84.3%  | 100%      | 95.5%                | 95.4%                   |

Repair moves parse validity to 100 percent at every cap and schema validity
almost not at all, which is the point: closing the brackets cannot invent a
required field that was never generated. It also appends its closers after the
cap, so the repaired document runs past the budget it was supposed to respect.

The right panel is what the guarantee costs. Reserving budget for the closing
sequence means content stops slightly earlier, so `closecost` keeps 70.7 percent
of the model's leaf values at a 128 token cap where repair keeps 71.7 percent, a
gap of 0.9 points. Under a retry on invalid policy that gap inverts into a large
saving: getting one schema valid object at a 128 token cap costs 263 tokens with
plain truncation and 247 with repair, against 111 with `closecost`, because
nothing has to be generated twice.

Numbers come from `bench/run_benchmark.py`, which writes `results/metrics.json`;
the chart is drawn from that file by `bench/make_chart.py`.

## Running it

```
pip install -r requirements.txt

python examples/demo.py --schema incident --cap 160   # one document, three ways
python bench/run_benchmark.py --samples 400           # writes results/metrics.json
python bench/make_chart.py                            # writes docs/before_after.png
python -m unittest discover -s tests -v               # 11 tests
```

The first run downloads the `cl100k_base` vocabulary through `tiktoken`; after
that everything is offline. The full benchmark takes about 11 seconds on a
laptop CPU. The test suite checks the guarantee directly: for every prefix of
every generated document it verifies that the canonical completion is accepted
by the grammar and that the completed document validates, and it cross checks
the shortest tokenisation DP against an independent shortest path search.

Using it on your own schema:

```python
import json
from closecost import BudgetedDecoder, Schema

schema = Schema({
    "type": "object",
    "required": ["id", "status"],
    "properties": {
        "id": {"type": "integer"},
        "notes": {"type": "string"},
        "status": {"type": "string", "enum": ["open", "closed"]},
    },
})
decoder = BudgetedDecoder(schema)

print(decoder.floor())                      # smallest cap that can ever work
result = decoder.decode(token_stream, 128)  # token_stream: ids from the model
print(result.text, result.closed, schema.validate(json.loads(result.text)))
```

`decoder.decode` expects the model's token ids one at a time in a list or
iterator; wiring it to a real serving loop means calling it with the sampled
token and using the returned closing sequence to end the generation.

## Example output

`python examples/demo.py --schema incident --cap 160`:

```
schema: incident
closing floor: 30 tokens
  {"incident_id":0,"severity":"sev1","timeline":[{"at":0,"note":""}],"root_cause":"","status":"open"}

model output: 233 tokens, cap is 160

truncate   tokens=160  parses=False  schema valid=False
   {"incident_id":30939,"severity":"sev3","affected_services":["topic target capacity", ... "note":"interval dashboard header network reset deploy loader replica alert metric buffer pointer device

repair     tokens=146  parses=True  schema valid=False
   {"incident_id":30939,"severity":"sev3","affected_services":["topic target capacity", ... "commit"},{"at":38457}]}

closecost  tokens=160  parses=True  schema valid=True
   {"incident_id":30939,"severity":"sev3","affected_services":["topic target capacity", ... "commit"},{"at":38457,"note":"interval dashboard header"}],"root_cause":"","status":"open"}

reservation trace, last steps before the decoder lands the document
  step          token       left close cost
   144           '57'         17         13  kept
   145           ',"'         16         12  kept
   146         'note'         15         11  kept
   147          '":"'         14         10  kept
   148     'interval'         13         10  kept
   149   ' dashboard'         12         10  kept
   150      ' header'         11         10  kept
   151     ' network'         10         10  refused

closing sequence: 10 tokens  '"}],"root_cause":"","status":"open"}'
```

The last row is the mechanism in one line: with 10 tokens left and a closing
cost of 10, accepting one more word of the note would have made the document
impossible to finish, so the decoder stops writing content and lands it instead.
The repair baseline, given the same stream, produced `{"at":38457}` with no
note, no root cause and no status.

## Scope

The schema subset is objects with a fixed property order and required or
optional members, arrays with item bounds, strings with an optional enum,
integers, numbers, booleans and null. Objects are closed and property order
follows the schema, the same convention grammar constrained decoders use.
Unicode escapes and exponent notation in numbers are outside the subset. The
content source in `closecost/generator.py` stands in for a model: it produces
schema valid documents with model like value lengths from a seeded generator, so
the benchmark is reproducible without a GPU. Swapping it for a real model
changes the document length distribution, not the guarantee, which is a property
of the decoder.
