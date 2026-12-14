# Midterm cheat sheet: requested contents

Running list of what goes on the cheat sheet, collected section by section while studying.
The final sheet gets built from this at the end.

**Founding principle:** every exam-style question must be answerable from the sheet alone.
Each topic gets what its question types need:
- Solving questions: step-by-step procedure, stopping/tie-break rules, formula, one tiny worked example
- Conceptual questions: ready-to-use one-liners (pros/cons, when to use, where it fails, fixes)
- Definitions questions: exact wording of the key terms
Requests below are must-haves; anything else needed to meet the principle gets added too.

## Agents
- Short definitions: agent, agent function, rational agent
- PEAS, one line per letter
- Environment types, one line each (observable, agents, deterministic, episodic, static, discrete, known)
- Agent types: reflex, model-based, goal-based, utility-based

## Uninformed search
- Table of BFS, DFS, UCS, depth-limited, iterative deepening, bidirectional:
  frontier, complete, optimal, time, space
- What Prof. Sloan expects: all uninformed search is exponential time;
  DFS is linear space, BFS is exponential; BFS finds the shallowest goal
- Trace convention: a node counts as expanded when popped; break ties left to right

## Informed search (from Q&A)
- g = cost paid so far, h = estimated cost left, f = g + h
- Greedy ranks by h, A* by f, UCS by g
- Admissible: h never overestimates the true remaining cost. That guarantees A* is optimal.
  An inadmissible h still finds a solution, just not necessarily the cheapest.
- Concise "how to build an admissible heuristic" section, with one example:
  relax the problem (drop a rule), then the cost of solving the relaxed problem is admissible.
  Example: 8-puzzle, "tiles can move anywhere" gives h = number of misplaced tiles.
  Also: max of admissible heuristics is admissible; pattern databases.
- UCS: expand the lowest g (cost so far); goal-test when popped; optimal, no heuristic

## Naive Bayes (from Q&A)
- Recipe: count, divide, multiply, compare (Bayes with the denominator dropped)
- "great fun" mini example: raw scores, the zero from an unseen word, then Laplace smoothing (75% positive)

## Layout
- 4 columns, 0.15in margins; font sized to fill both sides (8.9pt as of v2)
