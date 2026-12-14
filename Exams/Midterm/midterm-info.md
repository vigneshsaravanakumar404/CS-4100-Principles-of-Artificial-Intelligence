# Midterm 1 (Quiz 1): everything from Canvas

Pulled from Canvas on 2026-11-09. Sources: the Test Prep folder, announcements, the Schedule page,
the syllabus, and lecture slides 0, 8, 9, 10 and 13.

## Logistics
- Date: Monday, October 19, in class, full 100 minutes (Schedule page, syllabus, lecture 8)
- Paper exam, bring a pencil
- Closed book. No books, notes or devices
- One page "cheat sheet" allowed, with any notes or formulas
- Missed it: contact Prof. Sloan right away. No contact within 24 hours means a 0
- Worth 50 points on Canvas. Exams are 30% of the grade, midterm and final weighted equally

## Rules for the cheat sheet (lecture 9)
- Put useful definitions and formulas on it
- Any relevant vocabulary can go on it
- No code or pseudocode on the exam, but know how to use each algorithm

## Question types (prep doc)
- Problem solving: run an algorithm or do a calculation like the ones in class. All math is doable by hand
- Short answer: conceptual, how/when/why to use an approach
- Some questions ask you to explain your answer, so read every question
- No code. Nothing that wasn't covered in lecture

## For every algorithm, know (lecture 9)
- How to run it on a small example
- When to use it
- Its main advantages and disadvantages
- Its vocabulary

## Scope
Everything covered in lecture through Wednesday, October 14 (lectures 0 to 9). Full topic list from the prep doc:

**Agents**
- What an agent is, what a rational agent is
- Task environments and defining one with PEAS
- Types of task environments
- Types of agents (reflex, model-based, goal-based, utility-based)

**Search**
- What a search problem is
- Uninformed search: BFS, DFS, UCS
- Informed search: Greedy and A*
- How to evaluate search algorithms
- Benefits and downsides of each
- What an admissible heuristic is and how to create one

**Local search**
- What local search is
- Hill climbing
- The state space landscape and where hill climbing gets stuck
- Beam search
- Simulated annealing

**Genetic algorithms**
- How they work
- Crossover and mutation
- Designing a GA for a new problem
- Schemas

**Adversarial search**
- Minimax
- How/when to use alpha-beta pruning
- Heuristic minimax

**Probability / Bayes**
- Basics: probability distributions, expected value
- Bayes' theorem and how to use it
- Independence and conditional independence
- Naive Bayes and how to run it
- Naive Bayes for text classification
- Laplace smoothing

## Practice problems
See [midtermprep.pdf](midtermprep.pdf) and [midtermprepsolutions.pdf](midtermprepsolutions.pdf)
(same as the .docx files in the Canvas Test Prep folder). They cover a BFS and A* trace on a tree,
n-queens hill climbing, GA crossover and schemas, and independence on a die-roll problem.

Things the solutions show about grading:
- A* trace: expand in order of g + h, stop once nothing left in the frontier has priority at or below the goal's
- BFS vs DFS: BFS finds the shallowest solution. DFS uses linear space, BFS uses exponential space
- Hill climbing: only strictly better moves are legal. The fix for local maxima is simulated annealing
- Independence: P(A, B) = P(A) * P(B | A)

## Afterward
- Graded 2026-11-01. Score 42/50
- Regrade requests were open for one week from Nov 2 (lecture 13)
