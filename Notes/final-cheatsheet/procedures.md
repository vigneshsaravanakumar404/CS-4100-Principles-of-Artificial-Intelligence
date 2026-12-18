---
title: "CS 4100 Final: Exact Procedures"
geometry: margin=0.7in
fontsize: 12pt
---

# 1. HMM: chance of a specific story

**You'll see:** "P(On Time, Happy)" or "P(On Time, Late, Very Late)"

1. Write the story day by day. Each item in the list is the next day. P(On Time, Late, Very Late) = day 1 On Time, day 2 Late, day 3 Very Late.
2. Day 1 = the start probability of that train (given in the question).
3. For each next day, multiply by the **solid arrow** from yesterday's train to today's train.
4. Only if a mood is given for a day, also multiply by the **dotted arrow** from that day's train to that mood.
5. Multiply everything together.

**Example:** P(On Time, Late, Very Late), start On Time = 0.5

- Day 1, On Time: 0.5
- On Time → Late arrow: 0.1
- Late → Very Late arrow: 0.4
- No moods, so no dotted arrows.
- 0.5 × 0.1 × 0.4 = **0.02**

**Example:** P(On Time, Happy), start On Time = 0.5

- Day 1, On Time: 0.5
- On Time → Happy (dotted): 0.9
- 0.5 × 0.9 = **0.45**
- Why: of 100 days, 50 are On Time, and she's Happy on 90% of those = 45 days.

# 2. HMM: chance of a mood sequence (trains unknown), the forward algorithm

**You'll see:** "P(Sad, Happy)" with no trains given

1. Make one row per train (OT, L, VL) and one column per day.
2. **Day 1 column:** for each train, start × chance of that day's mood.
3. **Every next column:** for each train X:
    a. For each train yesterday: yesterday's box × arrow from that train **into** X.
    b. Add those three numbers.
    c. Multiply by X's chance of today's mood.
4. Answer = add up the last column.

**Example:** P(Sad, Happy), start OT 0.4, L 0.4, VL 0.2

Day 1 (Sad):

- OT: 0.4 × 0.1 = 0.04
- L: 0.4 × 0.5 = 0.2
- VL: 0.2 × 0.6 = 0.12

Day 2 (Happy), On Time box:

- from OT: 0.04 × 0.8 = 0.032
- from L: 0.2 × 0.4 = 0.08
- from VL: 0.12 × 0.6 = 0.072
- add: 0.184
- × Happy given OT (0.9) = **0.1656**

Day 2, Late box: (0.04 × 0.1 + 0.2 × 0.2 + 0.12 × 0.3) = 0.08, × 0.5 = **0.04**

Day 2, Very Late box: (0.04 × 0.1 + 0.2 × 0.4 + 0.12 × 0.1) = 0.096, × 0.4 = **0.0384**

**Answer:** 0.1656 + 0.04 + 0.0384 = **0.244**

# 3. HMM: "which trains most likely happened?"

1. Write: **"Viterbi algorithm."**
2. Explain: "It finds the most likely sequence of hidden states given the observations, using the same table as forward but keeping the maximum instead of the sum."
3. Only if they make you run it: do the forward table, but in step 3b keep the **biggest** of the three instead of adding, and write which yesterday train it came from. At the end, start at the biggest box in the last column and follow the "came from" notes backward.

# 4. Markov: stable state (2 states)

**You'll see:** "long run" or "stable state"

1. Let S = share of time in state 1, R = share in state 2.
2. Write: S × (chance 1→2) = R × (chance 2→1).
3. Write: S + R = 1.
4. Solve.

**Example:** sun→rain 0.2, rain→sun 0.6

- 0.2S = 0.6R, so S = 3R
- 3R + R = 1, so R = 1/4, S = 3/4
- **Sun 3/4, rain 1/4**

# 5. Q-learning update

**You'll see:** "what is the new Q", or "is Q positive/negative/zero"

1. Write down 4 things:
    - old = current Q(state, move). If not given, 0.
    - r = the reward from this move.
    - α (learning rate), γ (discount). If γ isn't given, use 1.
    - best next = the biggest Q in the new state. If the new state was never visited or the game ended, best next = **0**.
2. target = r + γ × best next
3. new = old + α × (target − old)

**Example (prep doc Pacman):** ate a dot, new unexplored state

- old = 0, r = positive (say +10), best next = 0
- target = 10
- new = 0 + α × (10 − 0) = 10α
- **Positive.** Why: "Q started at 0, the new state is unexplored so its Q is 0, and the reward was positive, so Q = α·r > 0."

**Example:** α = 0.5, old = 2, caught by ghost r = −500, game over

- best next = 0 (game over)
- target = −500
- new = 2 + 0.5 × (−500 − 2) = 2 − 251 = **−249**

**Shortcut:** after the first step from all zeros, Q has the same sign as the reward.

# 6. "Early in training, how likely is a random/bad move?"

1. Say: "With ε-greedy, the agent picks a random move with probability ε, otherwise the best move."
2. Say: "ε starts near 1 and shrinks over training."
3. Early answer: **very likely**, because ε ≈ 1 so almost every move is random, and all Q values are still about 0.
4. Late answer: **unlikely**, because ε is small, so it almost always picks the best move.

# 7. Design a reward function

Write all four:

- **Big +** for the goal (Pacman: +500 clear level)
- **Medium +** for progress (+10 per dot, +200 eat a ghost)
- **Big −** for failure (−500 caught by a ghost)
- **Small −** per step (−1, so it doesn't wander)

Add the reason: "Progress rewards stay smaller than the goal so it doesn't just farm them."

# 8. Perceptron: classify a point

1. score = w1 × x1 + w2 × x2 + b
2. score > 0 → **positive**. score ≤ 0 → **negative**.

**Example:** w = ⟨1, −1⟩, b = 0, point ⟨2, 3⟩: 1 × 2 + (−1) × 3 + 0 = −1 → **negative**

# 9. Perceptron: does it update?

1. Classify the point (procedure 8).
2. Compare with the real label. If they match, **no update**. Done.
3. If wrong and the real label is **+**: new w = w + point, new b = b + 1.
4. If wrong and the real label is **−**: new w = w − point, new b = b − 1.

**Example:** ⟨2, 3⟩ is really positive, but it predicted negative, so it's wrong.

- w = ⟨1, −1⟩ + ⟨2, 3⟩ = **⟨3, 2⟩**
- b = 0 + 1 = **1**

# 10. Perceptron: which dataset works?

1. Ask yourself: can ONE straight line put all + on one side and all − on the other?
2. Yes → it works ("linearly separable"). No (+ surrounded by −, or a checkerboard/XOR pattern) → it can't.
3. Write: "A perceptron can only draw one straight line."

# 11. Neural network forward pass

1. For hidden unit 1: multiply each input by the weight on its arrow into h1, then add (+ bias if given).
2. Apply ReLU: if negative → 0, if positive → keep it.
3. Repeat for h2, h3, and so on.
4. Output: multiply each hidden value by the weight on its arrow to the output, then add.
5. Regression → that's the answer (no ReLU on the output).

**Example:** x1 = 2, x2 = 3

- h1 = 1×2 + 1×3 = 5 → ReLU → **5**
- h2 = (−1)×2 + 2×3 = 4 → ReLU → **4**
- output = 1×5 + (−1)×4 = **1**

**Example:** x1 = 1, x2 = −2

- h1 = 1×1 + 1×(−2) = −1 → ReLU → **0**
- h2 = (−1)×1 + 2×(−2) = −5 → ReLU → **0**
- output = 1×0 + (−1)×0 = **0**

# 12. Change the output layer

- **Regression (predict a number):** 1 output unit, no activation, squared-error loss.
- **Binary (yes/no):** 1 output unit with **sigmoid** (gives 0–1 = probability; say yes if ≥ 0.5), cross-entropy loss.
- **Multiclass (k classes):** k output units with **softmax** (probabilities that add to 1), cross-entropy loss.

# 13. ReLU pros/cons (memorize)

- **Pros:** cheap to compute; no vanishing gradient, so deep nets train fast; the standard choice.
- **Cons:** "dead" units (if the input is always negative, the output is 0 forever and it stops learning; leaky ReLU fixes this); never outputs negatives.

# 14. MDP: value of a state (one Bellman step)

1. Pick one action.
2. For each place that action could land: chance × (reward + γ × that place's value).
3. Add those. That's the action's total.
4. Repeat for every action. The state's value = the biggest total.

**Example:** UP, γ = 0.9, reward −1 per move

- 0.8 to A (value 10): 0.8 × (−1 + 9) = 6.4
- 0.1 to B (value 0): 0.1 × (−1 + 0) = −0.1
- 0.1 into the wall, stays (value 2): 0.1 × (−1 + 1.8) = 0.08
- total = **6.38**

**Value iteration:** start every value at 0, do this for every state each round using last round's values, and repeat until nothing changes.

# 15. Precision / recall

1. TP = the ones it called + that really are +.
2. Precision = TP ÷ (everything it called +)
3. Recall = TP ÷ (everything that really is +)

**Example:** 50 spam; it flagged 40, and 30 of those were spam

- Precision = 30/40 = **0.75**
- Recall = 30/50 = **0.6**

**Which matters:**

- False alarms are costly (spam filter hiding real mail) → **precision**
- Misses are costly (disease, fraud) → **recall**

# 16. Overfitting / underfitting (short answer)

- **Overfit:** great on training data, bad on new data (memorized it). Fix: more data, dropout, early stopping, smaller model.
- **Underfit:** bad on both (too simple). Fix: bigger model, better features, train longer.
- **Why avoid:** the goal is to do well on data it has never seen.

# 17. "How would you change it if…"

- Can't see the state → HMM / POMDP (track probabilities of each state)
- Don't know the transition odds or rewards → reinforcement learning
- Too many states for a Q-table → a neural net predicts Q
- Data can't be split by a line → add a hidden layer (neural net)
- Images → CNN
- Sequences → RNN; long-range memory → LSTM / attention
- Little data → transfer learning
- Overfitting → more data, dropout, early stopping

**Never leave a question blank.** Write the matching procedure's first step even if you're stuck.
