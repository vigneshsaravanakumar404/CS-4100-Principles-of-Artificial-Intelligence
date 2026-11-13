'''
Builds results.pdf from Q_table.pickle, training_stats.pickle (written by `python3 Q_learning.py train`)
and eval_stats.pickle (written by `python3 Q_learning.py`).
'''
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'FIGHT', 'HIDE', 'HEAL', 'WAIT']
WINDOW_SPACE = 9 ** 9

Q_table = pickle.load(open('Q_table.pickle', 'rb'))
train = pickle.load(open('training_stats.pickle', 'rb'))
ev = pickle.load(open('eval_stats.pickle', 'rb'))
visits = train['state_visits']

def center_cell(state):
	# Center cell (dx=0, dy=0) is the 5th base-9 digit (index 4) of the window hash
	return ((state % WINDOW_SPACE) // 9 ** 4) % 9

def guard_index(state):
	return (state // WINDOW_SPACE) % 5

# Weighted (by training visit count) average Q-values for the 5 critical state groups
groups = {'Heal cell': lambda s: center_cell(s) in (2, 6)}
for g in range(1, 5):
	groups[f'Guard G{g}'] = (lambda g: lambda s: guard_index(s) == g)(g)

table, counts = [], []
for name, pred in groups.items():
	states = [s for s in Q_table if pred(s) and visits.get(s, 0) > 0]
	w = np.array([visits[s] for s in states], dtype=float)
	q = np.array([Q_table[s] for s in states])
	table.append((w[:, None] * q).sum(0) / w.sum())
	counts.append((len(states), int(w.sum())))
table = np.array(table)

with PdfPages('results.pdf') as pdf:
	# Page 1: summary statistics + Q-table summary
	fig = plt.figure(figsize=(8.5, 11))
	fig.text(0.5, 0.95, 'Homework 2: Q-Learning Results (Escape the Castle)', ha='center', fontsize=15, weight='bold')
	lines = [
		('Number of training episodes', f"{train['num_episodes']:,}"),
		('Epsilon decay rate', f"{train['decay_rate']}  (epsilon starts at 1, gamma = 0.9)"),
		('Average episode length (10,000 eval episodes)', f"{ev['avg_length']:.2f} steps"),
		('Average reward (10,000 eval episodes)', f"{ev['avg_reward']:.2f}"),
		('Unique states in final Q-table', f"{ev['num_states']:,}"),
		('Unique states seen in evaluation but not in Q-table', f"{ev['num_unseen_states']:,}"),
		('Actions taken from those unseen states',
		 f"{ev['unseen_actions']:,} / {ev['total_actions']:,}  ({ev['pct_unseen']:.3f}%)"),
	]
	y = 0.88
	for k, v in lines:
		fig.text(0.08, y, k + ':', fontsize=10.5, weight='bold')
		fig.text(0.62, y, v, fontsize=10.5)
		y -= 0.035

	fig.text(0.5, 0.58, 'Q-table summary: visit-weighted average Q-value per action', ha='center', fontsize=12, weight='bold')
	ax = fig.add_axes([0.15, 0.33, 0.82, 0.22]); ax.axis('off')
	cell_text = [[f'{v:,.1f}' for v in row] for row in table]
	row_labels = list(groups.keys())
	tbl = ax.table(cellText=cell_text, rowLabels=row_labels, colLabels=ACTIONS, loc='center', cellLoc='center')
	tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.8)
	for i, row in enumerate(table):  # highlight the best action in each row
		tbl[(i + 1, int(np.argmax(row)))].set_facecolor('#c8e6c9')
	notes = ('Rows: "Heal cell" = all states where the agent stands on the heal cell; "Guard Gk" = all states where the\n'
	         'agent shares a cell with guard Gk. Each entry averages Q(s, a) over the matching states in the Q-table,\n'
	         'weighted by how many times each state was encountered during training. Green = highest value in row.\n'
	         'Note: in a guard cell only FIGHT/HIDE are legal; an illegal action leaves the agent in place (-5), so its\n'
	         'value tracks -5 + 0.9*max Q(s), which is why those columns sit close to the best legal action.\n\n'
	         + '\n'.join(f'{n}: {c[0]:,} distinct states, {c[1]:,} total training visits' for n, c in zip(row_labels, counts)))
	fig.text(0.08, 0.13, notes, fontsize=8.5, va='bottom')
	pdf.savefig(fig); plt.close(fig)

	# Page 2: training reward curve
	r = np.array(train['episode_rewards'], dtype=float)
	win = 1000
	ma = np.convolve(r, np.ones(win) / win, mode='valid')
	fig, ax = plt.subplots(figsize=(11, 6.5))
	ax.plot(np.arange(1, len(r) + 1), r, ',', color='tab:blue', alpha=0.25, label='Episode reward')
	ax.plot(np.arange(win, len(r) + 1), ma, color='tab:red', lw=2, label=f'{win}-episode moving average')
	ax.set_title('Total Reward per Training Episode', fontsize=14, weight='bold')
	ax.set_xlabel('Training episode'); ax.set_ylabel('Total episode reward')
	ax.grid(alpha=0.3); ax.legend(loc='lower right', markerscale=20)
	fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

print('Wrote results.pdf')
print('Q summary:\n', np.round(table, 1))
