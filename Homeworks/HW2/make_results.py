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

table = []
for name, pred in groups.items():
	states = [s for s in Q_table if pred(s) and visits.get(s, 0) > 0]
	w = np.array([visits[s] for s in states], dtype=float)
	q = np.array([Q_table[s] for s in states])
	table.append((w[:, None] * q).sum(0) / w.sum())
table = np.array(table)

with PdfPages('results.pdf') as pdf:
	# Page 1: results and Q-table summary
	fig = plt.figure(figsize=(8.5, 11))
	text = (
		'Homework 2 Results\n\n'
		f"Decay rate: {train['decay_rate']}\n"
		f"Number of training episodes: {train['num_episodes']}\n"
		f"Average episode length (10,000 evaluation episodes): {ev['avg_length']:.2f}\n"
		f"Average reward (10,000 evaluation episodes): {ev['avg_reward']:.2f}\n"
		f"Number of unique states in Q-table: {ev['num_states']}\n"
		f"Unique states encountered during evaluation not in Q-table: {ev['num_unseen_states']}\n"
		f"Percentage of actions taken from those states: {ev['pct_unseen']:.3f}%\n\n"
		'Q-table summary (weighted average Q-values, weighted by training visits):'
	)
	fig.text(0.08, 0.92, text, fontsize=11, va='top')
	ax = fig.add_axes([0.15, 0.53, 0.8, 0.18]); ax.axis('off')
	tbl = ax.table(cellText=[[f'{v:.1f}' for v in row] for row in table],
	               rowLabels=list(groups.keys()), colLabels=ACTIONS, loc='center', cellLoc='center')
	tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.6)
	pdf.savefig(fig); plt.close(fig)

	# Page 2: training rewards
	r = np.array(train['episode_rewards'], dtype=float)
	win = 1000
	ma = np.convolve(r, np.ones(win) / win, mode='valid')
	fig, ax = plt.subplots(figsize=(11, 6.5))
	ax.plot(np.arange(1, len(r) + 1), r, ',', alpha=0.3, label='Episode reward')
	ax.plot(np.arange(win, len(r) + 1), ma, color='red', label=f'{win}-episode moving average')
	ax.set_title('Reward per Training Episode')
	ax.set_xlabel('Episode'); ax.set_ylabel('Total reward')
	ax.legend(loc='lower right', markerscale=20)
	fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

print('Wrote results.pdf')
print('Q summary:\n', np.round(table, 1))
