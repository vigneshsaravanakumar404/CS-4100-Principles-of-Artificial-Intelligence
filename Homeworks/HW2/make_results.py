import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

num_episodes = 200000
decay_rate = 0.99995
ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'FIGHT', 'HIDE', 'HEAL', 'WAIT']
WINDOW_SPACE = 9 ** 9

Q_table = pickle.load(open('Q_table.pickle', 'rb'))
train = pickle.load(open('training_stats.pickle', 'rb'))
ev = pickle.load(open('eval_stats.pickle', 'rb'))
visits = train['state_visits']

groups = {'Heal cell': lambda s: ((s % WINDOW_SPACE) // 9 ** 4) % 9 in (2, 6)}
for g in range(1, 5):
	groups[f'Guard G{g}'] = (lambda g: lambda s: (s // WINDOW_SPACE) % 5 == g)(g)

table = []
for pred in groups.values():
	states = [s for s in Q_table if pred(s) and visits.get(s, 0) > 0]
	w = np.array([visits[s] for s in states], dtype=float)
	q = np.array([Q_table[s] for s in states])
	table.append((w[:, None] * q).sum(0) / w.sum())

with PdfPages('results.pdf') as pdf:
	fig = plt.figure(figsize=(8.5, 11))
	text = (
		'Homework 2 Results\n\n'
		f"Decay rate: {decay_rate}\n"
		f"Number of training episodes: {num_episodes}\n"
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

	fig, ax = plt.subplots(figsize=(11, 6.5))
	ax.plot(train['episode_rewards'], ',')
	ax.set_title('Reward per Training Episode')
	ax.set_xlabel('Episode'); ax.set_ylabel('Total reward')
	fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
