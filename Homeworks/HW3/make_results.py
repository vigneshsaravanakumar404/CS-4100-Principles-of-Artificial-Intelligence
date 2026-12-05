import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Makes the figures used in results.tex from the saved results, and prints the numbers that go in the tables.

NAMES = {'mlp': 'Feed-forward (MLP)', 'small_cnn': 'Small CNN', 'deep_cnn': 'Deep CNN'}
SEEDS = [0, 1, 2]

runs = {m: [json.load(open(f'results/{m}_s{s}.json')) for s in SEEDS] for m in NAMES}


def loss_plot(m):
	fig, ax = plt.subplots(figsize=(6, 3.3))
	for r in runs[m]:
		h = r['history']
		ax.plot([e['epoch'] for e in h], [e['train_loss'] for e in h], marker='o', markersize=2.5, lw=1.2,
		        label=f"seed {r['seed']} ({r['test_acc'] * 100:.1f}% test)")
	ax.set_xlabel('Epoch')
	ax.set_ylabel('Loss over full training set')
	ax.set_title(NAMES[m] + ' training loss after each epoch')
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig(f'results/{m}_loss_all.png', dpi=200)
	plt.close(fig)


def compare_plot():
	fig, ax = plt.subplots(figsize=(6, 3.3))
	for m in NAMES:
		h = runs[m][0]['history']
		ax.plot([e['epoch'] for e in h], [e['train_loss'] for e in h], marker='o', markersize=2.5, lw=1.2, label=NAMES[m])
	ax.set_xlabel('Epoch')
	ax.set_ylabel('Loss over full training set')
	ax.set_title('Training loss of all three networks (seed 0)')
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig('results/compare_loss.png', dpi=200)
	plt.close(fig)


for m in NAMES:
	loss_plot(m)
	r0 = runs[m][0]
	a = np.array([r['test_acc'] for r in runs[m]]) * 100
	print(f"{NAMES[m]}  params {r0['params']:,}  epochs {[len(r['history']) for r in runs[m]]}  "
	      f"tested epoch {[r['final_epoch'] for r in runs[m]]}  acc {a.round(2)}  mean {a.mean():.2f}  std {a.std():.2f}")
	print('   right', r0['right'], ' wrong', r0['wrong'])
	print('   per class', {c: round(np.mean([r['per_class'][c] for r in runs[m]]) * 100, 1) for c in r0['per_class']})
compare_plot()
