import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from report_text import ARCH, COMPARISON, INTRO

NAMES = {'mlp': 'Network 1. Feed-forward (MLP)', 'small_cnn': 'Network 2. Small CNN', 'deep_cnn': 'Network 3. Deep CNN'}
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
	ax.set_title(NAMES[m].split('. ')[1] + ' training loss after each epoch')
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig(f'results/{m}_loss_all.png', dpi=200)
	plt.close(fig)


def compare_plot():
	fig, ax = plt.subplots(figsize=(6, 3.3))
	for m in NAMES:
		h = runs[m][0]['history']
		ax.plot([e['epoch'] for e in h], [e['train_loss'] for e in h], marker='o', markersize=2.5, lw=1.2,
		        label=NAMES[m].split('. ')[1])
	ax.set_xlabel('Epoch')
	ax.set_ylabel('Loss over full training set')
	ax.set_title('Training loss of all three networks (seed 0)')
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig('results/compare_loss.png', dpi=200)
	plt.close(fig)


styles = getSampleStyleSheet()
body = ParagraphStyle('body', parent=styles['BodyText'], fontSize=10.5, leading=14, spaceAfter=6)
cap = ParagraphStyle('cap', parent=body, fontSize=9, alignment=TA_CENTER, textColor='#444444')
h1, h2 = styles['Title'], styles['Heading2']


def table(rows, widths):
	t = Table(rows, colWidths=widths)
	t.setStyle(TableStyle([
		('FONT', (0, 0), (-1, 0), 'Helvetica-Bold', 9), ('FONT', (0, 1), (-1, -1), 'Helvetica', 9),
		('GRID', (0, 0), (-1, -1), 0.4, '#999999'), ('BACKGROUND', (0, 0), (-1, 0), '#e8e8e8'),
		('ALIGN', (1, 0), (-1, -1), 'CENTER'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
	]))
	return t


def acc_stats(m):
	a = np.array([r['test_acc'] for r in runs[m]]) * 100
	return a, a.mean(), a.std()


story = [Paragraph('Homework 3 Results', h1)]
story += [Paragraph(p, body) for p in INTRO]

for m in NAMES:
	loss_plot(m)
	r0 = runs[m][0]
	a, mean, std = acc_stats(m)
	story += [PageBreak(), Paragraph(NAMES[m], h2)]
	story += [Paragraph(p, body) for p in ARCH[m]]
	story.append(Paragraph(
		f"<b>The test accuracy is {r0['test_acc'] * 100:.2f}%</b> for the seed 0 model. "
		f"Over three seeds the accuracy was {', '.join(f'{x:.2f}%' for x in a)}, "
		f"so the mean is {mean:.2f}% with a standard deviation of {std:.2f}%.", body))
	story.append(Paragraph(
		f"Trainable parameters {r0['params']:,}. Seed 0 trained for {len(r0['history'])} epochs "
		f"({r0['stop_reason']}) and the model from epoch {r0['final_epoch']} was tested.", body))
	story.append(Image(f'results/{m}_loss_all.png', width=5.4 * inch, height=2.97 * inch))
	story.append(Paragraph('Training loss over the whole training set after each epoch, measured in eval mode.', cap))
	story.append(Image(f'results/{m}_s0_examples.png', width=4.0 * inch, height=2.6 * inch))
	story.append(Paragraph(
		f"Seed 0 model. Left is test image {r0['right']['index']}, true label {r0['right']['true']}, predicted "
		f"{r0['right']['pred']}. Right is test image {r0['wrong']['index']}, true label {r0['wrong']['true']}, "
		f"predicted {r0['wrong']['pred']}.", cap))

compare_plot()
story += [PageBreak(), Paragraph('Comparison', h2)]
rows = [['Network', 'Params', 'Epochs (seed 0)', 'Test acc (seed 0)', 'Test acc (mean ± std, 3 seeds)']]
for m in NAMES:
	a, mean, std = acc_stats(m)
	r0 = runs[m][0]
	rows.append([NAMES[m].split('. ')[1], f"{r0['params']:,}", str(len(r0['history'])),
	             f"{r0['test_acc'] * 100:.2f}%", f'{mean:.2f}% ± {std:.2f}%'])
story += [table(rows, [1.4 * inch, 0.9 * inch, 1.0 * inch, 1.1 * inch, 1.9 * inch]), Spacer(1, 8)]

classes = list(runs['mlp'][0]['per_class'])
rows = [['Class'] + [NAMES[m].split('. ')[1] for m in NAMES]]
for c in classes:
	rows.append([c] + [f"{np.mean([r['per_class'][c] for r in runs[m]]) * 100:.1f}%" for m in NAMES])
story += [Paragraph('Per class test accuracy, averaged over the three seeds.', cap),
          table(rows, [1.3 * inch] + [1.4 * inch] * 3), Spacer(1, 8)]
story += [Paragraph(p, body) for p in COMPARISON]
story.append(Image('results/compare_loss.png', width=6 * inch, height=3.3 * inch))

SimpleDocTemplate('results.pdf', pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                  topMargin=0.8 * inch, bottomMargin=0.8 * inch, title='Homework 3 Results').build(story)
print('wrote results.pdf')
