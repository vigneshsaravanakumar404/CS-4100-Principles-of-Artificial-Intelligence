import argparse
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------- Networks ----------------

class MLP(nn.Module):
	# Feed-forward only. 3072 -> 1024 -> 512 -> 256 -> 10
	def __init__(self):
		super().__init__()
		self.net = nn.Sequential(
			nn.Flatten(),
			nn.Linear(3 * 32 * 32, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.3),
			nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
			nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
			nn.Linear(256, 10),
		)

	def forward(self, x):
		return self.net(x)


class SmallCNN(nn.Module):
	# Two conv layers, each followed by max pooling, then one hidden fully connected layer.
	def __init__(self):
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv2d(3, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),   # 32x16x16
			nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),  # 64x8x8
		)
		self.classifier = nn.Sequential(
			nn.Flatten(),
			nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.5),
			nn.Linear(512, 10),
		)

	def forward(self, x):
		return self.classifier(self.features(x))


def conv_block(c_in, c_out):
	return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]


class DeepCNN(nn.Module):
	# VGG style. Three stages of two 3x3 conv layers with batch norm, max pooling after each stage.
	def __init__(self):
		super().__init__()
		self.features = nn.Sequential(
			*conv_block(3, 64), *conv_block(64, 64), nn.MaxPool2d(2), nn.Dropout(0.1),       # 64x16x16
			*conv_block(64, 128), *conv_block(128, 128), nn.MaxPool2d(2), nn.Dropout(0.2),   # 128x8x8
			*conv_block(128, 256), *conv_block(256, 256), nn.MaxPool2d(2), nn.Dropout(0.3),  # 256x4x4
		)
		self.classifier = nn.Sequential(
			nn.Flatten(),
			nn.Linear(256 * 4 * 4, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.5),
			nn.Linear(512, 10),
		)

	def forward(self, x):
		return self.classifier(self.features(x))


MODELS = {'mlp': MLP, 'small_cnn': SmallCNN, 'deep_cnn': DeepCNN}


# ---------------- Data ----------------

def load_split(train):
	# Images as a uint8 tensor of shape (N, 3, 32, 32). Each image is 32x32 with 3 color channels.
	ds = torchvision.datasets.CIFAR10('data', train=train, download=True)
	return TensorDataset(torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(ds.targets))


def get_loaders(batch_size=64):
	# The PIL transforms in torchvision are slow on Windows, so the loaders hand out raw uint8
	# minibatches and the scaling / augmentation happens on the GPU in prep().
	train, test = load_split(True), load_split(False)
	return (DataLoader(train, batch_size=batch_size, shuffle=True),
	        DataLoader(train, batch_size=500, shuffle=False),
	        DataLoader(test, batch_size=500, shuffle=False))


_mean = torch.tensor(MEAN, device=DEVICE).view(1, 3, 1, 1)
_std = torch.tensor(STD, device=DEVICE).view(1, 3, 1, 1)


def prep(x, augment=False):
	# uint8 batch -> normalized float batch on the GPU.
	# augment = random crop with 4 pixels of zero padding + random horizontal flip.
	x = x.to(DEVICE, non_blocking=True).float() / 255
	if augment:
		b = x.shape[0]
		flip = torch.rand(b, device=DEVICE) < 0.5
		x = torch.where(flip.view(b, 1, 1, 1), x.flip(3), x)
		x = F.pad(x, (4, 4, 4, 4))
		dy, dx = torch.randint(0, 9, (2, b), device=DEVICE)
		r = torch.arange(32, device=DEVICE)
		rows = (dy[:, None] + r)[:, None, :, None]
		cols = (dx[:, None] + r)[:, None, None, :]
		x = x[torch.arange(b, device=DEVICE)[:, None, None, None], torch.arange(3, device=DEVICE)[None, :, None, None], rows, cols]
	return (x - _mean) / _std


# ---------------- Training ----------------

def evaluate(model, loader, loss_fn):
	# Loss and accuracy over a whole data set in eval / no gradient mode.
	model.eval()
	total_loss, correct, n = 0.0, 0, 0
	with torch.no_grad():
		for x, y in loader:
			x, y = prep(x), y.to(DEVICE)
			out = model(x)
			total_loss += loss_fn(out, y).item() * len(y)
			correct += (out.argmax(1) == y).sum().item()
			n += len(y)
	return total_loss / n, correct / n


def train(name, seed, args):
	torch.manual_seed(seed)
	np.random.seed(seed)
	run = f'{name}_s{seed}'
	os.makedirs('checkpoints', exist_ok=True)
	os.makedirs('results', exist_ok=True)

	train_loader, train_eval_loader, _ = get_loaders(args.batch_size)
	model = MODELS[name]().to(DEVICE)
	loss_fn = nn.CrossEntropyLoss()
	opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
	sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epochs)

	history = []
	prev_loss = float('inf')
	stop_reason = 'max epochs'
	start = time.time()
	for epoch in range(1, args.max_epochs + 1):
		model.train()
		for x, y in train_loader:
			x, y = prep(x, augment=True), y.to(DEVICE)
			opt.zero_grad()
			loss_fn(model(x), y).backward()
			opt.step()
		sched.step()

		# Loss over the entire (unaugmented) training set, model in eval mode.
		loss, acc = evaluate(model, train_eval_loader, loss_fn)
		history.append({'epoch': epoch, 'train_loss': loss, 'train_acc': acc, 'time': time.time() - start})
		print(f'[{run}] epoch {epoch:3d}  train loss {loss:.4f}  train acc {acc:.4f}  {time.time() - start:.0f}s', flush=True)
		torch.save(model.state_dict(), f'checkpoints/{run}_epoch{epoch}.pt')
		if epoch > 2 and os.path.exists(f'checkpoints/{run}_epoch{epoch - 2}.pt'):
			os.remove(f'checkpoints/{run}_epoch{epoch - 2}.pt')

		if loss > prev_loss and epoch > args.min_epochs:
			stop_reason = f'loss increased at epoch {epoch}'
			print(f'[{run}] training loss went up ({prev_loss:.4f} -> {loss:.4f}), stopping', flush=True)
			break
		prev_loss = loss

	# If we stopped because loss went up, keep the previous epoch's weights (the lower loss).
	final_epoch = epoch - 1 if stop_reason.startswith('loss') else epoch
	model.load_state_dict(torch.load(f'checkpoints/{run}_epoch{final_epoch}.pt'))
	torch.save(model.state_dict(), f'checkpoints/{run}_final.pt')
	info = {'model': name, 'seed': seed, 'history': history, 'stop_reason': stop_reason, 'final_epoch': final_epoch,
	        'params': sum(p.numel() for p in model.parameters()), 'args': vars(args)}
	json.dump(info, open(f'results/{run}_train.json', 'w'), indent=1)
	return model


# ---------------- Testing ----------------

def test(name, seed, args):
	run = f'{name}_s{seed}'
	_, _, test_loader = get_loaders(args.batch_size)
	model = MODELS[name]().to(DEVICE)
	model.load_state_dict(torch.load(f'checkpoints/{run}_final.pt'))
	model.eval()

	preds, labels, images = [], [], []
	with torch.no_grad():
		for x, y in test_loader:
			preds.append(model(prep(x)).argmax(1).cpu())
			labels.append(y)
			images.append(x)
	preds, labels, images = torch.cat(preds), torch.cat(labels), torch.cat(images)
	acc = (preds == labels).float().mean().item()
	per_class = {CLASSES[c]: (preds[labels == c] == c).float().mean().item() for c in range(10)}
	print(f'[{run}] test accuracy {acc:.4f}', flush=True)

	# One correctly classified and one misclassified test image (first of each, so it is reproducible).
	right = (preds == labels).nonzero()[0].item()
	wrong = (preds != labels).nonzero()[0].item()
	fig, axes = plt.subplots(1, 2, figsize=(6, 3.9))
	for ax, i, title in [(axes[0], right, 'Correct'), (axes[1], wrong, 'Incorrect')]:
		ax.imshow(images[i].permute(1, 2, 0).numpy(), interpolation='nearest')
		ax.set_title(f'{title} (test image {i})\nTrue: {CLASSES[labels[i]]}\nPredicted: {CLASSES[preds[i]]}', fontsize=9)
		ax.axis('off')
	fig.tight_layout()
	fig.savefig(f'results/{run}_examples.png', dpi=200)
	plt.close(fig)

	# Training loss after each epoch.
	info = json.load(open(f'results/{run}_train.json'))
	ep = [h['epoch'] for h in info['history']]
	fig, ax = plt.subplots(figsize=(6, 3.6))
	ax.plot(ep, [h['train_loss'] for h in info['history']], marker='o', markersize=3)
	ax.set_xlabel('Epoch')
	ax.set_ylabel('Training loss (full training set)')
	ax.set_title(f'{name} training loss')
	ax.grid(alpha=0.3)
	fig.tight_layout()
	fig.savefig(f'results/{run}_loss.png', dpi=200)
	plt.close(fig)

	# Confusion matrix for the analysis.
	conf = torch.zeros(10, 10, dtype=torch.long)
	for t, p in zip(labels, preds):
		conf[t, p] += 1

	info.update({'test_acc': acc, 'per_class': per_class, 'confusion': conf.tolist(),
	             'right': {'index': right, 'true': CLASSES[labels[right]], 'pred': CLASSES[preds[right]]},
	             'wrong': {'index': wrong, 'true': CLASSES[labels[wrong]], 'pred': CLASSES[preds[wrong]]}})
	json.dump(info, open(f'results/{run}.json', 'w'), indent=1)
	return acc


if __name__ == '__main__':
	p = argparse.ArgumentParser()
	p.add_argument('--model', default='all', choices=['all'] + list(MODELS))
	p.add_argument('--seeds', type=int, nargs='+', default=[0])
	p.add_argument('--batch_size', type=int, default=64)
	p.add_argument('--lr', type=float, default=0.02)
	p.add_argument('--min_epochs', type=int, default=10)
	p.add_argument('--max_epochs', type=int, default=50)
	p.add_argument('--test_only', action='store_true')
	args = p.parse_args()

	print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else '')
	names = list(MODELS) if args.model == 'all' else [args.model]
	for seed in args.seeds:
		for name in names:
			if not args.test_only:
				train(name, seed, args)
			test(name, seed, args)
