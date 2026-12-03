INTRO = [
	'I trained three networks on CIFAR-10. One is a plain feed-forward network and two use convolutional layers. '
	'All of the code is in cifar.py. make_results.py builds this PDF from the saved results.',
	'The training set has 50,000 images and the test set has 10,000. Each image is a 32 by 32 color image, so it is a '
	'tensor with 3 channels of 32 by 32 pixels. I scaled the pixels to between 0 and 1 and then normalized each channel '
	'with the mean and standard deviation of the training set. A PyTorch DataLoader splits the training set into '
	'shuffled minibatches of 64.',
	'Every network used the same training setup so the comparison is fair. The loss is cross entropy. The optimizer is '
	'SGD with a learning rate of 0.02, Nesterov momentum of 0.9 and weight decay of 0.0005. The learning rate follows a '
	'cosine schedule over 50 epochs. During training each minibatch gets random augmentation. Each image is randomly '
	'shifted by up to 4 pixels and flipped left to right half the time.',
	'After every epoch I put the model in eval mode with no gradients and computed the loss over the entire training '
	'set without augmentation. If that loss went up compared to the last epoch, training stopped. I set a minimum of 10 '
	'epochs before this rule could stop training and a maximum of 50 epochs. When training stopped because the loss '
	'went up, I kept the model from the epoch before, since it had the lower loss. The model was saved after every '
	'epoch. The test set was not used at all until training was done.',
	'I trained each network three times with different random seeds. The loss graphs show all three runs. The example '
	'images come from the seed 0 model. I report the accuracy for seed 0 and also the mean over the three seeds.',
]

ARCH = {
	'mlp': [
		'This network only has fully connected layers. The image is flattened into a vector of 3,072 numbers. It then '
		'goes through three hidden layers of size 1024, 512 and 256. Each hidden layer is a linear layer followed by '
		'batch normalization, ReLU and dropout of 0.3. The output layer maps the 256 values to the 10 classes.',
	],
	'small_cnn': [
		'This is a small convolutional network with two convolutional layers and one hidden fully connected layer. The '
		'first conv layer has 32 filters of size 5 by 5 and the second has 64 filters of size 5 by 5. Each one uses '
		'ReLU and is followed by 2 by 2 max pooling, so the image shrinks from 32 by 32 to 8 by 8. The 64 feature maps '
		'are flattened and go into a fully connected layer of 512 units with ReLU and dropout of 0.5. Then a final '
		'layer gives the 10 class scores. It has no batch normalization.',
	],
	'deep_cnn': [
		'This is a deeper VGG style network with six convolutional layers. They are grouped into three stages. Each '
		'stage has two 3 by 3 conv layers, and each conv layer is followed by batch normalization and ReLU. The stages '
		'have 64, 128 and 256 filters. After each stage there is 2 by 2 max pooling and dropout of 0.1, 0.2 and 0.3. '
		'This takes the image from 32 by 32 down to 4 by 4 with 256 channels. That is flattened into a fully connected '
		'layer of 512 units with batch normalization, ReLU and dropout of 0.5, and then the output layer.',
	],
}

COMPARISON = [
	'The deep CNN performed the best with about 86% test accuracy. The small CNN came second with about 73%. The '
	'feed-forward network was the worst with about 52%. The ranking was the same for every seed, and the spread '
	'between seeds was under one percentage point, so the gaps between the networks are real and not luck.',
	'I think the deep CNN did best because of how much structure it can learn from the image. Conv layers look at '
	'small patches and share the same filters across the whole image, so a feature like an edge or an eye is found '
	'no matter where it is. Stacking six of them lets the later layers combine simple features into bigger shapes '
	'like wheels, legs or faces. Using 3 by 3 filters keeps each layer cheap, so it could go deeper and wider than the '
	'small CNN with only about 1.5 times as many parameters. Batch normalization also made training more stable, so '
	'it reached a much lower training loss in about the same number of epochs. It did best on every single class.',
	'I think the feed-forward network did worst because it throws away the spatial layout of the image. Once the '
	'image is flattened, the network has no idea which pixels are next to each other. A cat on the left and the same '
	'cat on the right look like completely different inputs, so it has to learn every position separately. That is '
	'why it is stuck around 52% even though it has the most parameters of the three, about 3.8 million. Its training '
	'accuracy was only about 53%, almost the same as its test accuracy, so the problem is that it cannot fit the data '
	'well, not that it overfits. It mostly relies on color and overall layout. It did fine on ships, trucks and '
	'frogs, which often have distinctive colors or backgrounds, but it got under 40% on birds, cats, deer and dogs.',
	'All three networks had the most trouble telling cats and dogs apart. This was the top mistake for every network. '
	'The other common mistakes were automobile versus truck for the feed-forward network, and ship or bird versus '
	'airplane for the CNNs. These pairs look alike at 32 by 32 pixels, and ships, birds and planes often have a plain '
	'blue background.',
	'One thing I noticed is that the stopping rule ended training early for every network, between 11 and 17 epochs. '
	'The learning rate is still fairly high at that point, so the training loss moves around a bit from epoch to epoch '
	'and one small bump is enough to stop. The networks were still improving when they stopped, so all three could '
	'probably get a few points higher with a smaller learning rate or a more patient stopping rule. Since every network '
	'had the same rule, I do not think it changes the comparison.',
]
