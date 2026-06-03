import torch
import torchvision.models as models
import torch.nn as nn


import torch
import torch.nn as nn

# Define your custom ResNet architecture if different from standard ResNet50
# Here I'm assuming you have a custom architecture

model = models.resnet50(pretrained=False)

pretrained_weights = torch.load('/home/swz45/Documents/resnet50-25c4b509.pth')
#pretrained_weights = torch.load(weights_path)

# Load the pretrained weights into the custom model
model.load_state_dict(pretrained_weights, strict=False)


print(pretrained_weights)
#print(model.conv1)

weights = model.state_dict()
print(weights.keys())
print(weight['conv1.0.weight'].shape)

weights['conv1.0.weight'] = weights['conv1.0.weight'].sum(1, keepdim=True)
weights['bn1.weight'] = weights['bn1.weight'][:64]
weights['bn1.bias'] = weights['bn1.bias'][:64]
weights['bn1.running_mean'] = weights['bn1.running_mean'][:64]
weights['bn1.running_var'] = weights['bn1.running_var'][:64]
weights['layer1.0.conv1.weight'] = weights['layer1.0.conv1.weight'][:,:64,:,:]
weights['layer1.0.downsample.0.weight'] = weights['layer1.0.downsample.0.weight'][:,:64,:,:]


#pretrained_weights['layer1.0.conv1.weight'][:, :64, :, :]

torch.save(weights, '/home/swz45/Documents/resnet50-25c4b509.pth')


'''

# Save the modified model's weights
torch.save(model.state_dict(), '/home/swz45/Documents/resnet50-25c4b509.pth')



# Now you can use this modified model for grayscale images
# Example input: a batch of grayscale images
dummy_input = torch.randn(8, 1, 224, 224)  # batch size of 8, 1 channel, 224x224 image size
output = model(dummy_input)
print(output.shape)
'''

'''

# Now you can use this modified model for grayscale images
# Example input: a batch of grayscale images
dummy_input = torch.randn(8, 1, 224, 224)  # batch size of 8, 1 channel, 224x224 image size
output = model(dummy_input)
print(output.shape)
'''
