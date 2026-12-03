import torchvision.datasets as datasets
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
    ),
])

trainset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform,
)

testset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform,
)

print(type(trainset))

img, label = trainset[0]
print(img.shape)        
print(label)             
print(trainset.classes)  