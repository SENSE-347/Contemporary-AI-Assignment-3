from torch import nn  

def blk(cin, cout): 
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    def __init__(self):  
        super().__init__()
        self.feat = nn.Sequential(blk(3, 32),blk(32, 64),blk(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(1),nn.Linear(128, 10, bias=True))

    def forward(self, img):
        return self.head(self.feat(img))