import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU()
            )

        self.down1 = block(1, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = block(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.mid = block(128, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.up_block2 = block(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.up_block1 = block(128, 64)

        self.final = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool1(d1))
        m = self.mid(self.pool2(d2))

        u2 = self.up_block2(torch.cat([self.up2(m), d2], 1))
        u1 = self.up_block1(torch.cat([self.up1(u2), d1], 1))

        return torch.sigmoid(self.final(u1))
