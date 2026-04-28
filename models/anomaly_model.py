import torch
import torch.nn as nn

class CNN_LSTM_Autoencoder(nn.Module):
    def __init__(self):
        super(CNN_LSTM_Autoencoder, self).__init__()

        # CNN Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )

        self.feature_size = 64 * 14 * 14
        self.lstm = nn.LSTM(self.feature_size, 128, batch_first=True)

        # Decoder
        self.decoder_fc = nn.Linear(128, self.feature_size)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 2, stride=2), nn.Sigmoid()
        )

    def forward(self, x):
        B, T, C, H, W = x.size()
        x = x.reshape(B*T, C, H, W)
        x = self.encoder(x)
        x = x.reshape(B, T, -1)

        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.decoder_fc(x)

        x = x.view(B, 64, 14, 14)
        x = self.decoder(x)

        return x
