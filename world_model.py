import torch
import torch.nn as nn
import torch.nn.functional as F

from env import NUM_ACTIONS

CONTEXT_FRAMES = 2  # frames of history the model sees; 2 is the minimum to infer ball velocity


class WorldModel(nn.Module):
    # Action-conditioned next-frame predictor: (last CONTEXT_FRAMES frames, action) -> next frame.
    #
    # Every conv below uses kernel_size=4, stride=2, padding=1, which exactly halves the
    # image size (or doubles it, for the transposed convs in the decoder).
    def __init__(self, context_frames: int = CONTEXT_FRAMES, num_actions: int = NUM_ACTIONS, hidden_channels: int = 128):
        super(WorldModel, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(context_frames, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),   # 64x64 -> 32x32
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(),               # 32x32 -> 16x16
            nn.Conv2d(64, hidden_channels, kernel_size=4, stride=2, padding=1), nn.ReLU(),  # 16x16 -> 8x8
        )

        self.action_embedding = nn.Embedding(num_embeddings=num_actions, embedding_dim=hidden_channels)

        # 3x3 convs with padding 1 keep the size at 8x8
        self.bottleneck = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1), nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_channels, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(),  # 8x8 -> 16x16
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),               # 16x16 -> 32x32
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),                           # 32x32 -> 64x64
        )

    def forward(self, X: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # X shape: (batch, context_frames, 64, 64) with pixels in [0, 1]
        # action shape: (batch,)
        features = self.encoder(X)  # (batch, hidden_channels, 8, 8)

        # The action is added to every spatial position of the bottleneck so that the
        # following convs can decide locally where the agent moves.
        action_vector = self.action_embedding(action)  # (batch, hidden_channels)
        features = features + action_vector[:, :, None, None]

        features = self.bottleneck(features)
        next_frame_logits = self.decoder(features)  # (batch, 1, 64, 64)
        return next_frame_logits


def next_frame_loss(next_frame_logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # BCE rather than MSE: the objects cover ~1% of the frame, and MSE lets the model
    # sit at "predict empty background" for a long time before it learns to draw them.
    # Targets are soft (the ball is 0.5), which BCE handles fine.
    return F.binary_cross_entropy_with_logits(next_frame_logits, y)
