import torch
import torch.nn as nn
import torch.nn.functional as F

from env import NUM_ACTIONS

CONTEXT = 2  # frames of history the model sees; 2 is the minimum to infer ball velocity


class WorldModel(nn.Module):
    # Action-conditioned next-frame predictor: (last CONTEXT frames, action) -> next frame.
    def __init__(self, context: int = CONTEXT, num_actions: int = NUM_ACTIONS, hidden_dim: int = 128):
        super(WorldModel, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(context, 32, 4, 2, 1), nn.ReLU(),     # 64 -> 32
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),          # 32 -> 16
            nn.Conv2d(64, hidden_dim, 4, 2, 1), nn.ReLU(),  # 16 -> 8
        )
        self.action_embed = nn.Embedding(num_embeddings=num_actions, embedding_dim=hidden_dim)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, 64, 4, 2, 1), nn.ReLU(),  # 8 -> 16
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),          # 16 -> 32
            nn.ConvTranspose2d(32, 1, 4, 2, 1),                      # 32 -> 64
        )

    def forward(self, X: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # X shape: (batch, context, 64, 64) in [0, 1], action shape: (batch,)
        h = self.encoder(X)
        # The action is added to every spatial position of the bottleneck so that the
        # following convs can decide locally where the agent moves.
        h = h + self.action_embed(action)[:, :, None, None]
        h = self.bottleneck(h)
        # returns logits, shape: (batch, 1, 64, 64)
        return self.decoder(h)


def next_frame_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # BCE rather than MSE: the objects cover ~1% of the frame, and MSE lets the model
    # sit at "predict empty background" for a long time before it learns to draw them.
    # Targets are soft (the ball is 0.5), which BCE handles fine.
    return F.binary_cross_entropy_with_logits(logits, y)
