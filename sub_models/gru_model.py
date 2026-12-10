import torch
import torch.nn as nn
import torch.nn.functional as F


class StochasticGRU(nn.Module):
    '''
    Drop-in replacement for StochasticTransformerKVCache with a recurrent (DreamerV3-style) sequence model.
    Same token (stem over [z_t, a_t]) and same output width, so only the sequence model changes.
    '''
    def __init__(self, stoch_dim, action_dim, feat_dim, num_layers=1, **kwargs):
        super().__init__()
        self.action_dim = action_dim
        self.feat_dim = feat_dim
        self.num_layers = num_layers
        self.stem = nn.Sequential(
            nn.Linear(stoch_dim+action_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim)
        )
        self.gru = nn.GRU(feat_dim, feat_dim, num_layers=num_layers, batch_first=True)
        self.layer_norm = nn.LayerNorm(feat_dim, eps=1e-6)

    def _run_gru(self, feats, state):
        # cuDNN GRU in float32 (bf16 RNN kernels are not available everywhere)
        with torch.autocast(device_type="cuda", enabled=False):
            out, state = self.gru(feats.float(), state)
        return out, state

    def forward(self, samples, action, mask=None):
        action = F.one_hot(action.long(), self.action_dim).float()
        feats = self.stem(torch.cat([samples, action], dim=-1))
        out, _ = self._run_gru(feats, None)
        return self.layer_norm(out)

    def reset_kv_cache_list(self, batch_size, dtype):
        self.hidden_state = torch.zeros((self.num_layers, batch_size, self.feat_dim), dtype=torch.float32, device="cuda")

    def forward_with_kv_cache(self, samples, action):
        assert samples.shape[1] == 1
        action = F.one_hot(action.long(), self.action_dim).float()
        feats = self.stem(torch.cat([samples, action], dim=-1))
        out, self.hidden_state = self._run_gru(feats, self.hidden_state)
        return self.layer_norm(out)
