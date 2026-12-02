"""Flow-matching denoiser with a configurable prediction target and loss space.

Notation follows the paper (Sec. 3, Table 1):
    z_t = t * x + (1 - t) * eps,     t in [0, 1]  (t=0 pure noise, t=1 clean data)
    v   = x - eps                    (flow velocity, dz/dt)

The network output is interpreted as one of {x, eps, v} ("prediction space")
and converted to the other two quantities with the closed forms of Table 1.
The loss is an MSE in one of {x, eps, v} ("loss space"). JiT = x-prediction
with v-loss. Sampling integrates dz/dt = v_theta with Heun's method.
"""
import torch


def to_all_spaces(out, z, t, pred, t_eps=0.05):
    """Convert the network output to (x_hat, eps_hat, v_hat).

    t is broadcast to z's shape. Denominators (t or 1-t) are clipped at t_eps,
    as in the paper ("we clip its denominator (by default, 0.05)").
    """
    one_m_t = (1 - t).clamp_min(t_eps)
    t_c = t.clamp_min(t_eps)
    if pred == "x":
        x = out
        eps = (z - t * x) / one_m_t
        v = (x - z) / one_m_t
    elif pred == "eps":
        eps = out
        x = (z - (1 - t) * eps) / t_c
        v = (z - eps) / t_c
    elif pred == "v":
        v = out
        x = z + (1 - t) * v
        eps = z - t * v
    else:
        raise ValueError(pred)
    return x, eps, v


class Denoiser(torch.nn.Module):
    def __init__(self, net, pred="x", loss="v", P_mean=-0.8, P_std=0.8, t_eps=0.05,
                 noise_scale=1.0, label_drop=0.1, num_classes=None):
        super().__init__()
        self.net, self.pred, self.loss_space = net, pred, loss
        self.P_mean, self.P_std, self.t_eps = P_mean, P_std, t_eps
        self.noise_scale, self.label_drop, self.num_classes = noise_scale, label_drop, num_classes

    def _bcast(self, t, ref):
        return t.view(-1, *([1] * (ref.dim() - 1)))

    def sample_t(self, n, device):
        # logit-normal time sampling: t = sigmoid(N(P_mean, P_std^2)); mu<0 biases toward noisier t
        return torch.sigmoid(torch.randn(n, device=device) * self.P_std + self.P_mean)

    def forward(self, x, y=None):
        """Training loss for a batch of clean data x (and labels y)."""
        t = self.sample_t(x.shape[0], x.device)
        tb = self._bcast(t, x)
        eps = torch.randn_like(x) * self.noise_scale
        z = tb * x + (1 - tb) * eps
        if y is not None and self.label_drop > 0:  # classifier-free guidance training
            drop = torch.rand(y.shape[0], device=y.device) < self.label_drop
            y = torch.where(drop, torch.full_like(y, self.num_classes), y)
        out = self.net(z, t, y)
        x_hat, eps_hat, v_hat = to_all_spaces(out, z, tb, self.pred, self.t_eps)
        target = {"x": (x_hat, x), "eps": (eps_hat, eps), "v": (v_hat, x - eps)}[self.loss_space]
        return (target[0] - target[1]).pow(2).flatten(1).mean(1).mean()

    @torch.no_grad()
    def velocity(self, z, t, y=None, cfg=1.0):
        tt = torch.full((z.shape[0],), t, device=z.device)
        tb = self._bcast(tt, z)
        if y is not None and cfg != 1.0:
            null = torch.full_like(y, self.num_classes)
            out = self.net(torch.cat([z, z]), torch.cat([tt, tt]), torch.cat([y, null]))
            _, _, v = to_all_spaces(out, torch.cat([z, z]), torch.cat([tb, tb]), self.pred, self.t_eps)
            v_c, v_u = v.chunk(2)
            return v_u + cfg * (v_c - v_u)
        out = self.net(z, tt, y)
        return to_all_spaces(out, z, tb, self.pred, self.t_eps)[2]

    @torch.no_grad()
    def sample(self, shape, y=None, steps=50, cfg=1.0, method="heun", device="cpu"):
        """Integrate dz/dt = v from t=0 (noise) to t=1 (data). Last step is Euler, as in the official code."""
        z = torch.randn(shape, device=device) * self.noise_scale
        ts = torch.linspace(0, 1, steps + 1).tolist()
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            v = self.velocity(z, t, y, cfg)
            if method == "heun" and i < steps - 1:
                z_e = z + (tn - t) * v
                v2 = self.velocity(z_e, tn, y, cfg)
                z = z + (tn - t) * 0.5 * (v + v2)
            else:
                z = z + (tn - t) * v
        return z
