import torch
import itertools

class GaussianMixtureDenseTestFunction:
    def __init__(
        self,
        dim=2,
        device=None,
        dtype=torch.float64,
        mode="multi_mode",
    ):
        self.dim = dim
        self.device = device
        self.dtype = dtype
        self.mode = mode

        if dim == 3:
            alpha = 0.8
        elif dim == 4:
            alpha = 0.85
        elif dim == 6:
            alpha = 0.6
        else:
            alpha = 1.0

        if mode == "single_mode":
            self.mus = torch.full(
                (1, dim), 0.5, device=device, dtype=dtype
            )
            self.n_modes = 1

            self.amps = torch.ones(1, device=device, dtype=dtype)

            base_scale = 0.02
            self.Sigmas = torch.stack([
                torch.eye(dim, device=device, dtype=dtype)
                * (base_scale * dim ** alpha)
            ])

        elif mode == "multi_mode":
            corner_vals = [0.2, 0.8]
            corners = torch.tensor(
                list(itertools.product(corner_vals, repeat=dim)),
                device=device,
                dtype=dtype
            )
            center = torch.full((1, dim), 0.5, device=device, dtype=dtype)

            self.mus = torch.cat([corners, center], dim=0)
            self.n_modes = self.mus.shape[0]

            self.mus += 0.15

            self.amps = torch.ones(self.n_modes, device=device, dtype=dtype)
            self.amps[-2] = 1.1
            self.amps[-1] = 0.4

            base_scales = torch.full(
                (self.n_modes,), 0.02, device=device, dtype=dtype
            )
            base_scales[0] *= 1.2
            base_scales[-2] *= 0.5
            base_scales[-1] = 0.01

            self.Sigmas = torch.stack([
                torch.eye(dim, device=device, dtype=dtype)
                * (base_scales[i] * dim ** alpha)
                for i in range(self.n_modes)
            ])

        else:
            raise ValueError(
                "mode must be either 'current' or 'single_mode'"
            )

    @property
    def bounds(self):
        return torch.stack([
            torch.zeros(self.dim, device=self.device, dtype=self.dtype),
            torch.ones(self.dim, device=self.device, dtype=self.dtype),
        ])

    def evaluate(self, X):
        X = X.to(self.device, self.dtype)
        Z = torch.zeros(X.shape[0], device=X.device, dtype=X.dtype)

        for i in range(self.n_modes):
            diff = X - self.mus[i]
            Sigma = self.Sigmas[i]
            quad = torch.sum(
                diff * torch.linalg.solve(Sigma, diff.T).T,
                dim=1
            )
            Z += self.amps[i] * torch.exp(-0.5 * quad)

        return Z