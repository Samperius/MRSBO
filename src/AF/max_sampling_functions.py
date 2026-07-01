import math
import torch
from scipy.stats import qmc
torch.set_default_dtype(torch.double)

class RFF_max_sampler(torch.nn.Module):
    def __init__(self, D, 
                 X_train, 
                 Y_train, 
                 lower_bounds,
                 upper_bounds,
                 threshold,
                 standardizer=None, 
                 normalizer=None, 
                 n_samples=1, 
                 lengthscale= 1.,
                 outputscale=1.,
                 noise = 1e-3,
                 ):
        super().__init__()
        self.D = int(D)
        self.X_train = X_train
        self.Y_train = Y_train
        if self.Y_train.ndim == 1:
            self.Y_train = self.Y_train.unsqueeze(-1)
        self.input_dim = self.X_train.shape[1]
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds
        self.threshold = threshold

        self.lengthscale = lengthscale.detach()
        self.outputscale = outputscale.detach()
        self.noise = torch.tensor(noise)
        self.n_samples = n_samples
        self.eps_W = torch.randn(n_samples, self.D, self.input_dim)
        self.B =2 * torch.pi * torch.rand((n_samples, self.D))

        self.mu_w = None
        self.Sigma_w = None
        self.Phi_train = None

    def get_W_B(self):
        W_basis = self.eps_W / self.lengthscale
        B = self.B
        return W_basis, B

    def features(self, X, predict_samples=False):
        W_basis, B = self.get_W_B()
        scale = torch.sqrt(
            2.0*self.outputscale / self.D)
        

        if predict_samples:
            Z = torch.matmul(X, W_basis.transpose(-1, -2)) + B.unsqueeze(1)
        else:
            Z = X @ W_basis.T + B

        Phi = scale * torch.cos(Z)
        return Phi

    def posterior_weights(self, predict_samples = False):
        Phi = self.features(self.X_train, predict_samples= predict_samples)
        self.Phi_train = Phi

        noise_var = self.noise.pow(2)
        I = torch.eye(self.D, device=Phi.device, dtype=Phi.dtype)
        A = (Phi.transpose(-1, -2) @ Phi) / noise_var + I

        L = torch.linalg.cholesky(A)

        rhs = (Phi.transpose(-1, -2) @ self.Y_train) / noise_var
        mu_w = torch.cholesky_solve(rhs, L)
        Sigma_w = torch.cholesky_inverse(L)

        self.mu_w = mu_w
        self.Sigma_w = Sigma_w
        return mu_w, Sigma_w

    def sample_posterior_predictive(self):
        if self.mu_w is None or self.Sigma_w is None:
            self.posterior_weights()
        L = torch.linalg.cholesky(self.Sigma_w)
        eps = torch.randn(self.n_samples, self.D, 1, device=L.device, dtype=L.dtype)
        self.w_samples = self.mu_w + L @ eps
        return 

    def predict(self, X):
        Phi_X = self.features(X, predict_samples=True)
        f = Phi_X @ self.w_samples
        return f

    def locate_level_set(self, tol=0.05, max_iter = 30, n_base_level_set_samples=500):
        d = self.lower_bounds.shape[0]
        n_level_set_samples = n_base_level_set_samples*d
        eps = 1e-6
        
        lhs = qmc.LatinHypercube(d)
        X0 = lhs.random(n_level_set_samples.item())
        X_var = torch.tensor(X0)
        scale = self.upper_bounds-self.lower_bounds
        X_var = X_var*scale + self.lower_bounds
        X_var = X_var.unsqueeze(0).expand(self.n_samples, -1, -1)
        X_var = X_var.clone().detach().requires_grad_(True)
        X_threshold_inial = X_var.clone().detach()
        for i in range(max_iter):
            with torch.enable_grad():
                pred = self.predict(X_var)
                grad = torch.autograd.grad(pred.sum(), X_var)[0]

            residual = pred - self.threshold
            grad_sq = (grad ** 2).sum(dim=-1) + eps
            res_gradsq = (residual / grad_sq.unsqueeze(-1))
            delta = res_gradsq * grad
            with torch.no_grad():
                X_var -= delta
                X_var.clamp_(self.lower_bounds, self.upper_bounds)

            if residual.abs().mean() < tol:
                break
        pred = self.predict(X_var).squeeze(-1)
        S, M = pred.shape

        tol_mask = (pred - self.threshold).abs() < tol
        tol_count = tol_mask.sum(dim=1).float()

        k = int(tol_count.max().round().clamp(min=1, max=M).item())

        X_threshold = []

        for s in range(S):
            tol_mask_s = tol_mask[s] 
            tol_count_s = tol_mask_s.sum()

            dist_s = (pred[s] - self.threshold).abs()
            idx_valid = torch.where(tol_mask_s)[0]

            if tol_count_s == 0:
                idx_valid = dist_s.argmin().unsqueeze(0)

            if idx_valid.numel() >= k:
                idx = idx_valid[:k]
            else:
                reps = (k + idx_valid.numel() - 1) // idx_valid.numel()
                idx = idx_valid.repeat(reps)[:k]

            X_threshold_s = torch.gather(
                X_var[s], 0, idx.unsqueeze(-1).expand(-1, d)
            )
            X_threshold.append(X_threshold_s)

        self.X_threshold = torch.stack(X_threshold, dim=0)
        return self.X_threshold, X_threshold_inial
    


    def initialize_maxmin(self, base_n_inits=5, lr=0.01, steps=5):
        B, N, D = self.X_threshold.shape
        idx = torch.randint(0, N, (1,))
        inits = self.X_threshold[:, idx, :]
        n_inits = base_n_inits * D

        for _ in range(n_inits-1):
            dists = torch.cdist(inits, self.X_threshold)
            dists, _ = dists.min(dim=1)
            new_init_idx = torch.argmax(dists, dim=-1)
            new_init = self.X_threshold[torch.arange(B), new_init_idx].unsqueeze(1)
            inits = torch.cat([inits, new_init], dim=1)

        inits = torch.nn.Parameter(inits)
        with torch.enable_grad():
            optimizer = torch.optim.Adam([inits], lr=lr)

            for _ in range(steps):
                optimizer.zero_grad()
                f_inits = self.predict(inits).mean()
                loss = -f_inits
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    inits[:,:,-self.lower_bounds.shape[0]:].clamp_(self.lower_bounds, self.upper_bounds)

            self.inits = inits[:,:,-self.lower_bounds.shape[0]:].detach()
            self.X_threshold = self.X_threshold[:,:,-self.lower_bounds.shape[0]:]
            return self.inits
        
    def maximize_min_dist_to_threshold(
        self, beta=100.0, lr=0.01, max_steps=100, tol=1e-3, return_all=False
    ):
        X = torch.nn.Parameter(self.inits.clone())
        B, N, D = X.shape
        opt = torch.optim.Adam([X], lr=lr)

        C = self.X_threshold.detach()
        M = C.shape[1]
        K = min(100, M)

        losses = torch.tensor([[torch.inf]], device=X.device, dtype=X.dtype)

        nn_idx = None

        for i in range(max_steps):
            opt.zero_grad()

            if (i % 10 == 0) or (nn_idx is None):
                dist_full = torch.norm(X.unsqueeze(2) - C.unsqueeze(1), dim=3)
                nn_idx = dist_full.topk(K, dim=-1, largest=False).indices

            C_exp = C.unsqueeze(1).expand(B, N, M, D)
            idx_exp = nn_idx.unsqueeze(-1).expand(B, N, K, D)
            C_subset = torch.gather(C_exp, dim=2, index=idx_exp)
            dist_to_pts = torch.norm(X.unsqueeze(2) - C_subset, dim=3)

            dist_to_lower = torch.clamp(X - self.lower_bounds, 0)
            dist_to_upper = torch.clamp(self.upper_bounds - X, 0)

            all_dist = torch.cat([dist_to_pts, dist_to_lower, dist_to_upper], dim=-1)
            soft_min = -(1.0 / beta) * torch.logsumexp(-beta * all_dist, dim=-1)
            loss = -soft_min.mean()

            if loss.isclose(losses[-1], tol):
                break

            loss.backward()
            losses = torch.cat([losses, loss.reshape(1, 1)])
            opt.step()

        X_candidate = X.detach()

        dist_full = torch.norm(X_candidate.unsqueeze(2) - C.unsqueeze(1), dim=3)
        nn_idx_final = dist_full.topk(K, dim=-1, largest=False).indices

        C_exp = C.unsqueeze(1).expand(B, N, M, D)
        idx_exp = nn_idx_final.unsqueeze(-1).expand(B, N, K, D)
        C_subset = torch.gather(C_exp, dim=2, index=idx_exp)
        dist_to_pts = torch.norm(X_candidate.unsqueeze(2) - C_subset, dim=3)

        dist_to_lower = torch.clamp(X_candidate - self.lower_bounds, 0)
        dist_to_upper = torch.clamp(self.upper_bounds - X_candidate, 0)

        all_dist = torch.cat([dist_to_pts, dist_to_lower, dist_to_upper], dim=-1)
        r_candidate = all_dist.min(dim=-1).values

        f_X = self.predict(X_candidate)
        f_over_t_mask = (f_X > self.threshold).squeeze(-1)

        dlow = dist_to_lower.min(dim=-1).values
        dup = dist_to_upper.min(dim=-1).values
        boundary_mask = (dlow > 0) & (dup > 0)

        r_candidate = r_candidate * f_over_t_mask * boundary_mask

        if return_all:
            return X_candidate, r_candidate, f_X

        r_star, r_max_idx = r_candidate.max(dim=-1)
        batch_idx = torch.arange(B, device=X_candidate.device)

        X_star = X_candidate[batch_idx, r_max_idx, :].unsqueeze(1)
        f_X_star = f_X[batch_idx, r_max_idx]

        return X_star, r_star.unsqueeze(1), f_X_star

class Max_finder(torch.nn.Module):
    def __init__(self, 
                 lower_bounds,
                 upper_bounds,
                 threshold,
                 standardizer = None,
                 normalizer =None,
                 function = None,
                 negate = False,
                 f_type = 'True'
                 ):
        super().__init__()
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds
        self.threshold = threshold
        self.function = function
        self.f_type = f_type
        self.negate = negate
        self.standardizer = standardizer
        self.normalizer = normalizer

    def predict(self, X):
        if self.f_type == 'True':
            try:
                Y = self.function(X)
            except:
                print('could not evaluate batch, switching to sequential mode')
                Y = []
                for i in range(X.shape[0]):
                    x = X[i, :].reshape(1,-1)
                    result = self.function(x)
                    if not isinstance(result, torch.Tensor):
                        result = torch.tensor(result)
                    Y.append(result.view(1, -1))
                Y = torch.concat(Y, dim=0)
            if self.negate:
                Y = -Y
            return Y.double()
        
        elif self.f_type == 'GP':
            X = self.normalizer.normalize_inputs(X.double().clone())
            try:
                Y = self.function(X)
            except:
                print('could not evaluate batch, switching to sequential mode')
                Y = []
                for i in range(X.shape[0]):
                    x = X[i, :].reshape(1,-1)
                    result = self.function(x)
                    if not isinstance(result, torch.Tensor):
                        result = torch.tensor(result)
                    Y.append(result.view(1, -1))
                Y = torch.concat(Y, dim=0)
            Y = Y.mean.double()
            Y = self.standardizer.unstandardize_outputs(Y)
            return Y
    
    def locate_level_set(self, tol_init=0.05,tol_growth = 0.01, n_min = 50, base_n_level_set=1000):
        d = int(self.lower_bounds.shape[0])
        n_level_set_samples = base_n_level_set * d

        max_iter = 30

        lhs = qmc.LatinHypercube(d)
        X0 = lhs.random(n_level_set_samples)
        X0 = torch.from_numpy(X0).reshape(n_level_set_samples, d)
        diff = self.upper_bounds-self.lower_bounds
        X0 = X0*diff+self.lower_bounds
        X_var = X0.float().clone().detach().requires_grad_(True)

        lower = self.lower_bounds.to(dtype=X_var.dtype, device=X_var.device).view(1, -1)
        upper = self.upper_bounds.to(dtype=X_var.dtype, device=X_var.device).view(1, -1)
        step = 0.3
        grad_floor = 1e-3

        for _ in range(max_iter):
            pred = self.predict(X_var)
            grad = torch.autograd.grad(pred, X_var, grad_outputs=torch.ones_like(pred), create_graph=False, retain_graph=False)[0]

            residual = pred.squeeze(-1) - float(self.threshold)
            grad_sq = (grad * grad).sum(dim=-1).clamp_min(grad_floor)
            delta = (residual / grad_sq).unsqueeze(-1) * grad

            with torch.no_grad():
                X_var -= step * delta
                X_var[:] = torch.max(torch.min(X_var, upper), lower)

            if residual.abs().max().item() < tol_init:
                break
        tol = tol_init
        while True:
            tol_mask = (pred - self.threshold).abs() < tol
            if tol_mask.sum().item() >= n_min:
                break
            tol += tol_growth
        self.X_threshold = X_var[tol_mask.squeeze()].detach()
        return self.X_threshold

    def initialize_maxmin(self, base_n_inits=10, lr=0.01, steps=5):
        lr = (self.upper_bounds-self.lower_bounds).min() /100
        N, D = self.X_threshold.shape
        n_inits = base_n_inits
        idx= torch.randint(0, N, (1,))
        inits = self.X_threshold[idx].unsqueeze(0)
        for _ in range(n_inits-1):
            dists = torch.cdist(inits, self.X_threshold)
            dists, _ = dists.min(dim=1)
            new_init_idx = torch.argmax(dists, dim=-1)
            new_init = self.X_threshold[new_init_idx].unsqueeze(0)
            inits = torch.cat([inits, new_init], dim=1)

        inits = torch.nn.Parameter(inits.squeeze(0))
        with torch.enable_grad():
            optimizer = torch.optim.Adam([inits], lr=lr)

            for _ in range(steps):
                optimizer.zero_grad()
                f_inits = self.predict(inits).mean()
                loss = -f_inits
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    inits.clamp_(self.lower_bounds, self.upper_bounds)

            self.inits = inits.detach()
            return self.inits
        
    def maximize_min_dist_to_threshold(self, beta=100.0, lr=0.01, max_steps=100, return_all=False
):
        X = torch.nn.Parameter(self.inits.clone().double())
        opt = torch.optim.Adam([X], lr=lr)
        C = self.X_threshold.detach().double()
        losses = torch.tensor([[torch.inf]]).double()
        for _ in range(max_steps):
            opt.zero_grad()
            dist_to_pts = torch.cdist(X, C)
            dist_to_lower = torch.abs(X - self.lower_bounds)
            dist_to_upper = torch.abs(self.upper_bounds - X)

            all_dist = torch.cat([dist_to_pts, dist_to_lower, dist_to_upper], dim=-1)

            soft_min = -(1.0 / beta) * torch.logsumexp(-beta * all_dist, dim=-1)
            loss = -soft_min.mean()
         
            loss.backward()
            losses = torch.cat([losses, loss.reshape(1,1)])
            opt.step()
            with torch.no_grad():
                X.clamp_(self.lower_bounds, self.upper_bounds)
        X_candidate = X.detach()
        r_candidate,_ = all_dist.min(dim=-1)
        f_X_star = self.predict(X_candidate)
        f_over_t_mask = f_X_star > self.threshold
        r_candidate = f_over_t_mask.squeeze(-1) * r_candidate

        if not return_all:
            r_star, r_max_idx = r_candidate.max(dim=-1)
            X_star = X_candidate[r_max_idx, :].unsqueeze(1)
        return X_star, r_star

    def maximize_distance_to_estimation(self, estimated_x_star):
        f_estimated_x_star = self.predict(estimated_x_star)
        if f_estimated_x_star <= self.threshold:
            return torch.tensor([0])

        C = self.X_threshold.detach()
        estimated_x_star = estimated_x_star.float().squeeze(1)
        
        dist_to_pts = torch.cdist(estimated_x_star, C)
        dist_to_lower = (estimated_x_star - self.lower_bounds).clamp(min=0)
        dist_to_upper = (self.upper_bounds - estimated_x_star).clamp(min=0)
        all_dist = torch.cat([dist_to_pts, dist_to_lower, dist_to_upper], dim=-1)
        r_sample,_ = all_dist.min(dim=-1)
        return r_sample
    
    def maximize(self, lr=0.01, steps=500):
        inits = torch.nn.Parameter(self.inits)
        with torch.enable_grad():
            optimizer = torch.optim.Adam([inits], lr=lr)

            for _ in range(steps):
                optimizer.zero_grad()
                f_inits = self.predict(inits).mean()
                loss = -f_inits
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    inits.clamp_(self.lower_bounds, self.upper_bounds)

            maximum = f_inits.max()
            argmax = inits[f_inits.argmax()]
            return maximum, argmax