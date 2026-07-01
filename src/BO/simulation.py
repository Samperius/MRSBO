import torch
import pandas as pd
from src.utils.plotting_functions import plot_GP_predictions, plot_logs
from src.AF.max_sampling_functions import Max_finder

class Simulation:
    def __init__(self, optimizer, save_path, args, bounds):
        self.optimizer = optimizer
        self.save_path = save_path
        self.logs = {'max_value':[], 'estimated_x_star':[], 'estimated_r_star':[], 'regrets':[],
                     'true_x_star':[], 'true_r_star':[] , 'true_nominal_max_x':[], 'true_nominal_max_f':[],
                     'reported_estimated_r_star':[], 'fallback_to_mes':[], 'total_fallback_to_mes':[]}
        self.args = args
        self.bounds = bounds
        self.true_r_star = None
        self.true_max_finder = None
        self._cached_x_grid = None
        self._cached_real_eval = None

    def run_BO(self, n_iterations, batch_size, visualize=False, n_steps=50):
        d = self.optimizer.train_X.shape[-1]
        if d==2:
            n_steps = 50
        else:
            n_steps = 30
            
        for i in range(n_iterations):
            self.optimizer.update_surrogate()
            self.optimizer.init_AF()
            if (not self.args.continuous_regret) | (not self.args.continuous_AF_opt) | self.args.visualize:
                self.optimizer.create_grid(n_steps)
            if self.args.continuous_AF_opt:
                candidates = self.optimizer.generate_candidates(batch_size)
                self.update_optimization_status()
                if visualize and self.optimizer.train_X.shape[-1]<3:
                    print('visualizing')
                    x_grid, x_grid_norm, candidates_visual, AF_values = self.optimizer.grid_search_candidate()
                    self.visualize_BO_iteration(iteration = i+1,
                                                x_grid = x_grid, 
                                                x_grid_norm = x_grid_norm, 
                                                AF_values=AF_values,
                                                candidates = candidates.clone(),
)
                 
            else:
                x_grid, x_grid_norm, candidates, AF_values = self.optimizer.grid_search_candidate()
                AF_values = AF_values.clamp(0)
                candidates = candidates.reshape(1,-1)
                self.update_optimization_status()
                
                if visualize:
                    self.visualize_BO_iteration(iteration = i+1,
                                                x_grid = x_grid, 
                                                x_grid_norm = x_grid_norm, 
                                                AF_values=AF_values,
                                                candidates = candidates.clone(),)
            
            Y = self.optimizer.opt_problem.evaluate(candidates)
            self.optimizer.train_X = torch.cat([self.optimizer.train_X, candidates])
            self.optimizer.train_Y = torch.cat([self.optimizer.train_Y, Y])
            if self.optimizer.opt_problem.maximize:
                print(f'{i+1}: current max = {self.optimizer.train_Y.max()}')
            else:
                print(f'{i+1}: current min = {self.optimizer.train_Y.min()}')
            self.save_optimization_status()

    def save_optimization_status(self):
        df = pd.DataFrame(self.logs)
        df.to_csv(f"{self.save_path}/logs.csv", index=False)
        plot_logs(self.logs,self.save_path)
        torch.save(self.optimizer.train_X, self.save_path/'active_design.pt')
        df = torch.cat([self.optimizer.train_X, self.optimizer.train_Y],dim=1).numpy()
        df = pd.DataFrame(df)
        df.to_csv(self.save_path/'active_design.csv')


    def update_optimization_status(self):
        if self.args.continuous_regret:
            self.estimated_x_star, self.estimated_r_star, reported_estimated_r_star  =  self.calculate_inference_max_robust()
        else:
            x_grid_norm = self.optimizer.x_grid_norm
            x_grid = self.optimizer.x_grid
            self.estimated_x_star, inferred_x_star = self.calculate_max_min_dist(x_grid_norm, x_grid, mode='GP')
            self.true_x_star, self.true_r_star = self.calculate_max_min_dist(x_grid_norm, x_grid, mode='real')
            self.estimated_r_star, reported_estimated_r_star = self.calculate_max_min_dist(x_grid_norm, 
                                                                                      x_grid, 
                                                                                      infered_max_x = self.estimated_x_star, 
                                                                                      mode='inferred max')
        
        #add maximization
        self.logs['max_value'].append(self.inferred_maximum.item())
        self.logs['estimated_r_star'].append(self.estimated_r_star.item())
        self.logs['estimated_x_star'].append(self.estimated_x_star.detach().flatten())
        self.logs['reported_estimated_r_star'].append(reported_estimated_r_star.item())
        self.logs['true_r_star'].append(self.true_r_star.item())
        self.logs['true_x_star'].append(self.true_x_star.detach().flatten())
        self.logs['true_nominal_max_x'].append(self.true_nominal_max_x.detach().flatten())
        self.logs['true_nominal_max_f'].append(self.true_nominal_max_f.item())
        self.logs['fallback_to_mes'].append(torch.tensor(self.optimizer.fall_back).int())
        self.logs['total_fallback_to_mes'].append(torch.tensor(self.optimizer.fall_back).int().sum())

        regret = torch.abs(self.true_r_star - self.estimated_r_star)
        self.logs['regrets'].append(regret.item())

    def visualize_BO_iteration(self,x_grid, x_grid_norm, iteration, AF_values, candidates=None):
        all_y = self.optimizer.opt_problem.evaluate(x_grid)
        AF_values = torch.nan_to_num(AF_values, nan=0.0, posinf=0.0, neginf=0.0)
        observed_pred = self.optimizer.surrogate(x_grid_norm)
        lower, upper = observed_pred.confidence_region()
        mean = observed_pred.mean.reshape(-1,1)
        lower = self.optimizer.standardizer.unstandardize_outputs(lower).detach()
        upper = self.optimizer.standardizer.unstandardize_outputs(upper).detach()
        mean = self.optimizer.standardizer.unstandardize_outputs(mean).detach()
        

        targets = torch.tensor([self.optimizer.dynamic_threshold])

        plot_GP_predictions(
                            lower=lower,
                            upper=upper,
                            mean=mean,
                            train_x=self.optimizer.train_X,
                            train_y=self.optimizer.train_Y,
                            all_x=x_grid,
                            all_y =all_y,
                            maximizer_x = self.estimated_x_star, 
                            max_min_dist = self.estimated_r_star.detach(),
                            real_max_min_x = self.true_x_star, 
                            real_max_min_dist = self.true_r_star,
                            folder = self.save_path,
                            title= 'optimization_status'+f'_iteration_{iteration}',
                            bounds = (torch.cat([lower, all_y.flatten()]).min(), torch.cat([upper, all_y.flatten(), AF_values]).max()+5),
                            candidates = candidates,
                            threshold=targets,
                            threshold_label='Target threshold',
                            AF_values = AF_values,
                            )
    

    def calculate_max_min_dist(self, x_grid_norm, x_grid, infered_max_x = None, mode = 'GP'):
        y_grid =self._evaluate_grid_once(x_grid)
        # Standardized threshold
        target = torch.tensor([self.optimizer.dynamic_threshold]).double()
        bounds = self.optimizer.normalizer.unnormalize_inputs(self.optimizer.bounds)

        bounds_mask = torch.isclose(x_grid[:,0], bounds[0,0])
        bounds_mask2 = torch.isclose(x_grid[:,0], bounds[1,0])
        bounds_mask3 = torch.isclose(x_grid[:,1], bounds[0,1])
        bounds_mask4 = torch.isclose(x_grid[:,1], bounds[1,1])
        all_masks = torch.stack([bounds_mask, bounds_mask2, bounds_mask3, bounds_mask4])
        bounds_mask = all_masks.any(dim=0)        
        x_bounds = x_grid[bounds_mask]


        if mode == 'GP':
            output = self.optimizer.surrogate(x_grid_norm)
            mean = self.optimizer.standardizer.unstandardize_outputs(output.mean)
            
            argmax= x_grid[mean.argmax()]
            self.inferred_maximum = self.optimizer.opt_problem.evaluate(argmax).detach().squeeze()

            t_mask = mean < target
            x_t = x_grid[t_mask]
            x_t_and_bounds = torch.cat([x_t, x_bounds])

            over_t_mask = mean > target
            x_over_t = x_grid[over_t_mask]

            if x_t.numel() == 0 or x_over_t.numel() == 0:
                return x_grid_norm[0], torch.tensor([0])

            dist_to_t = torch.cdist(x_over_t, x_t_and_bounds)

            min_dist, _ = dist_to_t.min(dim=1)

            max_min_dist = min_dist.max()
            max_min_x = x_over_t[min_dist == max_min_dist]
            if max_min_x.shape[0]>1:
                max_min_x = max_min_x[0,:].reshape(1,-1)

            return max_min_x, max_min_dist
        
        elif mode == 'real':
            t_mask = (y_grid < target)
            x_t = x_grid[t_mask]
            x_t_and_bounds = torch.cat([x_t, x_bounds])

            max_ = y_grid.max()
            min_ = y_grid.min()

            over_t_mask = y_grid >= target
            x_over_t = x_grid[over_t_mask]
            self.true_nominal_max_f = y_grid.max()
            self.true_nominal_max_x = x_grid[y_grid.argmax()]

            if x_t.numel() == 0 or x_over_t.numel() == 0:
                raise Exception("no feasible true solutions, check threshold")

            dist_to_t = torch.cdist(x_over_t, x_t_and_bounds)

            min_dist, _ = dist_to_t.min(dim=1)

            max_min_dist = min_dist.max()
            max_min_x = x_over_t[min_dist == max_min_dist]

            return max_min_x, max_min_dist
        
        elif mode == 'inferred max':
            zero = torch.tensor(0.0)

            if infered_max_x is None:
                return zero, zero

            if infered_max_x.ndim == 1:
                infered_max_x = infered_max_x.unsqueeze(0)

            if self.optimizer.opt_problem.evaluate(infered_max_x).flatten() < target:
                return zero, zero


            t_mask = y_grid < target
            x_t = x_grid[t_mask]
            x_t_and_bounds = torch.cat([x_t, x_bounds])

            dist_to_t = torch.cdist(infered_max_x, x_t_and_bounds)
            min_dist = dist_to_t.min()

            if self.optimizer.reported_point is not None:
                reported_estimated_r_star_true = torch.cdist(
                    self.optimizer.reported_point, x_t_and_bounds
                ).min()
            else:
                reported_estimated_r_star_true = min_dist

            return min_dist, reported_estimated_r_star_true
                    
    def _evaluate_grid_once(self, x_grid):
        if (
            self._cached_x_grid is None
            or not torch.equal(self._cached_x_grid, x_grid)
        ):
            self._cached_x_grid = x_grid.clone()
            self._cached_real_eval = (
                self.optimizer.opt_problem.evaluate(x_grid)
                .detach()
                .flatten()
            )

        return self._cached_real_eval

    def calculate_inference_max_robust(self, find_true = False):
        D = self.bounds.shape[1]
        target = torch.tensor([self.optimizer.dynamic_threshold]).double()
        lower_bound = self.bounds[0]
        upper_bound = self.bounds[1]
        if self.true_max_finder is None:
            self.true_max_finder = Max_finder(lower_bounds=lower_bound, 
                                        upper_bounds=upper_bound, 
                                        threshold=target, 
                                        function=self.optimizer.opt_problem.evaluation_f,
                                        negate=self.args.negate,
                                        f_type = 'True')
            level_set = self.true_max_finder.locate_level_set()
            max_min_inits =  self.true_max_finder.initialize_maxmin()
            X_star, r_star = self.true_max_finder.maximize_min_dist_to_threshold()
            self.true_r_star = r_star
            self.true_x_star = X_star
            self.true_nominal_max_f, self.true_nominal_max_x = self.true_max_finder.maximize()


        estimated_max_finder = Max_finder(lower_bounds=lower_bound, 
                                    upper_bounds=upper_bound, 
                                    threshold=target,
                                    function=self.optimizer.surrogate,
                                    standardizer=self.optimizer.standardizer,
                                    normalizer = self.optimizer.normalizer,
                                    negate=self.args.negate,         
                                    f_type = 'GP')
        
        est_level_set = estimated_max_finder.locate_level_set()
        est_max_min_inits =  estimated_max_finder.initialize_maxmin()
        est_X_star, est_r_star = estimated_max_finder.maximize_min_dist_to_threshold()
        estimated_x_star = est_X_star.reshape(1,-1).detach()
        estimated_r_star = self.true_max_finder.maximize_distance_to_estimation(estimated_x_star).detach()
        if self.optimizer.reported_point is not None:
            reported_estimated_r_star_true = self.true_max_finder.maximize_distance_to_estimation(self.optimizer.reported_point)
        else:
            reported_estimated_r_star_true = estimated_r_star
        inferred_maximum, argmax = estimated_max_finder.maximize()
        self.inferred_maximum = self.optimizer.opt_problem.evaluate(argmax).detach().squeeze()
        return estimated_x_star, estimated_r_star, reported_estimated_r_star_true
    
