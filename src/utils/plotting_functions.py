from matplotlib import pyplot as plt
import numpy as np
from matplotlib.patches import Circle

def plot_GP_predictions(lower, upper, mean, train_x, train_y, all_x, all_y,
                       maximizer_x=None, max_min_dist=None, real_max_min_x=None, real_max_min_dist=None,
                       folder='', title='test', threshold=None, bounds=None,
                       candidates=None, threshold_label='Training threshold',
                       AF_values=None, area_above_threshold=None,
                       additional_values=None, additional_value_label=None,
                       vertical_lines=None,
                       outcome_constraint_prob=None, delta=0.0):
    """
    Plot GP predictions with automatic dimensionality detection for 1D/2D inputs.
    For 2D: threshold visualization via contour lines and surface coloring.
    """
    input_dim = train_x.shape[-1] if len(train_x.shape) > 1 else 1

    if input_dim == 1:
        _plot_1d(lower, upper, mean, train_x, train_y, all_x, all_y, folder, title,
                threshold, bounds, candidates, threshold_label, AF_values,
                area_above_threshold, additional_values, additional_value_label, vertical_lines,
                outcome_constraint_prob, delta)
    elif input_dim == 2:
        _plot_2d(lower, upper, mean, train_x, train_y, all_x, all_y, maximizer_x, max_min_dist, real_max_min_x, real_max_min_dist, folder, title,
                threshold, bounds, candidates, threshold_label, AF_values, additional_values, additional_value_label,
                outcome_constraint_prob, delta)
    else:
        raise ValueError(f"Plotting not supported for {input_dim}D inputs")


def _plot_1d(lower, upper, mean, train_x, train_y, all_x, all_y, folder, title,
            threshold, bounds, candidates, threshold_label, AF_values,
            area_above_threshold, additional_values, additional_value_label, vertical_lines,
            outcome_constraint_prob=None, delta=0.0):
    """1D plotting functionality"""
    all_x = all_x.flatten()
    f, ax = plt.subplots(1, 1, figsize=(20, 10))

    ax.plot(train_x.numpy(), train_y.numpy(), 'k*', label='Observations')
    ax.plot(all_x.numpy(), mean.numpy(), 'b', label='GP mean')
    ax.fill_between(all_x.numpy(), lower.numpy(), upper.numpy(), alpha=0.5, label='2 Std Confidence Interval')
    ax.plot(all_x.numpy(), all_y.numpy() if hasattr(all_y, 'numpy') else all_y, c='red', label='True function')

    if candidates is not None:
        ax.axvline(float(candidates), linestyle='--', alpha=0.5, label='candidate for next observation')

    if threshold is not None and area_above_threshold is not None:
        thr_val = float(threshold.flatten()[0]) if hasattr(threshold, 'flatten') else float(threshold)
        upper_bound = bounds[1] if bounds is not None else max(upper.numpy().max(),
                                                               (all_y.numpy() if hasattr(all_y, 'numpy') else all_y).max())
        ax.fill_between(area_above_threshold.flatten(), thr_val, upper_bound,
                       alpha=0.3, color='orange', label='Area above threshold')

    if threshold is not None:
        for i in range(threshold.shape[0]):
            ax.axhline(threshold[i], linestyle='--', label=threshold_label)

    if AF_values is not None:
        ax.plot(all_x.numpy(), AF_values.numpy(), label='Acquisition values')

    if additional_values is not None:
        ax.plot(all_x.numpy(), additional_values.numpy(), label=additional_value_label)

    if vertical_lines is not None:
        for i in range(vertical_lines.shape[0]):
            ax.axvline(vertical_lines.numpy()[i])

    if bounds is not None:
        ax.set_ylim(bounds)

    if outcome_constraint_prob is not None:
        ax_prob = ax.twinx()
        prob_np = outcome_constraint_prob.numpy()
        ax_prob.plot(all_x.numpy(), prob_np, color='purple', linestyle=':', linewidth=2,
                     label=r'$p(f(x)>t)$')
        if delta > 0.0:
            ax_prob.axhline(delta, color='purple', linestyle='--', linewidth=1.5,
                            alpha=0.7, label=rf'$\delta={delta:.3f}$')
            ax_prob.fill_between(all_x.numpy(), 0, prob_np,
                                 where=(prob_np >= delta), alpha=0.12,
                                 color='purple', label='Feasible region')
        ax_prob.set_ylim(0, 1.05)
        ax_prob.set_ylabel(r'$p(f(x) > t)$', color='purple')
        ax_prob.tick_params(axis='y', labelcolor='purple')
        ax_prob.legend(loc='upper left')

    ax.legend()
    ax.set_title(title.replace('_', ' '))
    plt.savefig(f'{folder}/{title.replace("_", " ")}.png', dpi=300, bbox_inches='tight')
    plt.close()


def _split_scatter(ax, train_x, color, s=80, edgecolors='black', label=None):
    ax.scatter(train_x[:, 0], train_x[:, 1], c=color, s=s, edgecolors=edgecolors, label=label)


def _plot_2d(lower, upper, mean, train_x, train_y, all_x, all_y, maximizer_x, max_min_dist, real_max_min_x, real_max_min_dist, folder, title,
            threshold=None, bounds=None, candidates=None,
            threshold_label=None, AF_values=None,
            additional_values=None, additional_value_label=None,
            outcome_constraint_prob=None, delta=0.0):
    """2D contour-based plotting with uncertainty, thresholds, and acquisition function"""
    n_points = int(np.sqrt(len(all_x)))
    x_grid = all_x[:, 0].reshape(n_points, n_points)
    y_grid = all_x[:, 1].reshape(n_points, n_points)
    grid_shape = (n_points, n_points)

    mean_grid = mean.numpy().reshape(grid_shape)
    lower_grid = lower.numpy().reshape(grid_shape)
    upper_grid = upper.numpy().reshape(grid_shape)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    circle_kwargs = dict(fill=False, linestyle='--', linewidth=2, edgecolor='green')

    def draw_maximizer(ax, mx, dist):
        if mx is None or dist is None:
            return
        mx = mx.flatten()
        ax.scatter(mx[0], mx[1],
                c='lime', s=120, marker='X', edgecolors='black', zorder=15, label='Robust maximizer')
        ax.add_patch(Circle((mx[0].item(), mx[1].item()),
                            radius=dist.item(), label='Maximally robust region', **circle_kwargs))

    # 1. True function (contour)
    ax1 = axes[0, 0]
    if all_y is not None:
        true_grid = all_y.numpy().reshape(grid_shape) if hasattr(all_y, 'numpy') else all_y.reshape(grid_shape)
        cs1 = ax1.contourf(x_grid, y_grid, true_grid, levels=20, cmap='RdBu')
        plt.colorbar(cs1, ax=ax1, label='True Function Value')
        ax1.set_title('True Function (Contour)')
    else:
        true_grid = None
        cs1 = ax1.contourf(x_grid, y_grid, mean_grid, levels=20, cmap='viridis')
        plt.colorbar(cs1, ax=ax1, label='GP Mean')
        ax1.set_title('GP Mean (True function unavailable)')
    if real_max_min_x is not None:
        draw_maximizer(ax1, real_max_min_x, real_max_min_dist)

    _split_scatter(ax1, train_x, color='red', label='Observations')
    if candidates is not None:
        ax1.scatter(candidates.flatten()[0], candidates.flatten()[1], c='orange', s=150, marker='^',
                    edgecolors='black', label='Candidate')
    ax1.legend()

    # 2. Uncertainty
    ax2 = axes[0, 1]
    uncertainty = upper_grid - lower_grid
    cs2 = ax2.contourf(x_grid, y_grid, uncertainty, levels=20, cmap='plasma')
    plt.colorbar(cs2, ax=ax2, label='Uncertainty (2σ)')
    _split_scatter(ax2, train_x, color='white')
    ax2.set_title('Prediction Uncertainty')

    # 3. GP mean + threshold contours
    ax3 = axes[1, 0]
    cs3 = ax3.contourf(x_grid, y_grid, mean_grid, levels=20, cmap='viridis')
    plt.colorbar(cs3, ax=ax3, label='GP Mean')
    _split_scatter(ax3, train_x, color='red', edgecolors=None, label='Observations')
    if threshold is not None and true_grid is not None:
        ax3.contour(x_grid, y_grid, true_grid, levels=threshold.flatten(),
                    colors='blue', linestyles='--', linewidths=2)
        ax1.contour(x_grid, y_grid, true_grid, levels=threshold.flatten(),
                    colors='blue', linestyles='--', linewidths=2)
    if maximizer_x is not None:
        draw_maximizer(ax3, maximizer_x, max_min_dist)

    if candidates is not None:
        ax3.scatter(candidates.flatten()[0], candidates.flatten()[1], c='orange', s=150, marker='^', edgecolors='black', label='Candidate')
    ax3.set_title('GP Mean with Threshold')
    ax3.legend()

    # 4. Acquisition or additional values
    ax4 = axes[1, 1]
    if AF_values is not None:
        af_grid = AF_values.detach().numpy().reshape(grid_shape)
        cs4 = ax4.contourf(x_grid, y_grid, af_grid, levels=20, cmap='hot')
        plt.colorbar(cs4, ax=ax4, label='Acquisition Function')
        ax4.set_title('Acquisition Function')
    elif additional_values is not None:
        add_grid = additional_values.numpy().reshape(grid_shape)
        cs4 = ax4.contourf(x_grid, y_grid, add_grid, levels=20, cmap='coolwarm')
        plt.colorbar(cs4, ax=ax4, label=additional_value_label or 'Additional Values')
        ax4.set_title(additional_value_label or 'Additional Values')
    elif all_y is not None:
        diff_grid = mean_grid - true_grid
        cs4 = ax4.contourf(x_grid, y_grid, diff_grid, levels=20, cmap='RdBu',
                        vmin=-np.abs(diff_grid).max(), vmax=np.abs(diff_grid).max())
        plt.colorbar(cs4, ax=ax4, label='GP Mean - True Function')
        ax4.set_title('Prediction Error')
    else:
        cs4 = ax4.contourf(x_grid, y_grid, mean_grid, levels=20, cmap='viridis')
        plt.colorbar(cs4, ax=ax4, label='GP Mean')
        ax4.set_title('GP Mean Prediction')

    _split_scatter(ax4, train_x, color='white')

    # Overlay p(f(x)>t)=δ contour on all panels once ax4 is defined
    if outcome_constraint_prob is not None and delta > 0.0:
        prob_grid = outcome_constraint_prob.numpy().reshape(grid_shape)
        contour_kw = dict(levels=[delta], colors='purple', linestyles='--', linewidths=2)
        for _ax in (ax1, ax2, ax4):
            _ax.contour(x_grid, y_grid, prob_grid, **contour_kw)
        ax3.contour(x_grid, y_grid, prob_grid, **contour_kw).clabel(
            fmt=rf'$p(f>t)={delta:.2f}$', fontsize=8
        )

    plt.tight_layout()
    plt.savefig(f'{folder}/{title.replace("_", " ")}_2D.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_logs(logs, save_path):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 4))
    ax1.plot(logs['regrets'])
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Regret')
    ax1.set_title('Regret over Time')
    ax2.plot(logs['max_value'])
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('function value')
    ax2.set_title('Inferred Maximum over Time')
    ax3.plot(logs['estimated_r_star'])
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('estimated $r^*$')
    ax3.set_title('Inference Robustness Radius')

    plt.tight_layout()
    plt.savefig(f"{save_path}/regret_maxmindist_plot.png")
    plt.close()
