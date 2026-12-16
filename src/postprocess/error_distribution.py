import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from xarray.groupers import BinGrouper

from postprocess.general_purpose import AnalysisContainer, open_reduced_dataset_for_plot
from products.snow_cover_product import SnowCoverProduct
from reductions.statistics_base import EvaluationVsHighResBase


def postprocess_uncertainty_analysis(
    snow_cover_products: list[SnowCoverProduct],
    metrics_datasets: list[xr.Dataset],
    analysis_var: str | BinGrouper,
) -> xr.Dataset:
    reduced_datasets = []
    for product, metrics in zip(snow_cover_products, metrics_datasets):
        bias_rmse = metrics.groupby(analysis_var).map(histograms_to_stats)
        reduced_datasets.append(bias_rmse)

    concatenated = xr.concat(
        reduced_datasets, pd.Index([product.name for product in snow_cover_products], name="product"), coords="minimal"
    )

    concatenated = concatenated.reindex({"Aspect": EvaluationVsHighResBase.regular_8_aspect_bins().labels})

    return concatenated


def histograms_to_stats(metrics_ds: xr.DataArray, plow: int = 5, phigh: int = 95) -> npt.NDArray:
    all_dims = list(metrics_ds.sizes.keys())
    all_dims.remove("residual_bins")
    metrics_squeezed = metrics_ds.sum(dim=all_dims)
    distribution = np.repeat(
        metrics_ds.coords["residual_bins"].values, metrics_squeezed["n_occurrences"].values.astype(np.int64)
    )
    bias = np.mean(distribution)
    rmse = np.sqrt(np.mean((distribution) ** 2))
    unbiased_rmse = np.sqrt(np.mean((distribution - bias) ** 2))
    if len(distribution) == 0:
        low_percentile = np.nan
        high_percentile = np.nan
    else:
        low_percentile = np.percentile(distribution, q=plow)
        high_percentile = np.percentile(distribution, q=phigh)
    return xr.Dataset(
        {"bias": bias, "rmse": rmse, "unbiased_rmse": unbiased_rmse, f"p{plow}": low_percentile, f"p{phigh}": high_percentile}
    )


def scatter_to_biais(dataset: xr.Dataset) -> xr.DataArray:
    data_array = dataset.data_vars["n_occurrences"].sum(dim=("forest_mask_bins", "sub_roi_bins", "aspect_bins", "time"))
    residual_bins = np.arange(-100, 101)

    occurrences_per_residual_bins = np.zeros_like(residual_bins)
    for i, b in enumerate(residual_bins):
        occurrences_per_residual_bins[i] = np.trace(data_array.values, offset=b + data_array.ref_bins.values[0])
    out_data_array = xr.DataArray(data=occurrences_per_residual_bins, coords={"residual_bins": residual_bins})
    return xr.Dataset({"n_occurrences": out_data_array})


def plot_error_bars(analysis: AnalysisContainer, analysis_var: str, ax: plt.Axes):
    percentile_min, percentile_max = 5, 95
    cap_width = 0.2
    n_prods = len(analysis.products)
    offset = round(-cap_width / 2 * (n_prods - 1), 1)

    sample_dataset = open_reduced_dataset_for_plot(
        product=analysis.products[0],
        analysis_folder=analysis.analysis_folder,
        analysis_type="uncertainty",
        winter_year=analysis.winter_year,
        grid=analysis.grid,
    )
    analysis_coords = sample_dataset.coords[analysis_var].values
    x_positions = np.arange(len(analysis_coords))

    horizontal_space_plot = 1 if len(analysis_coords) > 2 else (1 + n_prods) * cap_width
    ax.set_xlim(x_positions[0] - horizontal_space_plot, x_positions[-1] + horizontal_space_plot)
    p1 = ax.transData.transform((0, 0))
    p2 = ax.transData.transform((cap_width / 2, 0))

    for product in analysis.products:
        metrics_dataset = open_reduced_dataset_for_plot(
            product=product,
            analysis_folder=analysis.analysis_folder,
            analysis_type="uncertainty",
            winter_year=analysis.winter_year,
            grid=analysis.grid,
        )

        stats = metrics_dataset.groupby(analysis_var).map(histograms_to_stats, plow=percentile_min, phigh=percentile_max)
        stats = stats.reindex({"Aspect": EvaluationVsHighResBase.regular_8_aspect_bins().labels})

        ax.errorbar(
            x=x_positions + offset,
            y=stats.data_vars["bias"],
            yerr=[np.abs(stats.data_vars[f"p{percentile_min}"]), stats.data_vars[f"p{percentile_max}"]],
            capsize=(p2[0] - p1[0]) * 72 / ax.figure.dpi,
            capthick=4,
            linewidth=4,
            color=product.plot_color,
            fmt="o",
            markersize=6,
            markerfacecolor=product.plot_color,
            markeredgecolor=product.plot_color,
            zorder=3,
        )
        offset += cap_width
    ax.set_xticks(x_positions, labels=analysis_coords)

    ax.set_ylim(-70, 70)
    ax.set_ylabel("Residuals [% FSC]")
    (l1,) = ax.plot([0, 1], [0, 1], c="gray", lw=1e-12)
    (l2,) = ax.plot(0, 0, c="gray", markersize=1e-12)
    ax.legend(
        [l1, l2],
        [f"P{percentile_min} and P{percentile_max}", "bias"],
        handler_map={l1: HandlerSpan(), l2: HandlerPoint()},
    )
    ax.grid(axis="y")


class HandlerSpan(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        a_list = []

        a_list.append(
            Line2D(np.array([0.5, 0.5]) * width - xdescent, np.array([-0.5, 1.5]) * height - ydescent)
        )  # top vert line

        a_list.append(
            Line2D(np.array([0.38, 0.62]) * width - xdescent, np.array([1.5, 1.5]) * height - ydescent)
        )  # top whisker

        a_list.append(
            Line2D(np.array([0.38, 0.62]) * width - xdescent, np.array([-0.5, -0.5]) * height - ydescent)
        )  # bottom whisker

        # a_list.append(matplotlib.lines.Line2D(np.array([0,1])*width-xdescent,
        #                                       np.array([0.5,0.5])*height-ydescent, lw=2)) # median
        for a in a_list:
            a.set_color(orig_handle.get_color())
        return a_list


class HandlerPoint(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        a_list = []

        a_list.append(
            Line2D(
                np.array([0.5]) * width - xdescent,
                np.array([0.5]) * height - ydescent,
                color="gray",
                marker=".",
                linestyle="None",
            )
        )  # mean point
        for a in a_list:
            a.set_color(orig_handle.get_color())
        return a_list


def line_plot_rmse(analysis: AnalysisContainer, analysis_var: str, ax: Axes, common_days: list | None = None, fmt: str = "-o"):

    metrics_datasets = [
        open_reduced_dataset_for_plot(
            product=prod,
            analysis_folder=analysis.analysis_folder,
            analysis_type="uncertainty",
            winter_year=analysis.winter_year,
            grid=analysis.grid,
        ).load()
        for prod in analysis.products
    ]
    if common_days is not None:
        metrics_datasets = [ms.sel(time=common_days) for ms in metrics_datasets]
    biais_rmse = postprocess_uncertainty_analysis(
        analysis.products, metrics_datasets=metrics_datasets, analysis_var=analysis_var
    )

    x_coords_unc = biais_rmse.coords[analysis_var].values

    for prod in analysis.products:
        ax.plot(
            x_coords_unc,
            biais_rmse.data_vars["rmse"].sel(product=prod.name),
            fmt,
            color=prod.plot_color,
            markersize=7,
            lw=3,
        )

    ax.grid(True)
    ax.set_ylim(5, 30)
    ax.set_xlim(-0.5, biais_rmse.sizes[analysis_var] - 0.5)
    ax.set_ylabel("RMSE [% FSC]")
    ax.legend([Line2D([0], [0], linestyle="-", color="gray")], ["RMSE"])


def compute_uncertainty_results_df(snow_cover_products: list[SnowCoverProduct], metric_datasets: list[xr.Dataset]):
    reduced_datasets = []
    for dataset in metric_datasets:
        reduced_datasets.append(histograms_to_stats(dataset.groupby("time.month").sum()))
    concatenated = xr.concat(
        reduced_datasets, pd.Index([prod.prod_id for prod in snow_cover_products], name="product"), coords="minimal"
    )
    reduced_df = concatenated.to_dataframe().reset_index("product")
    return reduced_df
