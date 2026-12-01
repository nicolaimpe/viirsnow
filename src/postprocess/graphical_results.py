from copy import deepcopy

from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from postprocess.error_distribution import line_plot_rmse, plot_error_bars
from postprocess.general_purpose import AnalysisContainer
from postprocess.skill_scores import barplot_total_count, line_plot_f1_score
from products.snow_cover_product import MeteoFranceEvalSNPP

numbers_alphabet_dict = {0: "(a)", 1: "(b)", 2: "(c)", 3: "(d)", 4: "(e)", 5: "(f)"}


def plot_one_var_analysis(analysis: AnalysisContainer, analysis_var: str, axs: list[Axes]):
    titles_dict = {
        "Ref FSC [%]": "Reference FSC",
        "Aspect": "Aspect",
        "Landcover": "Landcover",
        "Slope [°]": "Slope",
        "View Zenith Angle [°]": "View Zenith Angle",
    }

    axs[0].set_title(titles_dict[analysis_var], fontweight="bold")
    if analysis_var == "View Zenith Angle [°]":
        analysis_sza = deepcopy(analysis)
        analysis_sza.products = [MeteoFranceEvalSNPP()]
        analysis = analysis_sza
    line_plot_f1_score(analysis=analysis, analysis_var=analysis_var, ax=axs[0])
    line_plot_rmse(analysis=analysis, analysis_var=analysis_var, ax=axs[1])
    plot_error_bars(analysis=analysis, analysis_var=analysis_var, ax=axs[2])
    barplot_total_count(analysis=analysis, analysis_var=analysis_var, ax=axs[-1])


def plot_grid(analysis: AnalysisContainer, params_list: list[str], axs: list[Axes]):

    for i, var in enumerate(params_list):
        axs[0, i].text(
            0.5, 1.17, f"({i + 1})", horizontalalignment="center", verticalalignment="top", transform=axs[0, i].transAxes
        )
        for j in range(len(axs[:, i])):
            axs[j, i].text(
                0.02,
                0.98,
                numbers_alphabet_dict[j],
                horizontalalignment="left",
                verticalalignment="top",
                transform=axs[j, i].transAxes,
            )

        plot_one_var_analysis(analysis, var, axs[:, i])
