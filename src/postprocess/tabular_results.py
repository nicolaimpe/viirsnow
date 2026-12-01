import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pandas.io.formats.style import Styler

from postprocess.error_distribution import compute_uncertainty_results_df
from postprocess.general_purpose import AnalysisContainer, open_reduced_dataset
from postprocess.skill_scores import compute_contingency_results_df, compute_n_pixels_results_df


def fancy_table(
    dataframe_to_print: pd.DataFrame, color_maps: dict[str, str], vmins: dict[str, str], vmaxs: dict[str, str]
) -> Styler:
    # Apply gradient coloring
    styled_df = dataframe_to_print.style

    for col, cmap in color_maps.items():
        if col in dataframe_to_print.columns:
            styled_df = styled_df.background_gradient(subset=[col], cmap=cmap, vmin=vmins[col], vmax=vmaxs[col])

    styled_df = styled_df.set_properties(align="center", **{"text-align": "center"})  # Center-align all text
    styled_df = styled_df.set_table_styles(
        [
            {
                "selector": "th",
                "props": [
                    ("background-color", "lightgrey"),
                    ("color", "black"),
                    ("font-weight", "bold"),
                    ("width", "75px"),
                    ("text-align", "center"),
                    ("text-usetex", True),
                ],
            }
        ]
    )
    # Compact DataFrame
    styled_df = styled_df.hide(level=None)

    def smart_format(x):
        # small or large numbers → scientific
        if type(x) is str:
            return x
        if abs(x) >= 1e4 or (abs(x) > 0 and abs(x) < 0.001):
            return f"{x:.2e}"
        else:
            return f"{x:.2f}"

    styled_df.format({k: smart_format for k in dataframe_to_print.columns})
    return styled_df


def fancy_table_tot(dataframe_to_print: pd.DataFrame) -> Styler:
    # Get the built-in RdYlGn colormap
    base_cmap = plt.get_cmap("RdYlGn")

    # Sample the three anchor colors from RdYlGn:
    red = base_cmap(0.0)  # left end
    yellow = base_cmap(0.5)  # center (yellow in RdYlGn)
    green = base_cmap(1.0)  # right end
    colors_biais = [red, yellow, green, yellow, red]

    cmap_biais = LinearSegmentedColormap.from_list("green_center", colors_biais, N=256)
    color_maps = {
        "Accuracy": "RdYlGn",
        "F1-score": "RdYlGn",
        "Commission Error": "RdYlGn_r",  # Lower is better
        "Omission Error": "RdYlGn_r",
        "Bias [%]": cmap_biais,
        "RMSE [%]": "RdYlGn_r",
    }
    vmins = {
        "Accuracy": 0.6,  # Higher is better
        "F1-score": 0.6,
        "Commission Error": 0,  # Lower is better (reversed Reds)
        "Omission Error": 0,
        "Bias [%]": -5,
        "RMSE [%]": 5,
    }
    vmaxs = {
        "Accuracy": 1,  # Higher is better
        "F1-score": 1,
        "Commission Error": 0.3,  # Lower is better
        "Omission Error": 0.3,
        "Bias [%]": 5,
        "RMSE [%]": 30,
    }

    # Build the colormap

    # Apply gradient coloring
    return fancy_table(dataframe_to_print=dataframe_to_print, color_maps=color_maps, vmins=vmins, vmaxs=vmaxs)


def analysis_to_dataframe(analysis: AnalysisContainer, analysis_type: str, selection: slice):

    ds_list = [
        open_reduced_dataset(
            prod,
            analysis_folder=analysis.analysis_folder,
            analysis_type=analysis_type if analysis_type != "n_pixels" else "confusion_table",
            winter_year=analysis.winter_year,
            grid=analysis.grid,
        )
        .set_xindex("altitude_min")
        .set_xindex("ref_fsc_max")
        .sel(selection)
        for prod in analysis.products
    ]
    if analysis_type == "uncertainty":
        return compute_uncertainty_results_df(snow_cover_products=analysis.products, metric_datasets=ds_list)
    elif analysis_type == "confusion_table":
        return compute_contingency_results_df(snow_cover_products=analysis.products, metric_datasets=ds_list)
    elif analysis_type == "n_pixels":
        return compute_n_pixels_results_df(snow_cover_products=analysis.products, metric_datasets=ds_list)


def global_score_dataframe(analysis: AnalysisContainer):
    df_list = []
    selection = dict(
        altitude_min=slice(900, None),
        time=slice(f"{analysis.winter_year.from_year}-11-01", f"{analysis.winter_year.to_year}-06-30"),
    )
    df_unc = analysis_to_dataframe(analysis=analysis, analysis_type="uncertainty", selection=selection)
    df_cont = analysis_to_dataframe(analysis=analysis, analysis_type="confusion_table", selection=selection)
    df_n_pixels = analysis_to_dataframe(analysis=analysis, analysis_type="n_pixels", selection=selection)
    df_unc = df_unc[["bias", "rmse"]]
    df_n_pixels = df_n_pixels[["n_tot_pixels", "n_snow_pixels"]]
    df_n_pixels["percentage_snow_pixels"] = df_n_pixels["n_snow_pixels"] / df_n_pixels["n_tot_pixels"] * 100
    df_n_pixels = df_n_pixels[["n_tot_pixels", "percentage_snow_pixels"]]

    df_tot = pd.concat(
        [
            df_cont[["product"]],
            df_n_pixels,
            df_cont[["f1_score", "commission_error", "omission_error"]],
            df_unc,
        ],
        axis=1,
    )

    df_tot = df_tot.rename(
        columns={
            "product": "Product",
            "n_tot_pixels": "N pixels",
            "percentage_snow_pixels": "% Snow Cover",
            "f1_score": "F1-score",
            "commission_error": "Commission Error",
            "omission_error": "Omission Error",
            "bias": "Bias [%]",
            "rmse": "RMSE [%]",
        }
    )

    df_list.append(df_tot)
    df_resume = pd.concat(df_list, ignore_index=True)
    return df_resume


def lookup_error_table_simple(analysis: AnalysisContainer):
    df_list = []
    refs = ["1-99 \%", "0-100 \%"]
    for i, ref in enumerate([slice(26, 100), slice(None, None)]):
        for f in ["forest", "open"]:
            for asp in ["N", "S"]:
                # for t in [ '2023-12',  '2024-04']:
                # print(f,asp,ref)
                selection = dict(
                    altitude_min=slice(900, None),
                    time=slice("2023-11-01", "2024-06-30"),
                    ref_fsc_max=ref,
                    landcover=f,
                    aspect=asp,
                )
                df_unc = analysis_to_dataframe(analysis=analysis, analysis_type="uncertainty", selection=selection)
                df_cont = analysis_to_dataframe(analysis=analysis, analysis_type="confusion_table", selection=selection)
                df_n_pixels = analysis_to_dataframe(analysis=analysis, analysis_type="n_pixels", selection=selection)
                df_cont["Reference FSC"] = refs[i]
                df_unc = df_unc[["bias", "rmse"]]
                df_n_pixels = df_n_pixels[["n_tot_pixels", "n_snow_pixels"]]
                df_n_pixels["percentage_snow_pixels"] = df_n_pixels["n_snow_pixels"] / df_n_pixels["n_tot_pixels"] * 100
                df_n_pixels = df_n_pixels[["n_tot_pixels", "percentage_snow_pixels"]]

                df_tot = pd.concat(
                    [
                        df_cont[["Reference FSC", "landcover", "aspect"]],
                        df_n_pixels,
                        df_cont[["f1_score", "commission_error", "omission_error"]],
                        df_unc,
                    ],
                    axis=1,
                )

                df_tot = df_tot.rename(
                    columns={
                        "landcover": "Landcover",
                        "aspect": "Aspect",
                        "n_tot_pixels": "N pixels",
                        "percentage_snow_pixels": "% Snow Cover",
                        "f1_score": "F1-score",
                        "commission_error": "Commission Error",
                        "omission_error": "Omission Error",
                        "bias": "Bias [%]",
                        "rmse": "RMSE [%]",
                    }
                )

                if df_tot.loc[0, "Landcover"] == "forest":
                    df_tot["Landcover"] = "Forest"
                elif df_tot.loc[0, "Landcover"] == "no_forest":
                    df_tot["Landcover"] = "Open"
                df_list.append(df_tot)
    df_resume = pd.concat(df_list, ignore_index=True)
    return df_resume
