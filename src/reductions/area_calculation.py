import abc
import copy
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import xarray as xr
from mountain_data_binner.mountain_binner import MountainBinner, MountainBinnerConfig
from pyproj import Geod, Transformer
from rasterio.features import shapes
from shapely import unary_union
from shapely.geometry import shape
from shapely.ops import transform as shapely_transform

from logger_setup import default_logger as logger
from reductions.completeness import SnowCoverProductCompleteness
from reductions.statistics_base import EvaluationConfig, EvaluationVsHighResBase


def compute_percentage_of_mask(mask: xr.DataArray, n_pixels_tot: int) -> float:
    return mask.sum().values / n_pixels_tot * 100


def compute_area_of_class_mask(mask: xr.DataArray) -> float:
    gsd = mask.rio.resolution()
    return mask.sum().values * np.abs(math.prod(gsd))


def compute_area_of_class_precise(
    analyzer: SnowCoverProductCompleteness, input_data_array: xr.DataArray, class_name: str = "clouds"
):

    class_mask = analyzer.mask_of_class(class_name, input_data_array)

    polygons = []
    for geom, val in shapes(class_mask.astype("u1").values, transform=input_data_array.rio.transform()):
        if val:  # only take mask pixels (val == 1)
            polygons.append(shape(geom))

    # merge into one geometry if many (optional)

    union_geom = unary_union(polygons)  # geometry in UTM coords

    # transform to lon/lat (EPSG:4326)
    transformer = Transformer.from_crs(input_data_array.rio.crs, "EPSG:4326", always_xy=True)

    def proj_to_lonlat(x, y, z=None):
        return transformer.transform(x, y)

    lonlat_geom = shapely_transform(proj_to_lonlat, union_geom)

    # compute ellipsoidal area (pyproj.Geod)
    geod = Geod(ellps="WGS84")
    # pyproj.Geod.geometry_area_perimeter returns (area, perimeter) for shapely geometries
    area, _ = geod.geometry_area_perimeter(lonlat_geom)
    return xr.DataArray(abs(area))


class AreaCalculator:
    def __init__(
        self,
        evaluation_config: EvaluationConfig,
        eval_analyzer: SnowCoverProductCompleteness,
    ) -> None:

        self.config = evaluation_config
        self.eval_analyzer = eval_analyzer

    def _all_statistics(self, dataset: xr.Dataset, exclude_nodata: bool = False) -> Dict[str, float]:
        results_coords = xr.Coordinates({"class_name": list(self.eval_analyzer.classes.keys())})

        results_dataset = xr.Dataset(
            {
                "n_pixels_class": xr.DataArray(np.nan, coords=results_coords, attrs={"units": "-"}),
                "percentage": xr.DataArray(np.nan, coords=results_coords, attrs={"units": "%"}),
                "surface": xr.DataArray(np.nan, coords=results_coords, attrs={"units": "m²"}),
            }
        )
        n_pixels_tot = self.eval_analyzer.count_valid_pixels(
            dataset.data_vars["snow_cover_fraction"], exclude_nodata=exclude_nodata
        )

        for class_name in self.eval_analyzer.classes:
            if class_name == "nodata" and exclude_nodata:
                continue
            class_mask = self.eval_analyzer.mask_of_class(class_name, dataset.data_vars["snow_cover_fraction"])
            results_dataset.data_vars["n_pixels_class"].loc[class_name] = class_mask.sum().values
            results_dataset.data_vars["percentage"].loc[class_name] = compute_percentage_of_mask(class_mask, n_pixels_tot)
            results_dataset.data_vars["surface"].loc[class_name] = compute_area_of_class_mask(class_mask)
        return results_dataset

    def area_of_class(self, class_name: str, data_array: xr.DataArray) -> float:
        return compute_area_of_class_mask(self.eval_analyzer.mask_of_class(class_name=class_name, data_array=data_array))

    def snow_area(self, snow_cover_data_array: xr.DataArray, consider_fraction: bool = True) -> float:
        snow_mask = self.eval_analyzer.mask_of_class("snow_cover", snow_cover_data_array)
        if consider_fraction:
            snow_cover_data_array = snow_cover_data_array / self.eval_analyzer.classes["snow_cover"][-1]
            snow_cover_extent = compute_area_of_class_mask(snow_cover_data_array.where(snow_mask))
        else:
            snow_cover_extent = compute_area_of_class_mask(snow_mask)
        return snow_cover_extent

    def day_statistics_with_params(
        self, dataset: xr.Dataset, analysis_bin_dict: dict[str, xr.groupers.Grouper], exclude_nodata: bool = False
    ):
        logger.info(f"Processing time: {dataset.coords['time'].values[0].astype('M8[D]').astype('O')}")
        return dataset.groupby(analysis_bin_dict).map(self._all_statistics, exclude_nodata=exclude_nodata)

    def day_statistics_without_params(self, dataset: xr.Dataset, exclude_nodata: bool = False):
        logger.info(f"Processing time: {dataset.coords['time'].values[0].astype('M8[D]').astype('O')}")
        return self._all_statistics(data_array=dataset, exclude_nodata=exclude_nodata)

    def index_and_rename_sza_coords(self, binned_data: xr.Dataset) -> xr.Dataset:
        bd = binned_data
        bd = bd.assign_coords(sensor_zenith_min=("sensor_zenith_bins", EvaluationVsHighResBase.sensor_zenith_bins().bins[:-1]))
        bd = bd.assign_coords(sensor_zenith_max=("sensor_zenith_bins", EvaluationVsHighResBase.sensor_zenith_bins().bins[1:]))
        bd = bd.set_xindex("sensor_zenith_min")
        bd = bd.set_xindex("sensor_zenith_max")
        return bd

    def year_temporal_analysis(
        self,
        snow_cover_product_time_series: xr.Dataset,
        exclude_nodata: bool = False,
        netcdf_export_path: str | None = None,
        period: slice | None = None,
        config: EvaluationConfig | None = None,
    ):
        if period is not None:
            snow_cover_product_time_series = snow_cover_product_time_series.sel(time=period)
        if config is not None:
            mountain_binner = MountainBinner(
                MountainBinnerConfig(**{k: v for k, v in config.__dict__.items() if k in MountainBinnerConfig().__dict__})
            )

            data_bins = mountain_binner.create_default_bin_dict_from_config(altitude_step=900)
            combined_dataset_and_auxiliary = mountain_binner.stack_auxiliary_data(
                distributed_data=snow_cover_product_time_series
            )
            if config.sensor_zenith_analysis:
                combined_dataset_and_auxiliary = combined_dataset_and_auxiliary.assign(
                    {"sensor_zenith": snow_cover_product_time_series["sensor_zenith_angle"]}
                )
                data_bins.update(sensor_zenith=EvaluationVsHighResBase.sensor_zenith_bins())
            year_results_dataset = combined_dataset_and_auxiliary.groupby("time").map(
                self.day_statistics_with_params, analysis_bin_dict=data_bins, exclude_nodata=exclude_nodata
            )
        else:
            year_results_dataset = snow_cover_product_time_series.groupby("time").map(
                self.day_statistics_without_params, exclude_nodata=exclude_nodata
            )

        year_results_dataset = mountain_binner.rename_coords(binned_data=year_results_dataset)

        if self.config.sensor_zenith_analysis:
            year_results_dataset = self.index_and_rename_sza_coords(binned_data=year_results_dataset)
        if netcdf_export_path is not None:
            year_results_dataset.to_netcdf(Path(netcdf_export_path))
