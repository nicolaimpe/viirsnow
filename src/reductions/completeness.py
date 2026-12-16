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
from products.classes import (
    METEOFRANCE_ARCHIVE_CLASSES,
    METEOFRANCE_COMPOSITE_CLASSES,
    NASA_CLASSES,
    NODATA_NASA_CLASSES,
    S2_CLASSES,
)


def mask_of_pixels_of(value: int, data_array: xr.DataArray) -> xr.DataArray:
    return data_array == value


def mask_of_pixels_in_range(range: range, data_array: xr.DataArray) -> xr.DataArray:
    return (data_array >= range[0]) * (data_array <= range[-1])


class SnowCoverProductCompleteness:
    def __init__(
        self,
        classes: Dict[str, int | range],
        nodata_mapping: Tuple[str, ...] | None = None,
    ) -> None:
        self.classes = copy.deepcopy(classes)
        if nodata_mapping is not None:
            self.setup_nodata_classes(nodata_mapping=nodata_mapping)

    @property
    def max_fsc(self) -> int:
        return self.classes["snow_cover"][-1]

    @property
    def max_value(self) -> int:
        values = []
        for value in METEOFRANCE_ARCHIVE_CLASSES.values():
            if type(value) is not range:
                values.append(value[0])
            else:
                values.append(np.max(value))
        return int(np.max(values))

    def setup_nodata_classes(self, nodata_mapping: Tuple[str, ...]):
        if nodata_mapping is not None:
            new_nodata_values = ()
            if "nodata" in self.classes:
                new_nodata_values += self.classes["nodata"]

            for class_to_exclude_name in nodata_mapping:
                for value_to_exclude in self.classes[class_to_exclude_name]:
                    new_nodata_values += (value_to_exclude,)
                self.classes.pop(class_to_exclude_name)
            self.classes["nodata"] = new_nodata_values

    def mask_of_class(self, class_name: str, data_array: xr.DataArray) -> xr.DataArray:
        if type(self.classes[class_name]) is range:
            return mask_of_pixels_in_range(self.classes[class_name], data_array)
        else:
            summed_mask = xr.zeros_like(data_array, dtype=bool)
            for value in self.classes[class_name]:
                summed_mask += mask_of_pixels_of(value, data_array)
            return summed_mask

    @abc.abstractmethod
    def total_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        pass

    @abc.abstractmethod
    def total_no_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        pass

    def quantitative_mask(self, data_array: xr.DataArray):
        return mask_of_pixels_in_range(range(self.classes["no_snow"][0], self.classes["snow_cover"][-1] + 1), data_array)

    def count_valid_pixels(self, data_array: xr.DataArray, exclude_nodata: bool = False):
        if exclude_nodata:
            nodata_pixels = self.mask_of_class("nodata", data_array).sum().values
            n_pixels_tot = data_array.count().values - nodata_pixels

        else:
            n_pixels_tot = data_array.count().values
        return n_pixels_tot


class MeteoFranceArchiveCompleteness(SnowCoverProductCompleteness):
    def __init__(self) -> None:
        super().__init__(classes=METEOFRANCE_ARCHIVE_CLASSES, nodata_mapping=None)

    def total_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        snow_meteofrance = self.mask_of_class("snow_cover", data_array) | self.mask_of_class("forest_with_snow", data_array)
        return snow_meteofrance

    def total_no_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        no_snow_meteofrance = (
            self.mask_of_class("no_snow", data_array)
            | self.mask_of_class("forest_without_snow", data_array)
            | self.mask_of_class("water", data_array)
        )
        return no_snow_meteofrance


class MeteoFranceCompositeCompleteness(SnowCoverProductCompleteness):
    def __init__(self) -> None:
        super().__init__(classes=METEOFRANCE_COMPOSITE_CLASSES, nodata_mapping=None)

    def total_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        snow_meteofrance = self.mask_of_class("snow_cover", data_array)
        return snow_meteofrance

    def total_no_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        no_snow_meteofrance = (
            self.mask_of_class("no_snow", data_array)
            | self.mask_of_class("water", data_array)
            | self.mask_of_class("forest_without_snow", data_array)
        )
        return no_snow_meteofrance


class NASACompleteness(SnowCoverProductCompleteness):
    def __init__(self) -> None:
        super().__init__(classes=NASA_CLASSES, nodata_mapping=NODATA_NASA_CLASSES)

    def total_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        snow_nasa = self.mask_of_class("snow_cover", data_array)
        return snow_nasa

    def total_no_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        no_snow_nasa = self.mask_of_class("no_snow", data_array) | self.mask_of_class("water", data_array)
        return no_snow_nasa


class S2Completeness(SnowCoverProductCompleteness):
    def __init__(self) -> None:
        super().__init__(classes=S2_CLASSES)

    def total_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        snow_s2 = self.mask_of_class("snow_cover", data_array)
        return snow_s2

    def total_no_snow_mask(self, data_array: xr.DataArray) -> xr.DataArray:
        no_snow_s2 = self.mask_of_class("no_snow", data_array)
        return no_snow_s2
