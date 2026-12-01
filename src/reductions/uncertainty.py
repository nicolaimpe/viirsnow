from typing import Dict

import numpy as np
import xarray as xr
from xarray.groupers import BinGrouper

from logger_setup import default_logger as logger
from reductions.statistics_base import EvaluationVsHighResBase


class Uncertainty(EvaluationVsHighResBase):
    @staticmethod
    def residual_bins():
        return BinGrouper(np.arange(-101, 101, 1), labels=np.arange(-100, 101, 1))

    def time_step_analysis(
        self, dataset: xr.Dataset, bins_dict: dict[str, xr.groupers.Grouper], mask: xr.DataArray | None = None
    ):
        logger.info(f"Processing time of the year {dataset.coords['time'].values[0].astype('M8[D]').astype('O')}")

        quant_mask_eval = self.eval_analyzer.quantitative_mask(dataset.data_vars["eval"])
        if mask is not None:
            quant_mask_eval = quant_mask_eval & ~mask.sel(time=dataset.coords["time"])

        valid_eval = dataset.data_vars["eval"].where(quant_mask_eval)
        valid_eval = valid_eval * 100 / self.eval_analyzer.max_fsc

        quant_mask_ref = self.ref_analyzer.quantitative_mask(dataset.data_vars["ref"])
        if mask is not None:
            quant_mask_ref = quant_mask_ref & ~mask.sel(time=dataset.coords["time"])
        valid_ref = dataset.data_vars["ref"].where(quant_mask_ref)
        valid_ref = valid_ref * 100 / self.ref_analyzer.max_fsc

        dataset = dataset.assign(residual=valid_eval - valid_ref)

        n_intersecting_pixels = (quant_mask_eval & quant_mask_ref).sum()
        if n_intersecting_pixels < 2:
            logger.info("No intersection found on this day. Returning a zeros array.")
            dummy_dict = {k + "_bins": v.labels for k, v in bins_dict.items()}
            dummy_dict.update({"residual_bins": [0]})
            return xr.DataArray(name="n_occurrences", data=np.nan, coords=xr.Coordinates(dummy_dict))
        if "spatial_ref" in dataset.coords:
            dataset = dataset.drop_vars("spatial_ref")
        if "Projection" in dataset.coords:
            dataset = dataset.drop_vars("Projection")
        histograms = dataset.groupby(bins_dict).map(self.compute_residual_histogram)
        return histograms

    def compute_residual_histogram(self, dataset: xr.Dataset):
        if dataset.data_vars["residual"].count() == 0:
            out_dataset = xr.DataArray(
                name="n_occurrences", data=np.nan, coords={"residual_bins": [0]}, dims=("residual_bins",)
            )
        else:
            out_dataset = dataset.groupby(residual=self.residual_bins()).map(self.count_residual_bin)

        return out_dataset

    def count_residual_bin(self, dataset: xr.Dataset):
        return dataset.data_vars["residual"].count().rename("n_occurrences")
