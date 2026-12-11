"""Data loaders compatible with `meridian.data.load`."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass
class CoordToColumns:
    """Maps Meridian logical coordinates to CSV / DataFrame column names."""

    time: str = "time"
    geo: str | None = "geo"
    kpi: str = "kpi"
    population: str | None = "population"
    revenue_per_kpi: str | None = None
    controls: Sequence[str] = field(default_factory=list)
    media: Sequence[str] = field(default_factory=list)
    media_spend: Sequence[str] = field(default_factory=list)
    reach: Sequence[str] = field(default_factory=list)
    frequency: Sequence[str] = field(default_factory=list)
    rf_spend: Sequence[str] = field(default_factory=list)
    organic_media: Sequence[str] = field(default_factory=list)
    non_media_treatments: Sequence[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "geo": self.geo,
            "time": self.time,
            "kpi": self.kpi,
            "population": self.population,
            "revenue_per_kpi": self.revenue_per_kpi,
            "media": list(self.media),
            "media_spend": list(self.media_spend),
            "controls": list(self.controls),
            "reach": list(self.reach),
            "frequency": list(self.frequency),
            "rf_spend": list(self.rf_spend),
            "organic_media": list(self.organic_media),
            "non_media_treatments": list(self.non_media_treatments),
        }


@dataclass
class InputData:
    """Validated input dataset handle consumed by `Meridian`."""

    csv_path: str
    data_config: dict[str, Any]
    kpi_type: str = "revenue"
    _temp_dir: tempfile.TemporaryDirectory | None = field(default=None, repr=False)

    @property
    def data_config_json(self) -> str:
        return json.dumps(self.data_config)

    @property
    def media_channels(self) -> list[str]:
        m2c = self.data_config.get("media_to_channel") or {}
        if m2c:
            return sorted(set(m2c.values()))
        return list(self.data_config.get("coord_to_columns", {}).get("media", []))

    @property
    def rf_channels(self) -> list[str]:
        r2c = self.data_config.get("reach_to_channel") or {}
        if r2c:
            return sorted(set(r2c.values()))
        return list(self.data_config.get("coord_to_columns", {}).get("reach", []))


def _build_data_config(
    coord_to_columns: CoordToColumns,
    media_to_channel: Mapping[str, str] | None = None,
    media_spend_to_channel: Mapping[str, str] | None = None,
    reach_to_channel: Mapping[str, str] | None = None,
    frequency_to_channel: Mapping[str, str] | None = None,
    rf_spend_to_channel: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "coord_to_columns": coord_to_columns.to_dict(),
        "media_to_channel": dict(media_to_channel or {}),
        "media_spend_to_channel": dict(media_spend_to_channel or {}),
        "reach_to_channel": dict(reach_to_channel or {}),
        "frequency_to_channel": dict(frequency_to_channel or {}),
        "rf_spend_to_channel": dict(rf_spend_to_channel or {}),
    }


class CsvDataLoader:
    """Loads MMM data directly from a CSV file (Drop-in for `meridian.data.load.CsvDataLoader`)."""

    def __init__(
        self,
        csv_path: str | os.PathLike[str],
        coord_to_columns: CoordToColumns,
        kpi_type: str = "revenue",
        media_to_channel: Mapping[str, str] | None = None,
        media_spend_to_channel: Mapping[str, str] | None = None,
        reach_to_channel: Mapping[str, str] | None = None,
        frequency_to_channel: Mapping[str, str] | None = None,
        rf_spend_to_channel: Mapping[str, str] | None = None,
    ) -> None:
        self.csv_path = str(Path(csv_path))
        self.coord_to_columns = coord_to_columns
        self.kpi_type = kpi_type
        self.data_config = _build_data_config(
            coord_to_columns,
            media_to_channel=media_to_channel,
            media_spend_to_channel=media_spend_to_channel,
            reach_to_channel=reach_to_channel,
            frequency_to_channel=frequency_to_channel,
            rf_spend_to_channel=rf_spend_to_channel,
        )

    def load(self) -> InputData:
        if not Path(self.csv_path).exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        return InputData(
            csv_path=self.csv_path,
            data_config=self.data_config,
            kpi_type=self.kpi_type,
        )


class DataFrameDataLoader:
    """Loads MMM data from a pandas DataFrame (Drop-in for `meridian.data.load.DataFrameDataLoader`)."""

    def __init__(
        self,
        df: Any,
        coord_to_columns: CoordToColumns,
        kpi_type: str = "revenue",
        media_to_channel: Mapping[str, str] | None = None,
        media_spend_to_channel: Mapping[str, str] | None = None,
        reach_to_channel: Mapping[str, str] | None = None,
        frequency_to_channel: Mapping[str, str] | None = None,
        rf_spend_to_channel: Mapping[str, str] | None = None,
    ) -> None:
        self.df = df
        self.coord_to_columns = coord_to_columns
        self.kpi_type = kpi_type
        self.data_config = _build_data_config(
            coord_to_columns,
            media_to_channel=media_to_channel,
            media_spend_to_channel=media_spend_to_channel,
            reach_to_channel=reach_to_channel,
            frequency_to_channel=frequency_to_channel,
            rf_spend_to_channel=rf_spend_to_channel,
        )

    def load(self) -> InputData:
        tmp_dir = tempfile.TemporaryDirectory(prefix="rust_meridian_df_")
        csv_path = os.path.join(tmp_dir.name, "input.csv")
        if hasattr(self.df, "to_csv"):
            self.df.to_csv(csv_path, index=False)
        else:
            raise TypeError(
                "DataFrameDataLoader expects a pandas-like DataFrame with `.to_csv()`."
            )
        return InputData(
            csv_path=csv_path,
            data_config=self.data_config,
            kpi_type=self.kpi_type,
            _temp_dir=tmp_dir,
        )
