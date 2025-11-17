import datetime
import json
from typing import Self

from pydantic import BaseModel

from lib.utils import get_dataset_path


class DatasetMetadata(BaseModel):
    country: str
    city: str
    street: str
    aqicn_url: str
    latitude: float
    longitude: float
    min_date: datetime.date
    max_date: datetime.date
    base_path: str | None = None

    @classmethod
    def load(cls, country: str, city: str, street: str) -> Self:
        base_path = get_dataset_path(country, city, street)
        metadata_path = base_path / "metadata.json"
        with open(metadata_path) as f:
            metadata = cls.model_validate(json.loads(f.read()))
        metadata.base_path = str(base_path)
        return metadata

    def save(self) -> None:
        with open(self.get_metadata_uri(), "w+") as f:
            f.write(self.model_dump_json())

    def get_aq_ds_uri(self) -> str:
        if self.base_path is None:
            self._set_base_path()

        assert self.base_path
        return self.base_path + "/aq.lance"

    def get_weather_ds_uri(self) -> str:
        if self.base_path is None:
            self._set_base_path()

        assert self.base_path
        return self.base_path + "/weather.lance"

    def get_metadata_uri(self) -> str:
        if self.base_path is None:
            self._set_base_path()

        assert self.base_path
        return self.base_path + "/metadata.json"

    def _set_base_path(self) -> None:
        self.base_path = str(get_dataset_path(self.country, self.city, self.street))
