# This source code is provided for the purposes of scientific reproducibility
# under the following limited license from Element AI Inc. The code is an
# implementation of the N-BEATS model (Oreshkin et al., N-BEATS: Neural basis
# expansion analysis for interpretable time series forecasting,
# https://arxiv.org/abs/1905.10437). The copyright to the source code is
# licensed under the Creative Commons - Attribution-NonCommercial 4.0
# International license (CC BY-NC 4.0):
# https://creativecommons.org/licenses/by-nc/4.0/.  Any commercial use (whether
# for the benefit of third parties or internally in production) requires an
# explicit license. The subject-matter of the N-BEATS model and associated
# materials are the property of Element AI Inc. and may be subject to patent
# protection. No license to patents is granted hereunder (whether express or
# implied). Copyright © 2020 Element AI Inc. All rights reserved.

"""
M4 Dataset
"""
import logging
import os
import csv
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pathlib
import sys
from urllib import request


_M4_DATASET_CACHE = {}


def url_file_name(url: str) -> str:
    """
    Extract file name from url.

    :param url: URL to extract file name from.
    :return: File name.
    """
    return url.split('/')[-1] if len(url) > 0 else ''


def download(url: str, file_path: str) -> None:
    """
    Download a file to the given path.

    :param url: URL to download
    :param file_path: Where to download the content.
    """

    def progress(count, block_size, total_size):
        progress_pct = float(count * block_size) / float(total_size) * 100.0
        sys.stdout.write('\rDownloading {} to {} {:.1f}%'.format(url, file_path, progress_pct))
        sys.stdout.flush()

    if not os.path.isfile(file_path):
        opener = request.build_opener()
        opener.addheaders = [('User-agent', 'Mozilla/5.0')]
        request.install_opener(opener)
        pathlib.Path(os.path.dirname(file_path)).mkdir(parents=True, exist_ok=True)
        f, _ = request.urlretrieve(url, file_path, progress)
        sys.stdout.write('\n')
        sys.stdout.flush()
        file_info = os.stat(f)
        logging.info(f'Successfully downloaded {os.path.basename(file_path)} {file_info.st_size} bytes.')
    else:
        file_info = os.stat(file_path)
        logging.info(f'File already exists: {file_path} {file_info.st_size} bytes.')


@dataclass()
class M4Dataset:
    ids: np.ndarray
    groups: np.ndarray
    frequencies: np.ndarray
    horizons: np.ndarray
    values: np.ndarray

    @staticmethod
    def load(training: bool = True, dataset_file: str = '../dataset/m4',
             group_name: str = None) -> 'M4Dataset':
        """
        Load an M4 split.

        :param training: Load training part if training is True, test part otherwise.
        :param dataset_file: Directory containing the M4 files.
        :param group_name: Optional seasonal group to load. Supplying it avoids
            loading unrelated frequencies into memory.
        """
        dataset_file = os.path.abspath(dataset_file)
        cache_key = (dataset_file, bool(training), group_name)
        if cache_key in _M4_DATASET_CACHE:
            return _M4_DATASET_CACHE[cache_key]

        info_file = os.path.join(dataset_file, 'M4-info.csv')
        train_cache_file = os.path.join(dataset_file, 'training.npz')
        test_cache_file = os.path.join(dataset_file, 'test.npz')
        m4_info = pd.read_csv(info_file)

        binary_cache_file = train_cache_file if training else test_cache_file
        if os.path.isfile(binary_cache_file):
            loaded_values = np.load(binary_cache_file, allow_pickle=True)
            if isinstance(loaded_values, np.lib.npyio.NpzFile):
                value_key = 'values' if 'values' in loaded_values.files else loaded_values.files[0]
                values = loaded_values[value_key]
                loaded_values.close()
            else:
                values = loaded_values

            if group_name is not None:
                group_mask = m4_info.SP.values == group_name
                m4_info = m4_info.loc[group_mask]
                values = values[group_mask]
            dataset = M4Dataset(
                ids=m4_info.M4id.values,
                groups=m4_info.SP.values,
                frequencies=m4_info.Frequency.values,
                horizons=m4_info.Horizon.values,
                values=values,
            )
            _M4_DATASET_CACHE[cache_key] = dataset
            return dataset

        available_groups = [
            name
            for name in ['Yearly', 'Quarterly', 'Monthly', 'Weekly', 'Daily', 'Hourly']
            if os.path.isfile(
                os.path.join(
                    dataset_file,
                    '{}-{}.csv'.format(name, 'train' if training else 'test'),
                )
            )
        ]
        groups_to_load = [group_name] if group_name is not None else available_groups
        missing_groups = [name for name in groups_to_load if name not in available_groups]
        if missing_groups:
            raise FileNotFoundError(
                'No M4 cache or raw CSV found for: {}'.format(', '.join(missing_groups))
            )

        info_by_id = m4_info.set_index('M4id', drop=False)
        metadata_parts = []
        value_parts = []
        split_name = 'train' if training else 'test'
        for name in groups_to_load:
            csv_path = os.path.join(dataset_file, '{}-{}.csv'.format(name, split_name))
            series_ids = []
            series_values = []
            with open(csv_path, 'r', newline='', encoding='utf-8-sig') as csv_file:
                reader = csv.reader(csv_file)
                next(reader, None)
                for row in reader:
                    if not row:
                        continue
                    series_ids.append(row[0])
                    series_values.append(
                        np.fromiter(
                            (
                                float(value)
                                for value in row[1:]
                                if value and value.lower() != 'nan'
                            ),
                            dtype=np.float32,
                        )
                    )

            missing_ids = [series_id for series_id in series_ids if series_id not in info_by_id.index]
            if missing_ids:
                raise ValueError(
                    '{} contains IDs missing from M4-info.csv, beginning with {}'.format(
                        csv_path,
                        missing_ids[0],
                    )
                )
            group_metadata = info_by_id.loc[series_ids]
            if not np.all(group_metadata.SP.values == name):
                raise ValueError('{} contains IDs from another seasonal group'.format(csv_path))
            metadata_parts.append(group_metadata)
            value_parts.extend(series_values)

        selected_info = pd.concat(metadata_parts, axis=0)
        values = np.empty(len(value_parts), dtype=object)
        values[:] = value_parts
        dataset = M4Dataset(
            ids=selected_info.M4id.values,
            groups=selected_info.SP.values,
            frequencies=selected_info.Frequency.values,
            horizons=selected_info.Horizon.values,
            values=values,
        )
        _M4_DATASET_CACHE[cache_key] = dataset
        return dataset


@dataclass()
class M4Meta:
    seasonal_patterns = ['Yearly', 'Quarterly', 'Monthly', 'Weekly', 'Daily', 'Hourly']
    horizons = [6, 8, 18, 13, 14, 48]
    frequencies = [1, 4, 12, 1, 1, 24]
    horizons_map = {
        'Yearly': 6,
        'Quarterly': 8,
        'Monthly': 18,
        'Weekly': 13,
        'Daily': 14,
        'Hourly': 48
    }  # different predict length
    frequency_map = {
        'Yearly': 1,
        'Quarterly': 4,
        'Monthly': 12,
        'Weekly': 1,
        'Daily': 1,
        'Hourly': 24
    }
    history_size = {
        'Yearly': 1.5,
        'Quarterly': 1.5,
        'Monthly': 1.5,
        'Weekly': 10,
        'Daily': 10,
        'Hourly': 10
    }  # from interpretable.gin


def load_m4_info() -> pd.DataFrame:
    """
    Load M4Info file.

    :return: Pandas DataFrame of M4Info.
    """
    return pd.read_csv(INFO_FILE_PATH)
