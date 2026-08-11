from collections import OrderedDict
import os

import numpy as np
import pandas as pd

from data_provider.m4 import M4Dataset, M4Meta


def mase(forecast, insample, outsample, frequency):
    scale = np.mean(np.abs(insample[:-frequency] - insample[frequency:]))
    if not np.isfinite(scale) or scale == 0:
        return 0.0
    return np.mean(np.abs(forecast - outsample)) / scale


def smape_2(forecast, target):
    denominator = np.abs(target) + np.abs(forecast)
    denominator[denominator == 0.0] = 1.0
    return 200 * np.abs(forecast - target) / denominator


def mape(forecast, target):
    denominator = np.abs(target)
    denominator[denominator == 0.0] = 1.0
    return 100 * np.abs(forecast - target) / denominator


class M4Summary:
    OTHER_GROUPS = ('Weekly', 'Daily', 'Hourly')

    def __init__(self, file_path, root_path):
        self.file_path = os.path.abspath(file_path)
        self.root_path = os.path.abspath(root_path)
        self.naive_path = os.path.join(self.root_path, 'submission-Naive2.csv')

    @staticmethod
    def _round_all(values):
        return {
            key: float(np.round(value, 3))
            for key, value in values.items()
        }

    @staticmethod
    def _series_matrix(values):
        return np.asarray(
            [np.asarray(value, dtype=np.float32) for value in values],
            dtype=np.float32,
        )

    @staticmethod
    def _read_forecast(path, expected_ids, horizon):
        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError('Forecast file is empty: {}'.format(path))

        first_column = frame.columns[0]
        first_values = frame.iloc[:, 0]
        has_id_column = (
            str(first_column).lower() in {'id', 'm4id'}
            or not pd.api.types.is_numeric_dtype(first_values)
        )
        if has_id_column:
            id_values = first_values.astype(str)
            if id_values.duplicated().any():
                raise ValueError('Forecast file contains duplicate IDs: {}'.format(path))
            frame = frame.set_index(first_column)
            frame.index = frame.index.astype(str)
            missing_ids = [
                series_id
                for series_id in expected_ids
                if str(series_id) not in frame.index
            ]
            if missing_ids:
                raise ValueError(
                    'Forecast file {} is missing ID {}'.format(path, missing_ids[0])
                )
            frame = frame.loc[[str(series_id) for series_id in expected_ids]]

        numeric = frame.apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
        if numeric.shape[0] != len(expected_ids):
            raise ValueError(
                '{} has {} rows; expected {}'.format(
                    path,
                    numeric.shape[0],
                    len(expected_ids),
                )
            )
        if numeric.shape[1] < horizon:
            raise ValueError(
                '{} has {} forecast columns; expected at least {}'.format(
                    path,
                    numeric.shape[1],
                    horizon,
                )
            )
        numeric = numeric[:, :horizon]
        if np.isnan(numeric).any():
            raise ValueError('{} contains NaN values within the forecast horizon'.format(path))
        return numeric

    def _evaluate_group(self, group_name):
        if group_name not in M4Meta.seasonal_patterns:
            raise ValueError('Unsupported M4 seasonal pattern: {}'.format(group_name))

        training_set = M4Dataset.load(
            training=True,
            dataset_file=self.root_path,
            group_name=group_name,
        )
        test_set = M4Dataset.load(
            training=False,
            dataset_file=self.root_path,
            group_name=group_name,
        )
        horizon = M4Meta.horizons_map[group_name]
        forecast_path = os.path.join(
            self.file_path,
            '{}_forecast.csv'.format(group_name),
        )
        if not os.path.isfile(forecast_path):
            raise FileNotFoundError('Forecast file not found: {}'.format(forecast_path))

        model_forecast = self._read_forecast(
            forecast_path,
            test_set.ids,
            horizon,
        )
        naive2_forecast = self._read_forecast(
            self.naive_path,
            test_set.ids,
            horizon,
        )
        target = self._series_matrix(test_set.values)
        insample = [
            np.asarray(value, dtype=np.float32)
            for value in training_set.values
        ]
        frequency = int(training_set.frequencies[0])

        model_mase = np.mean([
            mase(
                forecast=model_forecast[index],
                insample=insample[index],
                outsample=target[index],
                frequency=frequency,
            )
            for index in range(len(model_forecast))
        ])
        naive2_mase = np.mean([
            mase(
                forecast=naive2_forecast[index],
                insample=insample[index],
                outsample=target[index],
                frequency=frequency,
            )
            for index in range(len(naive2_forecast))
        ])
        model_smape = np.mean(smape_2(model_forecast, target))
        naive2_smape = np.mean(smape_2(naive2_forecast, target))
        model_mape = np.mean(mape(model_forecast, target))
        owa = 0.5 * (
            model_mase / naive2_mase
            + model_smape / naive2_smape
        )
        return {
            'count': len(test_set.ids),
            'smape': model_smape,
            'mape': model_mape,
            'mase': model_mase,
            'owa': owa,
            'naive2_smape': naive2_smape,
            'naive2_mase': naive2_mase,
        }

    @staticmethod
    def _aggregate_group_results(results):
        total_count = sum(result['count'] for result in results.values())

        def weighted(metric_name):
            return sum(
                result[metric_name] * result['count']
                for result in results.values()
            ) / total_count

        aggregate = {
            'count': total_count,
            'smape': weighted('smape'),
            'mape': weighted('mape'),
            'mase': weighted('mase'),
            'naive2_smape': weighted('naive2_smape'),
            'naive2_mase': weighted('naive2_mase'),
        }
        aggregate['owa'] = 0.5 * (
            aggregate['mase'] / aggregate['naive2_mase']
            + aggregate['smape'] / aggregate['naive2_smape']
        )
        return aggregate

    def evaluate_special(self, group_name):
        if group_name == 'Others':
            group_results = OrderedDict(
                (name, self._evaluate_group(name))
                for name in self.OTHER_GROUPS
            )
            result = self._aggregate_group_results(group_results)
        else:
            result = self._evaluate_group(group_name)
        smapes = OrderedDict([(group_name, result['smape'])])
        owas = OrderedDict([(group_name, result['owa'])])
        mapes = OrderedDict([(group_name, result['mape'])])
        mases = OrderedDict([(group_name, result['mase'])])
        naive_smapes = OrderedDict([(group_name, result['naive2_smape'])])
        naive_mases = OrderedDict([(group_name, result['naive2_mase'])])
        return (
            self._round_all(smapes),
            self._round_all(owas),
            self._round_all(mapes),
            self._round_all(mases),
            self._round_all(naive_smapes),
            self._round_all(naive_mases),
        )

    def evaluate(self):
        groups = [
            group_name
            for group_name in M4Meta.seasonal_patterns
            if os.path.isfile(
                os.path.join(
                    self.file_path,
                    '{}_forecast.csv'.format(group_name),
                )
            )
        ]
        if not groups:
            raise FileNotFoundError(
                'No M4 forecast CSV files were found in {}'.format(self.file_path)
            )

        detailed_results = OrderedDict(
            (group_name, self._evaluate_group(group_name))
            for group_name in groups
        )
        results = detailed_results
        if all(name in detailed_results for name in self.OTHER_GROUPS):
            results = OrderedDict(
                (name, detailed_results[name])
                for name in ['Yearly', 'Quarterly', 'Monthly']
                if name in detailed_results
            )
            results['Others'] = self._aggregate_group_results(
                OrderedDict(
                    (name, detailed_results[name])
                    for name in self.OTHER_GROUPS
                )
            )
        smapes = OrderedDict(
            (group_name, result['smape'])
            for group_name, result in results.items()
        )
        owas = OrderedDict(
            (group_name, result['owa'])
            for group_name, result in results.items()
        )
        mapes = OrderedDict(
            (group_name, result['mape'])
            for group_name, result in results.items()
        )
        mases = OrderedDict(
            (group_name, result['mase'])
            for group_name, result in results.items()
        )

        overall_result = self._aggregate_group_results(detailed_results)
        for values, metric_name in [
            (smapes, 'smape'),
            (owas, 'owa'),
            (mapes, 'mape'),
            (mases, 'mase'),
        ]:
            values['Average'] = overall_result[metric_name]

        return (
            self._round_all(smapes),
            self._round_all(owas),
            self._round_all(mapes),
            self._round_all(mases),
        )
