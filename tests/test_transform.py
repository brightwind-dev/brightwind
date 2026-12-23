import pytest
import brightwind as bw
import pandas as pd
import numpy as np
import datetime
import copy
import io
import sys
import re
import json
import warnings

from brightwind.transform.transform import (
    _check_vertical_profiler_properties_overlap as check_vertical_profiler_properties_overlap,
    _convert_timestamps_to_utc,
    _get_logger_utc_offsets
    )


wndspd = 8
wndspd_df = pd.DataFrame([2, 13, np.nan, 5, 8])
wndspd_series = pd.Series([2, 13, np.nan, 5, 8])
current_slope = 0.045
current_offset = 0.235
new_slope = 0.046
new_offset = 0.236
wndspd_adj = 8.173555555555556
wndspd_adj_df = pd.DataFrame([2.0402222222222224, 13.284666666666668, np.nan, 5.106888888888888, 8.173555555555556])
wndspd_adj_series = pd.Series([2.0402222222222224, 13.284666666666668, np.nan, 5.106888888888888, 8.173555555555556])
ref_date = pd.to_datetime('2000-01-01')

DATA = bw.load_campbell_scientific(bw.demo_datasets.demo_campbell_scientific_data)
DATA_CLND = bw.apply_cleaning(DATA, bw.demo_datasets.demo_cleaning_file)
STATION = bw.MeasurementStation(bw.demo_datasets.demo_wra_data_model)
DATA_ADJUSTED = bw.load_csv(bw.demo_datasets.demo_data_adjusted_for_testing)
WSPD_COLS = ['Spd80mN', 'Spd80mS', 'Spd60mN', 'Spd60mS', 'Spd40mN', 'Spd40mS']
WDIR_COLS = ['Dir78mS', 'Dir58mS', 'Dir38mS']
MERRA2 = bw.load_csv(bw.demo_datasets.demo_merra2_NE)

DATA_LIDAR = bw.load_csv(bw.demo_datasets.demo_floating_lidar_data)
STATION_LIDAR = bw.MeasurementStation(bw.demo_datasets.floating_lidar_demo_iea43_wra_data_model_v1_3)

def np_array_equal(a, b):
    # nan's don't compare so use this instead
    try:
        np.testing.assert_equal(a, b)
    except AssertionError:
        return False
    return True


def test_selective_avg():
    date_today = datetime.datetime(2019, 6, 1)
    days = pd.date_range(date_today, date_today + datetime.timedelta(24), freq='D')
    data = pd.DataFrame({'DTM': days})
    data = data.set_index('DTM')
    data['Spd1'] = [1, np.nan, 1, 1, 1, 1, 1, 1, 1, np.nan, 1, 1, 1, 1, np.nan, 1, 1, np.nan, 1, 1, 1, 1, np.nan, 1, 1]
    data['Spd2'] = [2, 2, np.nan, 2, 2, 2, 2, 2, np.nan, 2, 2, 2, 2, np.nan, 2, 2, 2, np.nan, 2, 2, 2, 2, 2, np.nan, 2]
    data['Dir'] = [0, 15, 30, 45, np.nan, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255, 270, 285, 300,
                   315, np.nan, 345, 360]

    # Test Case 1: Neither boom is near 0-360 crossover
    result = np.array([1.5, 2, 1, 1.5, 1.5, 1.5, 1.5, 2, 1, 2, 2, 2, 1.5, 1, 2, 1.5, 1.5, np.nan,
                       1.5, 1, 1, 1, 2, 1, 1.5])
    bw.selective_avg(data[['Spd1']], data[['Spd2']], data[['Dir']],
                     boom_dir_1=315, boom_dir_2=135, sector_width=60)
    sel_avg = np.array(bw.selective_avg(data.Spd1, data.Spd2, data.Dir,
                                        boom_dir_1=315, boom_dir_2=135, sector_width=60))
    assert np_array_equal(sel_avg, result)

    # Test Case 2: Boom 1 is near 0-360 crossover
    result = np.array([1.0, 2.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 1.0, 2.0, 1.5, 1.5, 2.0, 1.0, 2.0, 2.0, 1.5, np.nan,
                       1.5, 1.5, 1.5, 1.5, 2.0, 1.0, 1.0])
    sel_avg = np.array(bw.selective_avg(data.Spd1, data.Spd2, data.Dir,
                                        boom_dir_1=20, boom_dir_2=200, sector_width=60))
    assert np_array_equal(sel_avg, result)

    # Test Case 3: Boom 2 is near 0-360 crossover
    result = np.array([2.0, 2.0, 1.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.5, 1.5, np.nan,
                       1.5, 1.5, 1.5, 1.5, 2.0, 1.0, 2.0])
    sel_avg = np.array(bw.selective_avg(data.Spd1, data.Spd2, data.Dir,
                                        boom_dir_1=175, boom_dir_2=355, sector_width=60))
    assert np_array_equal(sel_avg, result)

    # Test Case 4: Booms at 90 deg to each other
    result = np.array([1.0, 2.0, 1.0, 1.5, 1.5, 2.0, 2.0, 2.0, 1.0, 2.0, 1.5, 1.5, 1.5, 1.0, 2.0, 1.5, 1.5, np.nan,
                       1.5, 1.5, 1.5, 1.5, 2.0, 1.0, 1.0])
    sel_avg = np.array(bw.selective_avg(data.Spd1, data.Spd2, data.Dir,
                                        boom_dir_1=270, boom_dir_2=180, sector_width=60))
    assert np_array_equal(sel_avg, result)

    # Test Case 5: Sectors overlap error msg
    with pytest.raises(ValueError) as except_info:
        bw.selective_avg(data.Spd1, data.Spd2, data.Dir, boom_dir_1=180, boom_dir_2=185, sector_width=60)
    assert str(except_info.value) == "Sectors overlap! Please check your inputs or reduce the size of " \
                                     "your 'sector_width'."


def test_adjust_slope_offset_single_value():
    assert wndspd_adj == bw.adjust_slope_offset(wndspd, current_slope, current_offset, new_slope, new_offset)


def test_adjust_slope_offset_df():
    assert wndspd_adj_df.equals(bw.adjust_slope_offset(wndspd_df, current_slope, current_offset, new_slope, new_offset))


def test_adjust_slope_offset_series():
    assert wndspd_adj_series.equals(bw.adjust_slope_offset(wndspd_series, current_slope,
                                                           current_offset, new_slope, new_offset))


def test_adjust_slope_offset_arg_str():
    # check error msg if a string is sent as one of the slope or offset arguments
    with pytest.raises(TypeError) as except_info:
        bw.adjust_slope_offset(wndspd, current_slope, current_offset, '0.046', new_offset)
    assert str(except_info.value) == "argument '0.046' is not of data type number"


def test_adjust_slope_offset_arg_wndspd_str():
    # check error msg if a string is sent as the wind speed argument
    with pytest.raises(TypeError) as except_info:
        bw.adjust_slope_offset('8', current_slope, current_offset, new_slope, new_offset)
    assert str(except_info.value) == "wspd argument is not of data type number"


def test_adjust_slope_offset_arg_wndspd_list():
    # check error msg if a list is sent as the wind speed argument
    with pytest.raises(TypeError) as except_info:
        bw.adjust_slope_offset([2, 3, 4, 5], current_slope, current_offset, new_slope, new_offset)
    assert str(except_info.value) == "wspd argument is not of data type number"


def test_adjust_slope_offset_arg_wndspd_df_str():
    # check error msg if a string is an element in the pandas DataFrame
    with pytest.raises(TypeError) as except_info:
        bw.adjust_slope_offset(pd.DataFrame([2, 3, '4', 5]), current_slope, current_offset, new_slope, new_offset)
    assert str(except_info.value) == "some values in the DataFrame are not of data type number"


def test_adjust_slope_offset_arg_wndspd_series_str():
    # check error msg if a string is an element in the pandas DataFrame
    with pytest.raises(TypeError) as except_info:
        bw.adjust_slope_offset(pd.Series([2, 3, '4', 5]), current_slope, current_offset, new_slope, new_offset)
    assert str(except_info.value) == "some values in the Series are not of data type number"


def test_apply_wspd_slope_offset_adj():
    data = bw.apply_wspd_slope_offset_adj(DATA, STATION.measurements)
    assert((DATA_ADJUSTED[WSPD_COLS].fillna(0).round(5) ==
            data[WSPD_COLS].fillna(0).round(5)).all()).all()

    wspd_cols_that_work = ['Spd80mN', 'Spd80mS', 'Spd60mN', 'Spd40mN']
    data2 = bw.apply_wspd_slope_offset_adj(DATA[wspd_cols_that_work], STATION.measurements)
    assert((DATA_ADJUSTED[wspd_cols_that_work].fillna(0).round(5) ==
            data2[wspd_cols_that_work].fillna(0).round(5)).all()).all()

    data1 = bw.apply_wspd_slope_offset_adj(DATA['Spd60mS'], STATION.measurements['Spd60mS'])
    assert (data1.fillna(0).round(10) ==
            DATA_ADJUSTED['Spd60mS'].fillna(0).round(10)).all()
    
    DATA['Spd80mS_max'] = DATA['Spd80mS'] + 10
    data = bw.apply_wspd_slope_offset_adj(DATA, STATION.measurements, apply_to_related_statistics=True)
    assert np.allclose(
        data['Spd80mS_max'],
        bw.adjust_slope_offset(DATA['Spd80mS_max'], 0.8445, 0.321, 0.84449, 0.3209),
        equal_nan=True
    )
    
    DATA['Spd80mS_sd'] = DATA['Spd80mS'] + 10
    data = bw.apply_wspd_slope_offset_adj(DATA, STATION.measurements, apply_to_related_statistics=True)
    assert np.allclose(
        data['Spd80mS_sd'],
        bw.adjust_slope_offset(DATA['Spd80mS_sd'], 0.8445, 0, 0.84449, 0),
        equal_nan=True
    )


def test_offset_wind_direction_float():
    wdir_offset = float(5)
    assert wdir_offset == bw.offset_wind_direction(float(20), 345)


def test_offset_wind_direction_df():
    wdir_df_offset = pd.DataFrame([355, 15, np.nan, 25, 335])
    assert wdir_df_offset.equals(bw.offset_wind_direction(pd.DataFrame([10, 30, np.nan, 40, 350]), 345))


def test_offset_wind_direction_series():
    wdir_series_offset = pd.Series([355, 15, np.nan, 25, 335])
    assert wdir_series_offset.equals(bw.offset_wind_direction(pd.Series([10, 30, np.nan, 40, 350]), 345))


def test_apply_wind_vane_dead_band_offset():
    data1 = bw.apply_wind_vane_deadband_offset(DATA['Dir78mS'], STATION.measurements)
    data = bw.apply_wind_vane_deadband_offset(DATA, STATION.measurements)

    assert((DATA_ADJUSTED[WDIR_COLS].fillna(0).round(10) ==
            data[WDIR_COLS].fillna(0).round(10)).all()).all()

    assert (data1.fillna(0).round(10) ==
            data['Dir78mS'].fillna(0).round(10)).all()
    
    data_edited = copy.deepcopy(DATA)
    data_edited['Dir78mS_max'] = data_edited['Dir78mS'] + 10

    test_dict = STATION.measurements.wdirs
    test_dict['Dir78mS'][0]['logger_measurement_config.offset'] = 300
    test_dict['Dir78mS'][0]['logger_measurement_config.column_name'] = [{'column_name': 'Dir78mS',
        'statistic_type_id': 'avg',
        'is_ignored': False,
        'notes': None,
        'update_at': '2021-02-24T17:04:41'},
        {'column_name': 'Dir78mSStd',
        'statistic_type_id': 'sd',
        'is_ignored': False,
        'notes': None,
        'update_at': '2021-02-24T17:04:41'},
        {'column_name': 'Dir78mSMax',
        'statistic_type_id': 'max',
        'is_ignored': False,
        'notes': None,
        'update_at': '2021-02-24T17:04:41'},
        {'column_name': 'Dir78mSMin',
        'statistic_type_id': 'min',
        'is_ignored': False,
        'notes': None,
        'update_at': '2021-02-24T17:04:41'}]
    result_data = bw.apply_wind_vane_deadband_offset(
        data_edited, test_dict, inplace=False, apply_to_related_statistics=True
        )

    assert np.allclose(result_data['Dir78mS_max'].values[0], result_data['Dir78mS'].values[0] + 10 - 360)


def test_apply_wind_vane_dead_band_offset_table_returned():
    data = bw.load_csv(bw.demo_datasets.demo_data)
    data['Dir78_test'] = data['Dir78mS'].copy()
    data['Dir58_test'] = data['Dir58mS'].copy()

    test_meas_config_dict = {
        'Dir78mS': [{'name': 'Dir78mS',
                     'measurement_type_id': 'wind_direction', 'height_m': 78.0,
                    'logger_measurement_config.slope': 0.07263,
                    'logger_measurement_config.offset': 130.87,
                    'logger_measurement_config.column_name': [
                        {'column_name': 'Dir78mS',
                         'statistic_type_id': 'avg',
                         'is_ignored': False,
                         'notes': None,
                         'update_at': '2021-02-24T17:04:41'}
                         ],
                    'date_from': '2025-02-20T00:10:00',
                    'date_to': None,
                    'vane_dead_band_orientation_deg': None}],
        'Dir78_test': [{'name': 'Dir78_test',
                'measurement_type_id': 'wind_direction',
                'height_m': 78.0,
                'logger_measurement_config.slope': 0.07263,
                'logger_measurement_config.offset': None,
                'logger_measurement_config.column_name': [
                    {'column_name': 'Dir78_test',
                        'statistic_type_id': 'avg',
                        'is_ignored': False,
                        'notes': None,
                        'update_at': '2021-02-24T17:04:41'}
                        ],
                'date_from': '2025-02-20T00:10:00',
                'date_to': None,
                'vane_dead_band_orientation_deg': None}],
        'Dir58mS': [{'name': 'Dir58mS',
            'measurement_type_id': 'wind_direction',
            'height_m': 58.0,
            'logger_measurement_config.slope': 0.07262,
            'logger_measurement_config.offset': 127.75,
            'logger_measurement_config.column_name': [
                {'column_name': 'Dir58mS',
                    'statistic_type_id': 'avg',
                    'is_ignored': False,
                    'notes': None,
                    'update_at': '2021-02-24T17:04:41'}
                    ],
            'date_from': '2025-02-20T00:10:00',
            'date_to': None,
            'vane_dead_band_orientation_deg': 127.75}],
        'Dir58_test': [{'name': 'Dir58_test',
            'measurement_type_id': 'wind_direction',
            'height_m': 58.0,
            'logger_measurement_config.slope': 0.07262,
            'logger_measurement_config.offset': None,
            'logger_measurement_config.column_name': [
                {'column_name': 'Dir58_test',
                    'statistic_type_id': 'avg',
                    'is_ignored': False,
                    'notes': None,
                    'update_at': '2021-02-24T17:04:41'}
                    ],
            'date_from': '2025-02-20T00:10:00',
            'date_to': None,
            'vane_dead_band_orientation_deg': 127.75}],
        'Dir38mS': [{'name': 'Dir38mS',
            'measurement_type_id': 'wind_direction',
            'height_m': 38.0,
            'logger_measurement_config.slope': 22.5,
            'logger_measurement_config.offset': 36.72,
            'logger_measurement_config.column_name': [
                {'column_name': 'Dir38mS',
                    'statistic_type_id': 'avg',
                    'is_ignored': False,
                    'notes': None,
                    'update_at': '2021-02-24T17:04:41'}
                    ],
            'date_from': '2025-02-20T00:10:00',
            'date_to': None,
            'vane_dead_band_orientation_deg': 2}]
            }
    expected_table = pd.DataFrame([{'Name': 'Dir78_test',
        'Height [m]': 78.0,
        'Vane Dead Band Orientation [deg]': None,
        'Logger Offset': None,
        'Offset Applied [deg]': 0.0,
        'Date From': '2025-02-20T00:10:00',
        'Date To': None},
        {'Name': 'Dir78mS',
        'Height [m]': 78.0,
        'Vane Dead Band Orientation [deg]': None,
        'Logger Offset': 130.87,
        'Offset Applied [deg]': 0.0,
        'Date From': '2025-02-20T00:10:00',
        'Date To': None},
        {'Name': 'Dir58_test',
        'Height [m]': 58.0,
        'Vane Dead Band Orientation [deg]': 127.75,
        'Logger Offset': None,
        'Offset Applied [deg]': 127.75,
        'Date From': '2025-02-20T00:10:00',
        'Date To': None},
        {'Name': 'Dir58mS',
        'Height [m]': 58.0,
        'Vane Dead Band Orientation [deg]': 127.75,
        'Logger Offset': 127.75,
        'Offset Applied [deg]': 0.0,
        'Date From': '2025-02-20T00:10:00',
        'Date To': None},
        {'Name': 'Dir38mS',
        'Height [m]': 38.0,
        'Vane Dead Band Orientation [deg]': 2.0,
        'Logger Offset': 36.72,
        'Offset Applied [deg]': 325.28,
        'Date From': '2025-02-20T00:10:00',
        'Date To': None}]
        ).set_index('Name')

    data, table = bw.apply_wind_vane_deadband_offset(data, test_meas_config_dict, return_results_table=True)

    pd.testing.assert_frame_equal(table, expected_table)

    # Test for correct behaviour in overlapping periods in measurement config
    test_meas_config_dict['Dir78mS'].append(
        {'name': 'Dir78mS',
         'measurement_type_id': 'wind_direction', 'height_m': 78.0,
         'logger_measurement_config.slope': 0.07263,
         'logger_measurement_config.offset': 132.87,
         'logger_measurement_config.column_name': [
            {'column_name': 'Dir78mS',
                'statistic_type_id': 'avg',
                'is_ignored': False,
                'notes': None,
                'update_at': '2021-02-24T17:04:41'}
                ],
         'date_from': '2016-10-20T08:10:00',
         'date_to': None,
         'vane_dead_band_orientation_deg': 3}
                    )
    test_meas_config_dict['Dir78mS'][0]['date_from'] = '2016-10-20T00:10:00'
    test_meas_config_dict['Dir78mS'][0]['date_to'] = '2016-10-20T08:10:00'
    test_meas_config_dict['Dir78mS'][0]['vane_dead_band_orientation_deg'] = 1

    data, table = bw.apply_wind_vane_deadband_offset(data, test_meas_config_dict, return_results_table=True)

    assert np.allclose(data.loc['2016-10-20T08:00:00', "Dir78mS"], 255.11)


def test_apply_device_orientation_offset_table_returned():
    fl1 = bw.MeasurementStation(bw.demo_datasets.floating_lidar_demo_iea43_wra_data_model_v1_3)
    data_model = fl1.data_model
    data_model['measurement_point'][20]['logger_measurement_config'][0]['offset'] = None
    data_model['measurement_point'][20]['logger_measurement_config'][1]['offset'] = None
    data_model['measurement_point'][20]['logger_measurement_config'][2]['offset'] = None
    data_model = {
    "author": "Brighthub",
    "organisation": "Brightwind",
    "date": "2025-03-26",
    "version": "1.3.0-2024.03",
    "measurement_location": [data_model]
    }
    data = bw.load_csv(bw.demo_datasets.demo_floating_lidar_data)
    fll_test = bw.MeasurementStation(data_model)
    fll_test[0]['device_orientation_deg'] = None
    _, table = bw.apply_device_orientation_offset(data, fll_test, return_results_table=True)
    expected_table = pd.DataFrame([{'Name': 'Dir_50m',
        'Height [m]': 50,
        'Device Orientation [deg]': None,
        'Logger Offset': None,
        'Offset Applied [deg]': 0.0,
        'Date From': '2012-10-23T13:10:00',
        'Date To': '2012-11-15T13:50:00'},
        {'Name': 'Dir_50m',
        'Height [m]': 50,
        'Device Orientation [deg]': None,
        'Logger Offset': None,
        'Offset Applied [deg]': 0.0,
        'Date From': '2012-11-15T13:50:00',
        'Date To': '2012-11-23T12:10:00'},
        {'Name': 'Dir_50m',
        'Height [m]': 50,
        'Device Orientation [deg]': 265.0,
        'Logger Offset': None,
        'Offset Applied [deg]': 265.0,
        'Date From': '2012-11-23T12:10:00',
        'Date To': '2013-10-08T14:00:00'},
        {'Name': 'Dir_50m',
        'Height [m]': 50,
        'Device Orientation [deg]': 265.0,
        'Logger Offset': None,
        'Offset Applied [deg]': 265.0,
        'Date From': '2013-10-08T14:00:00',
        'Date To': None},
        {'Name': 'Dir_40m',
        'Height [m]': 40,
        'Device Orientation [deg]': None,
        'Logger Offset': 170.0,
        'Offset Applied [deg]': 0.0,
        'Date From': '2012-10-23T13:10:00',
        'Date To': '2012-11-15T13:50:00'},
        {'Name': 'Dir_40m',
        'Height [m]': 40,
        'Device Orientation [deg]': None,
        'Logger Offset': 165.0,
        'Offset Applied [deg]': 0.0,
        'Date From': '2012-11-15T13:50:00',
        'Date To': '2012-11-23T12:10:00'},
        {'Name': 'Dir_40m',
        'Height [m]': 40,
        'Device Orientation [deg]': 265.0,
        'Logger Offset': 165.0,
        'Offset Applied [deg]': 100.0,
        'Date From': '2012-11-23T12:10:00',
        'Date To': '2013-10-08T14:00:00'},
        {'Name': 'Dir_40m',
        'Height [m]': 40,
        'Device Orientation [deg]': 265.0,
        'Logger Offset': 262.0,
        'Offset Applied [deg]': 3.0,
        'Date From': '2013-10-08T14:00:00',
        'Date To': None}]).set_index('Name')
    pd.testing.assert_frame_equal(table, expected_table)


def test_apply_device_orientation_offset():

    actual_series_result = bw.apply_device_orientation_offset(
        DATA_LIDAR['Dir_40m'], STATION_LIDAR
        )
    actual_dataframe_result = bw.apply_device_orientation_offset(
        DATA_LIDAR, STATION_LIDAR
        )
    # Test for edge cases to ensure double application is not happening and [from, to) is observed
    overlap_datetime = STATION_LIDAR[0].get('date_to')

    assert np.allclose(actual_series_result.iloc[0] - DATA_LIDAR['Dir_40m'].iloc[0], 92)
    assert np.allclose(actual_series_result.iloc[-1] - DATA_LIDAR['Dir_40m'].iloc[-1], 3)
    assert np.allclose(
        actual_series_result.loc['2012-11-16T16:50:00'] - DATA_LIDAR['Dir_40m'].loc['2012-11-16T16:50:00'], 97
        )
    assert np.allclose(actual_series_result.loc[overlap_datetime] - DATA_LIDAR['Dir_40m'].loc[overlap_datetime], 100)
    assert np.allclose(
        actual_series_result.loc['2012-11-23T15:10:00'] - DATA_LIDAR['Dir_40m'].loc['2012-11-23T15:10:00'], 100
        )

    assert np.allclose(actual_dataframe_result['Dir_50m'].iloc[0] - DATA_LIDAR['Dir_50m'].iloc[0], 92)
    assert np.allclose(actual_dataframe_result['Dir_50m'].iloc[-1] - DATA_LIDAR['Dir_50m'].iloc[-1], 3)
    assert np.allclose(
        actual_dataframe_result['Dir_50m'].loc['2012-11-16T16:50:00'] - DATA_LIDAR['Dir_50m'].loc['2012-11-16T16:50:00'], 
        97)
    assert np.allclose(
        actual_dataframe_result['Dir_50m'].loc['2012-11-23T15:10:00'] - DATA_LIDAR['Dir_50m'].loc['2012-11-23T15:10:00'], 
        100)
    
    modified_data_model = copy.deepcopy(STATION_LIDAR.data_model)
    vertical_profiler_properties = modified_data_model.get('vertical_profiler_properties', [])
    vertical_profiler_properties[0]['device_orientation_deg'] = 170
    vertical_profiler_properties[1]['device_orientation_deg'] = None
    modified_data_model['vertical_profiler_properties'] = vertical_profiler_properties
    
    # Create the top-level data model structure
    full_data_model = {
        'measurement_location': [modified_data_model],
        'version': STATION_LIDAR.data_model.get('version', '1.3.0-2024.03'),
        'date': '2025-04-13',
        'organisation': 'BrightWind',
        'author': 'brightwind_library'
    }
    new_station_lidar = bw.MeasurementStation(full_data_model)

    captured_output = io.StringIO()
    sys.stdout = captured_output
    actual_dataframe_result = bw.apply_device_orientation_offset(DATA_LIDAR, new_station_lidar)
    sys.stdout = sys.__stdout__
    output = captured_output.getvalue()

    clean_output = re.sub(r'\x1b\[[0-9;]*m', '', output)

    assert "Dir_50m has an offset to be applied of 0 degrees from 2012-10-23T13:10:00 to 2012-11-15T13:50:00" in clean_output
    assert "Dir_50m has device orientation as None from 2013-10-08T14:00:00 to end of data." in clean_output
    assert "Dir_50m adjusted by 5.0 degrees from 2012-11-15T13:50:00 to 2012-11-23T12:10:00" in clean_output
    assert np.allclose(actual_dataframe_result['Dir_40m'].iloc[0] - DATA_LIDAR['Dir_40m'].iloc[0], 0)
    assert np.allclose(actual_dataframe_result['Dir_40m'].iloc[-1] - DATA_LIDAR['Dir_40m'].iloc[-1], 0)
    assert np.allclose(
        actual_dataframe_result['Dir_40m'].loc['2012-11-16T16:50:00'] - DATA_LIDAR['Dir_40m'].loc['2012-11-16T16:50:00'], 5
        )
    assert np.allclose(actual_dataframe_result['Dir_40m'].loc[overlap_datetime] - DATA_LIDAR['Dir_40m'].loc[overlap_datetime], 0)
    

def test_check_vertical_profiler_properties_not_overlap():
    original_data_model = copy.deepcopy(STATION_LIDAR.data_model)
    date_range = pd.date_range(start='2012-11-01', end='2012-12-01', freq='10min')
    test_df = pd.DataFrame(index=date_range)

    vertical_profiler_properties = original_data_model.get('vertical_profiler_properties', [])

    overlapping_property = copy.deepcopy(vertical_profiler_properties[0])

    existing_from = pd.to_datetime(vertical_profiler_properties[0].get('date_from'))
    existing_to = pd.to_datetime(vertical_profiler_properties[0].get('date_to'))

    # Create an overlap by setting dates that intersect with existing range
    overlap_from = existing_from + pd.Timedelta(days=3)
    overlap_to = existing_to + pd.Timedelta(days=3)

    overlapping_property['date_from'] = overlap_from.strftime('%Y-%m-%dT%H:%M:%S')
    overlapping_property['date_to'] = overlap_to.strftime('%Y-%m-%dT%H:%M:%S')
    overlapping_property['device_orientation_deg'] = 45

    vertical_profiler_properties.append(overlapping_property)

    # Create a new data model with the modified properties
    modified_data_model = copy.deepcopy(original_data_model)
    modified_data_model['vertical_profiler_properties'] = vertical_profiler_properties

    # Create the top-level data model structure
    full_data_model = {
        'measurement_location': [modified_data_model],
        'version': STATION_LIDAR.data_model.get('version', '1.3.0-2024.03'),
        'date': '2025-04-13',
        'organisation': 'BrightWind',
        'author': 'brightwind_library'
    }

    # Create a new MeasurementStation with overlapping configurations
    overlapping_station = bw.MeasurementStation(full_data_model)

    with pytest.raises(ValueError) as excinfo:
        check_vertical_profiler_properties_overlap(overlapping_station, test_df)
    assert "Overlapping periods detected on vertical_profiler_properties with at least one" in str(excinfo.value)


def test_freq_str_to_dateoffset():
    # Excluding monthly periods and above as it will depend on which month or year
    periods = ['1S', '1min', '5min', '10min', '15min',
               '1h', '3h', '6h', '1D', '7D',
               '1W', '2W', '1MS', '1M', '3M', '6MS',
               '1YS']
    results = [1.0, 60.0, 300.0, 600.0, 900.0,
               3600.0, 10800.0, 21600.0, 86400.0, 604800.0,
               604800.0, 1209600.0, 2678400.0, 2678400.0, 7862400.0, 15724800.0,
               31622400.0]

    for idx, period in enumerate(periods):
        if type(bw.transform.transform._freq_str_to_dateoffset(period)) == pd.DateOffset:
            # The data frequency is returned as a DateOffset. The time delta can be in seconds
            # can be derived adding the date offset to an actual date.
            assert (ref_date + bw.transform.transform._freq_str_to_dateoffset(period) - ref_date
                    ).total_seconds() == results[idx]

        # Check that data frequency is returned as a DateOffset.
        assert isinstance(bw.transform.transform._freq_str_to_dateoffset(period), pd.DateOffset)


def test_freq_str_to_dateoffset_deprecation_warning():
    """Test frequency string conversion and check deprecation warnings for old formats."""
    ref_date = pd.Timestamp('2020-01-01')
    
    periods = [
        '1H', '3H', '6H','1T', '30T', '1S', '1AS', '1A', '3A'
    ]
    results = [
        3600.0, 10800.0, 21600.0, 60.0, 1800.0, 1.0, 31622400.0, 31622400.0, 94694400.0
    ]
    
    # Reset warning flags to test them
    bw.transform.transform._warned_h = False
    bw.transform.transform._warned_t = False
    bw.transform.transform._warned_s = False
    bw.transform.transform._warned_a = False
    bw.transform.transform._warned_as = False
    
    for idx, period in enumerate(periods):
        # All these deprecated formats should raise DeprecationWarning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = bw.transform.transform._freq_str_to_dateoffset(period)
            
            # Check warning was raised on first use of each suffix
            if period in ['1H', '1T', '1S', '1AS', '1A']:
                assert len(w) == 1, f"Expected warning for deprecated format '{period}'"
                assert issubclass(w[0].category, DeprecationWarning)
        
        # Check that data frequency is returned as a DateOffset
        assert isinstance(result, pd.DateOffset)
        
        # Verify the time delta
        if type(result) == pd.DateOffset:
            assert (ref_date + result - ref_date).total_seconds() == results[idx]


def test_round_timestamp_down_to_averaging_prd():
    timestamp = pd.Timestamp('2016-01-09 11:21:11')
    avg_periods = ['10min', '15min', '1h', '3h', '6h', '1D', '7D', '1W', '1MS', '1YS']
    avg_period_start_timestamps = ['2016-1-9 11:20:00', '2016-1-9 11:15:00', '2016-1-9 11:00:00',
                                   '2016-1-9 9:00:00', '2016-1-9 6:00:00', '2016-1-9', '2016-1-9',  '2016-1-9',
                                   '2016-1', '2016']
    for idx, avg_period in enumerate(avg_periods):
        assert avg_period_start_timestamps[idx] == \
               bw.transform.transform._round_timestamp_down_to_averaging_prd(timestamp, avg_period)
    avg_periods = ['1H', '3H', '6H', '1AS']
    avg_period_start_timestamps = [
        '2016-1-9 11:00:00', '2016-1-9 9:00:00', '2016-1-9 6:00:00', '2016'
        ]
    for idx, avg_period in enumerate(avg_periods):
        assert avg_period_start_timestamps[idx] == \
               bw.transform.transform._round_timestamp_down_to_averaging_prd(timestamp, avg_period)


def test_get_data_resolution():
    # Dateoffset is used to represent data resolution
    import warnings
    series1 = DATA['Spd80mS'].index
    assert bw.transform.transform._get_data_resolution(series1).kwds == {'minutes': 10}

    series2 = pd.date_range('2010-01-01', periods=150, freq='h')
    assert bw.transform.transform._get_data_resolution(series2).kwds == {'hours': 1}

    series2 = pd.date_range('2010-01-01', periods=150, freq='D')
    assert bw.transform.transform._get_data_resolution(series2).kwds == {'days': 1}

    series2 = pd.date_range('2010-01-01', periods=150, freq='15D')
    assert bw.transform.transform._get_data_resolution(series2).kwds == {'days': 15}

    series1 = bw.average_data_by_period(DATA['Spd80mN'], period='1M', coverage_threshold=0, return_coverage=False)
    assert bw.transform.transform._get_data_resolution(series1.index).kwds == {'months': 1}

    series1 = bw.average_data_by_period(DATA['Spd80mN'], period='1YS', coverage_threshold=0, return_coverage=False)
    assert bw.transform.transform._get_data_resolution(series1.index).kwds == {'years': 1}

    series1 = bw.average_data_by_period(DATA['Spd80mN'], period='1AS', coverage_threshold=0, return_coverage=False)
    assert bw.transform.transform._get_data_resolution(series1.index).kwds == {'years': 1}

    # hourly series with one instance where difference between adjacent timestamps is 10 min
    series3 = pd.date_range('2010-04-15', '2010-05-01', freq='h').union(pd.date_range('2010-05-01 00:10:00', periods=20,
                                                                                      freq='h'))
    with warnings.catch_warnings(record=True) as w:
        assert bw.transform.transform._get_data_resolution(series3).kwds == {'hours': 1}
        assert len(w) == 1

    # hourly series with one instance where difference between adjacent timestamps is 10 min
    series3 = pd.date_range('2010-04-15', '2010-05-01', freq='H').union(pd.date_range('2010-05-01 00:10:00', periods=20,
                                                                                      freq='H'))
    with warnings.catch_warnings(record=True) as w:
        assert bw.transform.transform._get_data_resolution(series3).kwds == {'hours': 1}
        assert len(w) == 1


def test_max_coverage_count():
    # 10 minute data averaged to monthly, including a leap year February
    data_index = pd.date_range('2024-01-01', '2024-04-01', freq='10min', inclusive='left')
    averaged_index = pd.date_range('2024-01-01', '2024-04-01', freq='MS', inclusive='left')
    max_pts = bw.transform.transform._max_coverage_count(data_index, averaged_index)
    assert list(max_pts) == [31 * 144, 29 * 144, 31 * 144]

    # hourly data averaged to daily
    data_index = pd.date_range('2023-01-01', '2023-01-10', freq='h', inclusive='left')
    averaged_index = pd.date_range('2023-01-01', '2023-01-10', freq='D', inclusive='left')
    max_pts = bw.transform.transform._max_coverage_count(data_index, averaged_index)
    assert (max_pts == 24).all()

    # monthly data resolution given as input, averaged to yearly. The data resolution time delta is taken from the
    # first month of each averaging period (January), so the leap year has 366 / 31 rather than 12
    data_index = pd.date_range('2020-01-01', '2022-01-01', freq='MS', inclusive='left')
    averaged_index = pd.date_range('2020-01-01', '2022-01-01', freq='YS', inclusive='left')
    max_pts = bw.transform.transform._max_coverage_count(data_index, averaged_index,
                                                         data_resolution=pd.DateOffset(months=1))
    assert list(max_pts) == [366 / 31, 365 / 31]


def test_offset_timestamps():
    series1 = DATA['2016-01-10 00:00:00':]

    # sending index with no start end
    bw.offset_timestamps(series1.index, offset='90min')

    series2 = DATA['2016-01-10 00:00:00':'2017-01-10 00:00:00']
    op = bw.offset_timestamps(series2.index, offset='90min')
    assert len(op) == len(series2)
    assert op[0] == pd.to_datetime('2016-01-10 01:30:00')
    assert op[-1] == pd.to_datetime('2017-01-10 01:30:00')

    op = bw.offset_timestamps(series2.index, offset='-2H')
    assert len(op) == len(series2)
    assert op[0] == pd.to_datetime('2016-01-09 22:00:00')
    assert op[-1] == pd.to_datetime('2017-01-09 22:00:00')

    # sending DataFrame with datetime index with no start end
    op = bw.offset_timestamps(series2, offset='-10min')
    assert (op.iloc[0] == series2.iloc[0]).all()
    assert (op.iloc[-1] == series2.iloc[-1]).all()
    assert len(op) == len(series2)
    assert (op.loc['2017-01-09 23:50:00'] == series2.loc['2017-01-10 00:00:00']).all()

    # sending index with start end
    op = bw.offset_timestamps(series1.index, offset='2min', date_from='2016-01-10 00:10:00')
    assert op[0] == pd.to_datetime('2016-01-10 00:00:00')
    assert op[1] == pd.to_datetime('2016-01-10 00:12:00')

    op = bw.offset_timestamps(series1.index, '2min', date_to='2016-01-10 00:30:00')
    assert op[2] == pd.to_datetime('2016-01-10 00:22:00')
    assert op[3] == pd.to_datetime('2016-01-10 00:30:00')
    assert op[4] == pd.to_datetime('2016-01-10 00:40:00')

    op = bw.offset_timestamps(series1.index, '3min', date_from='2016-01-10 00:10:00', date_to='2016-01-10 00:30:00')
    assert op[0] == pd.to_datetime('2016-01-10 00:00:00')
    assert op[1] == pd.to_datetime('2016-01-10 00:13:00')
    assert op[5] == pd.to_datetime('2016-01-10 00:50:00')

    op = bw.offset_timestamps(series1.index, '10min', date_from='2016-01-10 00:10:00', date_to='2016-01-10 00:30:00')
    assert op[0] == series1.index[0]
    assert op[1] == series1.index[2]

    # sending DataFrame with datetime index
    op = bw.offset_timestamps(series1, offset='-10min', date_from='2016-01-10 00:20:00')
    assert (op.iloc[1] == series1.iloc[1]).all()
    assert len(op) + 1 == len(series1)
    assert (op.loc['2016-01-10 00:40:00'] == series1.loc['2016-01-10 00:50:00']).all()

    op = bw.offset_timestamps(series1, offset='-10min', date_from='2016-01-10 00:20:00', overwrite=True)
    assert (op.loc['2016-01-10 00:10:00'] == series1.loc['2016-01-10 00:20:00']).all()

    op = bw.offset_timestamps(series1, '10min', date_from='2016-01-10 00:10:00', date_to='2016-01-10 00:30:00')
    assert (op.loc['2016-01-10 00:20:00'] == series1.loc['2016-01-10 00:10:00']).all()
    assert (op.loc['2016-01-10 00:40:00'] == series1.loc['2016-01-10 00:40:00']).all()
    assert len(op) + 1 == len(series1)

    op = bw.offset_timestamps(series1, '10min', date_from='2016-01-10 00:10:00', date_to='2016-01-10 00:40:00',
                              overwrite=True)
    assert (op.loc['2016-01-10 00:20:00'] == series1.loc['2016-01-10 00:10:00']).all()
    assert (op.loc['2016-01-10 00:30:00'] == series1.loc['2016-01-10 00:20:00']).all()
    assert (op.loc['2016-01-10 00:50:00'] == series1.loc['2016-01-10 00:50:00']).all()
    assert len(op) + 1 == len(series1)

    # sending Series with datetime index
    op = bw.offset_timestamps(series1.Spd60mN, offset='-10min', date_from='2016-01-10 00:20:00')
    assert (op.iloc[1] == series1.Spd60mN.iloc[1]).all()
    assert len(op) + 1 == len(series1.Spd60mN)
    assert (op.loc['2016-01-10 00:40:00'] == series1.Spd60mN.loc['2016-01-10 00:50:00']).all()

    op = bw.offset_timestamps(series1.Spd60mN, offset='-10min', date_from='2016-01-10 00:20:00', overwrite=True)
    assert (op.loc['2016-01-10 00:10:00'] == series1.Spd60mN.loc['2016-01-10 00:20:00']).all()

    op = bw.offset_timestamps(series1.Spd60mN, '10min', date_from='2016-01-10 00:10:00', date_to='2016-01-10 00:30:00')
    assert (op.loc['2016-01-10 00:20:00'] == series1.Spd60mN.loc['2016-01-10 00:10:00']).all()
    assert (op.loc['2016-01-10 00:40:00'] == series1.Spd60mN.loc['2016-01-10 00:40:00']).all()
    assert len(op) + 1 == len(series1.Spd60mN)

    op = bw.offset_timestamps(series1.Spd60mN, '10min', date_from='2016-01-10 00:10:00', date_to='2016-01-10 00:40:00',
                              overwrite=True)
    assert (op.loc['2016-01-10 00:30:00'] == series1.Spd60mN.loc['2016-01-10 00:20:00']).all()
    assert (op.loc['2016-01-10 00:40:00'] == series1.Spd60mN.loc['2016-01-10 00:30:00']).all()
    assert len(op) + 1 == len(series1.Spd60mN)

    op = bw.offset_timestamps(series1.Spd60mN, '30min', date_from='2016-01-11', date_to='2016-01-12',
                              overwrite=False)

    assert (op.loc['2016-01-11 00:30:00'] == series1.Spd60mN.loc['2016-01-11 00:00:00']).all()
    assert (op.loc['2016-01-11 23:50:00'] == series1.Spd60mN.loc['2016-01-11 23:20:00']).all()
    assert (op.loc['2016-01-12 00:00:00'] == series1.Spd60mN.loc['2016-01-12 00:00:00']).all()

    op = bw.offset_timestamps(series1.Spd60mN, '30min', date_from='2016-01-11', date_to='2016-01-12',
                              overwrite=True)
    assert (op.loc['2016-01-11 00:30:00'] == series1.Spd60mN.loc['2016-01-11 00:00:00']).all()
    assert (op.loc['2016-01-11 23:50:00'] == series1.Spd60mN.loc['2016-01-11 23:20:00']).all()
    assert (op.loc['2016-01-12 00:00:00'] == series1.Spd60mN.loc['2016-01-11 23:30:00']).all()
    assert (op.loc['2016-01-12 00:30:00'] == series1.Spd60mN.loc['2016-01-12 00:30:00']).all()

    assert bw.offset_timestamps(DATA.index[0], offset='4h') == pd.Timestamp('2016-01-09 19:30:00')
    assert bw.offset_timestamps(datetime.datetime(2016, 2, 1, 0, 20), offset='3.5h'
                                ) == datetime.datetime(2016, 2, 1, 3, 50)

    assert bw.offset_timestamps(DATA.index[0], offset='4H') == pd.Timestamp('2016-01-09 19:30:00')
    assert bw.offset_timestamps(datetime.datetime(2016, 2, 1, 0, 20), offset='3.5H'
                                ) == datetime.datetime(2016, 2, 1, 3, 50)
    assert bw.offset_timestamps(datetime.date(2016, 2, 1), offset='-5h') == datetime.datetime(2016, 1, 31, 19, 0)
    assert bw.offset_timestamps(datetime.date(2016, 2, 1), offset='-5H') == datetime.datetime(2016, 1, 31, 19, 0)
    assert bw.offset_timestamps(datetime.time(0, 20), offset='30min') == datetime.time(0, 50)


def test_average_wdirs():
    wdirs = np.array([350, 10])
    assert bw.average_wdirs(wdirs) == 0.0

    wdirs = np.array([0, 180])
    assert bw.average_wdirs(wdirs) is np.nan

    wdirs = np.array([90, 270])
    assert bw.average_wdirs(wdirs) is np.nan

    wdirs = np.array([45, 135])
    assert bw.average_wdirs(wdirs) == 90

    wdirs = np.array([135, 225])
    assert bw.average_wdirs(wdirs) == 180

    wdirs = np.array([45, 315, 225, 135])
    assert bw.average_wdirs(wdirs) is np.nan

    wdirs = np.array([225, 315])
    assert bw.average_wdirs(wdirs) == 270

    wdirs = np.array([0, 10, 20, 340, 350, 360])
    assert bw.average_wdirs(wdirs) == 0.0

    wdirs_with_nan = [15, np.nan, 25]
    assert round(bw.average_wdirs(wdirs_with_nan), 3) == 20.000

    wspds = [3, 4, 5]
    assert round(bw.average_wdirs(wdirs_with_nan, wspds), 3) == 21.253

    wspds_with_nan = [3, 4, np.nan]
    assert round(bw.average_wdirs(wdirs_with_nan, wspds_with_nan), 3) == 15.0

    wspds_with_nan = [np.nan, np.nan, np.nan]
    assert bw.average_wdirs(wdirs_with_nan, wspds_with_nan) is np.nan

    wspds_with_nan = [3, 4, np.nan]
    assert round(bw.average_wdirs(pd.Series(wdirs_with_nan), pd.Series(wspds_with_nan)), 3) == 15.0

    wdirs_with_nan = np.array(wdirs_with_nan)
    assert round(bw.average_wdirs(wdirs_with_nan), 3) == 20.000

    wdirs_with_nan = pd.Series(wdirs_with_nan)
    assert round(bw.average_wdirs(wdirs_with_nan), 3) == 20.000

    wdirs_series = pd.Series(wdirs)
    assert bw.average_wdirs(wdirs_series) == 0.0

    wspds = np.array([5, 5, 5, 5, 5, 5])
    assert bw.average_wdirs(wdirs, wspds) == 0.0

    wspds_series = pd.Series(wspds)
    assert bw.average_wdirs(wdirs_series, wspds_series) == 0.0

    wspds = np.array([5, 8.5, 10, 10, 6, 5])
    assert round(bw.average_wdirs(wdirs, wspds), 4) == 0.5774

    wdirs = np.array([[350, 10],
                      [0, 180],
                      [90, 270],
                      [45, 135],
                      [135, 225],
                      [15, np.nan]])
    wdirs_df = pd.DataFrame(wdirs)
    avg_wdirs = np.round(bw.average_wdirs(wdirs_df).values, 3)
    avg_wdirs = np.array([x for x in avg_wdirs if x == x])  # remove nans
    expected_result = [0., np.nan, np.nan, 90., 180., 15.]
    expected_result = np.array([x for x in expected_result if x == x])  # remove nans
    for i, j in zip(avg_wdirs, expected_result):
        assert i == j

    wspds = np.array([[1, 2],
                      [1, 2],
                      [1, 2],
                      [1, 2],
                      [1, 2],
                      [np.nan, 2]])
    wspds_df = pd.DataFrame(wspds)
    avg_wdirs = np.round(bw.average_wdirs(wdirs_df, wspds_df).values, 2)
    avg_wdirs = np.array([x for x in avg_wdirs if x == x])  # remove nans
    expected_result = np.array([3.36, 180., 270., 108.43, 198.43])
    for i, j in zip(avg_wdirs, expected_result):
        assert i == j

    # sines sum to a tiny negative number due to floating point, 0 is returned instead of 360 for list and DataFrame
    wdirs = np.rad2deg(np.arcsin([0.3, -0.1, -0.2]))
    assert bw.average_wdirs(wdirs) == 0.0
    assert bw.average_wdirs(pd.DataFrame([wdirs])).values[0] == 0.0

@pytest.fixture
def dummy_data():
    """
    Fixture that returns a DataFrame with wind speed equal to the month of the year.
    Wind speed in January = 1 m/s, February = 2 m/s, etc.
    """
    start_date = '2016-01-01T00:00:00'
    end_date = '2016-12-31T11:59:59'
    
    date_times = pd.date_range(start_date, end_date, freq='10min')
    
    # Vectorized approach - compatible with all pandas versions
    dummy_wind_speeds = date_times.month.values
    dummy_wdirs = (date_times.month.values - 1) * 30
    
    dummy_wind_speeds_df = pd.DataFrame(
        {'wspd': dummy_wind_speeds, 'wdir': dummy_wdirs},
        index=date_times
    )
    dummy_wind_speeds_df.index.name = 'Timestamp'
    
    return dummy_wind_speeds_df


def test_average_data_by_period(dummy_data):
    bw.average_data_by_period(DATA[['Spd80mN']], period='1h')
    bw.average_data_by_period(DATA[['Spd80mN']], period='1H')
    # hourly averages
    bw.average_data_by_period(DATA.Spd80mN, period='1h')
    bw.average_data_by_period(DATA.Spd80mN, period='1H')
    # hourly average with coverage filtering
    bw.average_data_by_period(DATA.Spd80mN, period='1h', coverage_threshold=0.9)
    bw.average_data_by_period(DATA.Spd80mN, period='1h', coverage_threshold=1)
    bw.average_data_by_period(DATA.Spd80mN, period='1H', coverage_threshold=0.9)
    bw.average_data_by_period(DATA.Spd80mN, period='1H', coverage_threshold=1)
    # return coverage with filtering
    bw.average_data_by_period(DATA.Spd80mN, period='1h', coverage_threshold=0.9,
                              return_coverage=True)
    bw.average_data_by_period(DATA.Spd80mN, period='1H', coverage_threshold=0.9,
                              return_coverage=True)
    # return coverage without filtering
    bw.average_data_by_period(DATA.Spd80mN, period='1h', return_coverage=True)
    bw.average_data_by_period(DATA.Spd80mN, period='1H', return_coverage=True)

    # monthly averages
    bw.average_data_by_period(DATA.Spd80mN, period='1M')
    # hourly average with coverage filtering
    bw.average_data_by_period(DATA.Spd80mN, period='1M', coverage_threshold=0.9)
    bw.average_data_by_period(DATA.Spd80mN, period='1M', coverage_threshold=1)
    # return coverage with filtering
    bw.average_data_by_period(DATA.Spd80mN, period='1M', coverage_threshold=0.9, return_coverage=True)
    # return coverage without filtering
    bw.average_data_by_period(DATA.Spd80mN, period='1M', return_coverage=True)

    # weekly averages
    bw.average_data_by_period(DATA.Spd80mN, period='2W')
    # hourly average with coverage filtering
    bw.average_data_by_period(DATA.Spd80mN, period='2W', coverage_threshold=0.9)
    bw.average_data_by_period(DATA.Spd80mN, period='2W', coverage_threshold=1)
    # return coverage with filtering
    bw.average_data_by_period(DATA.Spd80mN, period='2W', coverage_threshold=0.9, return_coverage=True)
    # return coverage without filtering
    bw.average_data_by_period(DATA.Spd80mN, period='2W', return_coverage=True)
    # Test error msg when period is less than data resolution
    with pytest.raises(ValueError) as except_info:
        bw.average_data_by_period(DATA.Spd80mN, period='5min')
    assert str(except_info.value) == "The time period specified is less than the temporal resolution of the data. " \
                                     "For example, hourly data should not be averaged to 10 minute data."

    average_monthly_speed = bw.average_data_by_period(dummy_data.wspd, period='1M')
    # test average wind speed for each month
    for i in range(0, 11):
        assert average_monthly_speed.iloc[i] == i + 1
    # test average wind speed and direction for each month
    average_monthly_speed = bw.average_data_by_period(dummy_data, period='1M', wdir_column_names='wdir')
    for i in range(0, 11):
        assert average_monthly_speed.iloc[i].wspd == i + 1
        assert round(average_monthly_speed.iloc[i].wdir, 0) == i * 30
    # test when only 1 wdir column is sent
    average_monthly_speed = bw.average_data_by_period(dummy_data['wdir'], period='1M', wdir_column_names='wdir')
    for i in range(0, 11):
        assert round(average_monthly_speed.iloc[i], 0) == i * 30
    # test when the data doesn't actually contain the wdir column name sent
    with pytest.raises(KeyError) as except_info:
        bw.average_data_by_period(dummy_data['wspd'], period='1M', wdir_column_names='wdir')
    assert str(except_info.value) == '"\'wdir\' not in data sent."'
    with pytest.raises(KeyError) as except_info:
        bw.average_data_by_period(dummy_data, period='1M', wdir_column_names='wdirXXXXX')
    assert str(except_info.value) == '"\'wdirXXXXX\' not in data sent."'
    # test when wdir_column_names sent but aggregation_method is not mean
    with pytest.raises(KeyError) as except_info:
        bw.average_data_by_period(dummy_data['wdir'], period='1M', wdir_column_names='wdir', aggregation_method='sum')
    assert str(except_info.value) == '"Vector averaging is only applied when \'aggregation_method\' is \'mean\'. ' \
                                     'Either set \'wdir_column_names\' to None or set \'aggregation_method\'=\'mean\'"'
    # test average wind speed and direction for each month with 99% coverage required
    average_monthly_speed = bw.average_data_by_period(dummy_data, period='1M', wdir_column_names='wdir',
                                                      coverage_threshold=0.99, return_coverage=True)
    assert average_monthly_speed[0].count().wspd == 11  # the returned wspd has only 11 months
    assert average_monthly_speed[1].count().wspd_Coverage == 12  # the returned coverage has 12 months

    # test average annual wind speed
    average_annual_speed = bw.average_data_by_period(dummy_data.wspd, period='1YS')
    assert round(average_annual_speed.iloc[0].item(), 3) == 6.506
    average_annual_speed = bw.average_data_by_period(dummy_data.wspd, period='1AS')
    assert round(average_annual_speed.iloc[0].item(), 3) == 6.506
    # average DATA to monthly
    data_monthly = bw.average_data_by_period(DATA_CLND[WSPD_COLS + WDIR_COLS], period='1MS',
                                             wdir_column_names=WDIR_COLS,
                                             aggregation_method='mean', coverage_threshold=0.95, return_coverage=True)
    count_months = [('Spd80mN', 19),
                    ('Spd80mS', 17),
                    ('Spd60mN', 19),
                    ('Spd60mS', 19),
                    ('Spd40mN', 19),
                    ('Spd40mS', 19),
                    ('Dir78mS', 16),
                    ('Dir58mS', 8),
                    ('Dir38mS', 19)]
    idx = 0
    for col_name, val in data_monthly[0].count().items():
        assert col_name == count_months[idx][0]
        assert val == count_months[idx][1]
        idx += 1
    count_cov_months = [('Spd80mN_Coverage', 23),
                        ('Spd80mS_Coverage', 23),
                        ('Spd60mN_Coverage', 23),
                        ('Spd60mS_Coverage', 23),
                        ('Spd40mN_Coverage', 23),
                        ('Spd40mS_Coverage', 23),
                        ('Dir78mS_Coverage', 23),
                        ('Dir58mS_Coverage', 23),
                        ('Dir38mS_Coverage', 23)]
    idx = 0
    for col_name, val in data_monthly[1].count().items():
        assert col_name == count_cov_months[idx][0]
        assert val == count_cov_months[idx][1]
        idx += 1

    # test when very low coverage timeseries is used
    data_test = DATA[['Spd80mN', 'Spd80mS', 'Dir78mS']][:'2016-03-31']
    data_test.reset_index(inplace=True)
    drop_indices = np.random.choice(data_test.index, 11800, replace=False)
    data_test = data_test.drop(drop_indices)
    data_test.set_index('Timestamp', inplace=True)
    data_test.sort_index(inplace=True)
    data_monthly, coverage_monthly = bw.average_data_by_period(data_test, period='1M', wdir_column_names='Dir78mS',
                                                               return_coverage=True,
                                                               data_resolution=pd.DateOffset(minutes=10))
    table_count = data_test.resample('1MS', closed='left', label='left').count()
    assert (table_count['Dir78mS']['2016-01-01'] / (31 * 24 * 6) - coverage_monthly['Dir78mS_Coverage']['2016-01-01']
            ) < 1e-5
    assert (table_count['Spd80mN']['2016-01-01'] / (31 * 24 * 6) - coverage_monthly['Spd80mN_Coverage']['2016-01-01']
            ) < 1e-5
    # input data_resolution
    data1 = DATA[:'2016-01-10'].copy()
    data1.reset_index(inplace=True)
    drop_indices = np.array([60, 36, 140, 16, 101, 40, 158, 122, 151, 34, 117, 159, 26,
                             169, 132, 124, 98, 141, 127, 100, 115, 119, 59, 17, 166, 61,
                             10, 106, 57, 13, 187, 174, 28, 63, 85, 130, 23, 148, 0,
                             145, 8, 149, 185, 170, 73, 9, 79, 65, 136, 6, 54, 172,
                             108, 29, 107, 102, 123, 168, 89, 182, 173, 167, 125, 33, 114,
                             113, 84, 41, 110, 30, 179, 43, 134, 142, 171, 155, 25, 135,
                             163, 92, 183, 49, 104, 46, 68, 116, 53, 87, 184, 146, 153,
                             1, 77, 164, 161, 165, 94, 4, 58, 103, 19, 2, 48, 88,
                             152, 96, 82, 55, 32, 42, 15, 51, 70, 3, 147, 78, 86,
                             69, 131, 144, 181, 45, 31, 175, 97, 21, 143, 186, 137, 120,
                             176, 80, 156, 14, 105, 47, 67, 22, 12, 128, 71, 5, 139,
                             81, 154, 62, 121, 27, 39, 91, 75, 112, 66, 93, 38, 44,
                             177, 99, 11, 76, 64, 35, 56, 109, 83, 90, 162, 50, 180,
                             52, 72, 129, 111, 157, 150, 20, 24, 118, 178, 160])
    data1 = data1.drop(drop_indices)
    data1 = data1.set_index('Timestamp')
    assert (bw.average_data_by_period(data1.Spd80mS, period='10min', data_resolution=pd.DateOffset(minutes=10)).dropna()
            == data1.Spd80mS).all()
    with pytest.raises(ValueError) as except_info:
        bw.average_data_by_period(data1.Spd80mS, period='10min')
    assert str(except_info.value) == "The time period specified is less than the temporal resolution of the data. " \
                                     "For example, hourly data should not be averaged to 10 minute data."
    with pytest.raises(TypeError) as except_info:
        bw.average_data_by_period(data1.Spd80mS, period='10min', data_resolution=pd.Timedelta('10min'))
    assert str(except_info.value) == "Input data_resolution is Timedelta. A Pandas DateOffset should be used instead."

    # vector averaged wind directions match average_wdirs() applied to each averaging period
    for period in ['1h', '1D']:
        data_avg = bw.average_data_by_period(DATA_CLND[WDIR_COLS], period=period, wdir_column_names=WDIR_COLS,
                                             coverage_threshold=0)
        expected = DATA_CLND[WDIR_COLS].resample(period, closed='left', label='left').agg(bw.average_wdirs)
        assert np.allclose(data_avg, expected, rtol=0, atol=1e-9, equal_nan=True)

    # opposite directions cancel out and return NaN, 360 is returned as 0 and NaN directions are ignored
    wdirs = pd.Series([0, 180, 350, 10, 360, 360, 90, np.nan], name='wdir',
                      index=pd.to_datetime(['2020-01-01 00:00', '2020-01-01 00:30', '2020-01-01 01:00',
                                            '2020-01-01 01:30', '2020-01-01 02:00', '2020-01-01 02:30',
                                            '2020-01-01 03:00', '2020-01-01 03:30']))
    data_avg = bw.average_data_by_period(wdirs, period='1h', wdir_column_names='wdir', coverage_threshold=0,
                                         data_resolution=pd.DateOffset(minutes=30))
    assert np.isnan(data_avg.iloc[0])
    assert data_avg.iloc[1] == 0.0
    assert data_avg.iloc[2] == 0.0
    assert data_avg.iloc[3] == 90.0


def test_merge_datasets_by_period():
    mrgd_data = bw.merge_datasets_by_period(DATA_CLND['Spd80mN'], MERRA2['WS50m_m/s'], period='1MS',
                                            wdir_column_names_1=None, wdir_column_names_2=None,
                                            coverage_threshold_1=None, coverage_threshold_2=None,
                                            aggregation_method_1='mean', aggregation_method_2='mean')
    spd80mn_monthly_mean_list = [9.25346307, 8.90438194, 6.43050216, 6.59887454, 8.72965727,
                                 5.10815648, 6.96853427, 7.09395587, 8.18052477, 6.66944556,
                                 6.74182714, 8.90077755, 7.83337582, 9.13450868, 7.48893795,
                                 7.78338958, 6.49058893, 8.52524884, 6.78224843, 6.7158853,
                                 7.08256829, 9.47901579, 7.35934137]
    # data_monthly_index_list = ['2016-01-01', '2016-02-01', '2016-03-01', '2016-04-01',
    #                            '2016-05-01', '2016-06-01', '2016-07-01', '2016-08-01',
    #                            '2016-09-01', '2016-10-01', '2016-11-01', '2016-12-01',
    #                            '2017-01-01', '2017-02-01', '2017-03-01', '2017-04-01',
    #                            '2017-05-01', '2017-06-01', '2017-07-01', '2017-08-01',
    #                            '2017-09-01', '2017-10-01', '2017-11-01']
    spd80mn_monthly_cov_list = [0.71886201, 1., 0.98454301, 1., 0.36536738, 1., 1., 1., 1., 1., 0.93472222, 1.,
                                0.9858871, 1., 1., 1., 1., 1., 1., 1., 1., 0.99283154, 0.74861111]
    m2_monthly_mean_list = [9.62391129, 9.01344253, 6.85649462, 6.66197639, 6.99338038,
                            5.29984306, 6.73991667, 7.11679032, 8.39015556, 6.83381317,
                            6.84408889, 9.0631707, 8.28869355, 9.2853869, 7.62800806,
                            7.73957917, 6.63575403, 7.81355417]

    assert len(mrgd_data) == 18
    for idx, row in enumerate(mrgd_data.iterrows()):
        assert round(spd80mn_monthly_mean_list[idx], 5) == round(row[1]['Spd80mN'], 5)
        assert round(spd80mn_monthly_cov_list[idx], 5) == round(row[1]['Spd80mN_Coverage'], 5)
        assert round(m2_monthly_mean_list[idx], 5) == round(row[1]['WS50m_m/s'], 5)

    mrgd_data = bw.merge_datasets_by_period(DATA_CLND['Spd80mN'], MERRA2['WS50m_m/s'], period='1MS',
                                            wdir_column_names_1=None, wdir_column_names_2=None,
                                            coverage_threshold_1=0.99, coverage_threshold_2=1,
                                            aggregation_method_1='sum', aggregation_method_2='sum')
    assert len(mrgd_data) == 13

    mrgd_data = bw.merge_datasets_by_period(DATA_CLND['Spd80mN'],
                                            MERRA2['WS50m_m/s'][MERRA2.index.month.isin([2, 4, 6, 8, 10, 12])],
                                            period='1MS',
                                            wdir_column_names_1=None, wdir_column_names_2=None,
                                            coverage_threshold_1=0.99, coverage_threshold_2=1,
                                            aggregation_method_1='sum', aggregation_method_2='sum')
    assert len(mrgd_data) == 9

    mrgd_data = bw.merge_datasets_by_period(DATA_CLND['Dir78mS'], MERRA2['WD50m_deg'],
                                            period='1MS',
                                            wdir_column_names_1=['Dir78mS'], wdir_column_names_2='WD50m_deg',
                                            coverage_threshold_1=0.99, coverage_threshold_2=1,
                                            aggregation_method_1='mean', aggregation_method_2='mean')
    assert len(mrgd_data) == 13

    # Test when target data is missing when overlapping timestamp is found.
    data_spd80mn_even_months = DATA_CLND[['Spd80mN', 'Dir78mS']][DATA_CLND.index.month.isin([2, 4, 6, 8, 10, 12])]
    mrgd_data = bw.merge_datasets_by_period(MERRA2['WS50m_m/s']['2016-03-03':],
                                            data_spd80mn_even_months['2016-02-09 00:00:00':],
                                            period='5D',
                                            coverage_threshold_1=1, coverage_threshold_2=1,
                                            aggregation_method_1='mean', aggregation_method_2='mean',
                                            wdir_column_names_2='Dir78mS')
    assert mrgd_data.index[0] == pd.to_datetime('2016-04-02 00:00:00')

    mrgd_data = bw.merge_datasets_by_period(MERRA2['WS50m_m/s']['2016-03-03':],
                                            data_spd80mn_even_months['Spd80mN']['2016-02-09 00:00:00':],
                                            period='5D',
                                            coverage_threshold_1=1, coverage_threshold_2=1,
                                            aggregation_method_1='mean', aggregation_method_2='mean')
    assert mrgd_data.index[0] == pd.to_datetime('2016-04-02 00:00:00')
    # input data_resolution
    data1 = DATA[:'2016-01-10'].copy()
    data1.reset_index(inplace=True)
    drop_indices = np.array([60, 36, 140, 16, 101, 40, 158, 122, 151, 34, 117, 159, 26,
                             169, 132, 124, 98, 141, 127, 100, 115, 119, 59, 17, 166, 61,
                             10, 106, 57, 13, 187, 174, 28, 63, 85, 130, 23, 148, 0,
                             145, 8, 149, 185, 170, 73, 9, 79, 65, 136, 6, 54, 172,
                             108, 29, 107, 102, 123, 168, 89, 182, 173, 167, 125, 33, 114,
                             113, 84, 41, 110, 30, 179, 43, 134, 142, 171, 155, 25, 135,
                             163, 92, 183, 49, 104, 46, 68, 116, 53, 87, 184, 146, 153,
                             1, 77, 164, 161, 165, 94, 4, 58, 103, 19, 2, 48, 88,
                             152, 96, 82, 55, 32, 42, 15, 51, 70, 3, 147, 78, 86,
                             69, 131, 144, 181, 45, 31, 175, 97, 21, 143, 186, 137, 120,
                             176, 80, 156, 14, 105, 47, 67, 22, 12, 128, 71, 5, 139,
                             81, 154, 62, 121, 27, 39, 91, 75, 112, 66, 93, 38, 44,
                             177, 99, 11, 76, 64, 35, 56, 109, 83, 90, 162, 50, 180,
                             52, 72, 129, 111, 157, 150, 20, 24, 118, 178, 160])
    data1 = data1.drop(drop_indices)
    data1 = data1.set_index('Timestamp')
    mrgd_data = bw.merge_datasets_by_period(MERRA2[['WS50m_m/s', 'WD50m_deg']], data1[['Spd80mN', 'Dir78mS']],
                                            period='1MS',
                                            wdir_column_names_1='WD50m_deg', wdir_column_names_2='Dir78mS',
                                            coverage_threshold_1=0, coverage_threshold_2=0,
                                            aggregation_method_1='mean', aggregation_method_2='mean',
                                            data_1_resolution=pd.DateOffset(hours=1),
                                            data_2_resolution=pd.DateOffset(minutes=10))

    assert round(mrgd_data['Spd80mN_Coverage'].values[0], 8) == 0.00179211


def test_scale_wind_speed():

    assert bw.scale_wind_speed(3, 0.5) == 1.5
    assert (bw.scale_wind_speed(np.array([0, 1, 2]), 0.5) == [0, 0.5, 1]).all()
    assert (bw.scale_wind_speed(DATA_CLND['Spd40mN'].tail(3), 0.5) == [4.015, 3.4055, 2.9325]).all()

    df = pd.DataFrame({'Spd_100m': [0.5, 1.2], 'Spd_101m': [3, 4], 'c': ['a', 'b']})
    result_df = pd.DataFrame({'Spd_100m': [1.0, 2.4], 'Spd_101m': [6, 8], 'c': ['a', 'b']})
    assert result_df.equals(bw.scale_wind_speed(df, 2))


def test_offset_timestamps_keeps_index_name():
    data = DATA_CLND[['Spd80mN']].head(10)
    assert bw.offset_timestamps(data, offset='1h').index.name == data.index.name
    assert bw.offset_timestamps(data['Spd80mN'], offset='-1h', overwrite=True).index.name == data.index.name
    assert bw.offset_timestamps(data.index, offset='1h').name == data.index.name


def test_resolve_period_date_to():
    from brightwind.transform.transform import _resolve_period_date_to
    last_timestamp = pd.Timestamp('2024-01-01 12:00')
    # exclusive date_to, equal to the next date_from, is kept
    assert _resolve_period_date_to('2024-01-01T06:00:00', last_timestamp,
                                   {'date_from': '2024-01-01T06:00:00'}) == '2024-01-01T06:00:00'
    # inclusive date_to (last timestamp of the period) ends where the next period starts
    assert _resolve_period_date_to('2024-01-01T05:50:00', last_timestamp,
                                   {'date_from': '2024-01-01T06:00:00'}) == '2024-01-01T06:00:00'
    # date_to at or after the last timestamp of the data runs to the end of the data
    assert _resolve_period_date_to('2024-01-01T12:00:00', last_timestamp) is None
    assert _resolve_period_date_to('2100-12-31', last_timestamp) is None
    assert _resolve_period_date_to(None, last_timestamp) is None
    # date_to before the end of the data with no next period is kept
    assert _resolve_period_date_to('2024-01-01T06:00:00', last_timestamp) == '2024-01-01T06:00:00'


def _utc_test_data(date_from='2024-01-01 00:00', date_to='2024-01-01 06:00', freq='1h', name='Timestamp'):
    index = pd.date_range(date_from, date_to, freq=freq, name=name)
    return pd.DataFrame({'Spd80mN': np.arange(len(index), dtype=float)}, index=index)


def _station_with_logger_configs(configs):
    """Demo measurement station with logger main configs (serial number, date_from, date_to, offset_from_utc_hrs)."""
    with open(bw.demo_datasets.demo_wra_data_model) as file:
        data_model = json.load(file)
    logger_main_config = data_model['measurement_location'][0]['logger_main_config'][0]
    data_model['measurement_location'][0]['logger_main_config'] = [
        dict(logger_main_config, logger_serial_number=serial_number, date_from=date_from, date_to=date_to,
             offset_from_utc_hrs=offset)
        for serial_number, date_from, date_to, offset in configs]
    return bw.MeasurementStation(data_model)


def test_get_logger_utc_offsets():
    assert _get_logger_utc_offsets(STATION) == [
        {'logger_serial_number': '1234567', 'date_from': '2016-01-09T15:30:00', 'date_to': None,
         'offset_from_utc_hrs': None}]

    station = _station_with_logger_configs([
        ('1', '2016-06-01T00:00:00', '2016-09-01T00:00:00', 1), ('1', '2016-01-01T00:00:00', '2016-03-01T00:00:00', 0),
        ('1', '2016-03-01T00:00:00', '2016-05-31T23:50:00', 1),
        ('1', '2016-09-01T00:00:00', '2016-10-01T00:00:00', None), ('1', '2016-10-01T00:00:00', None, 0)])
    # sorted, inclusive date_to made exclusive, consecutive equal offsets merged and the unknown offset kept
    assert _get_logger_utc_offsets(station) == [
        {'logger_serial_number': '1', 'date_from': '2016-01-01T00:00:00', 'date_to': '2016-03-01T00:00:00',
         'offset_from_utc_hrs': 0.0},
        {'logger_serial_number': '1', 'date_from': '2016-03-01T00:00:00', 'date_to': '2016-09-01T00:00:00',
         'offset_from_utc_hrs': 1.0},
        {'logger_serial_number': '1', 'date_from': '2016-09-01T00:00:00', 'date_to': '2016-10-01T00:00:00',
         'offset_from_utc_hrs': None},
        {'logger_serial_number': '1', 'date_from': '2016-10-01T00:00:00', 'date_to': None,
         'offset_from_utc_hrs': 0.0}]

    # a logger main config repeated for each lidar config is not repeated in the periods
    lidar_periods = _get_logger_utc_offsets(STATION_LIDAR)
    assert len(lidar_periods) == len({(period['date_from'], period['date_to']) for period in lidar_periods})

    with pytest.raises(TypeError):
        _get_logger_utc_offsets(STATION.data_model)
    with pytest.raises(ValueError, match='not found in the logger main configs'):
        _get_logger_utc_offsets(STATION, logger_serial_numbers=['999'])


def test_get_logger_utc_offsets_overlapping_loggers():
    # Logger 'A' covers two months at UTC+01:00, logger 'B' runs from February at UTC+00:00 and is still installed
    station = _station_with_logger_configs([('A', '2024-01-01T00:00:00', '2024-03-01T00:00:00', 1),
                                            ('B', '2024-02-01T00:00:00', None, 0)])
    # by default the logger covering the longest time is used where they overlap, with a warning. With the data
    # ending in June, B (no date_to) covers four months
    with pytest.warns(UserWarning, match='from 2024-02-01 00:00:00 to 2024-03-01 00:00:00 \\(exclusive\\): logger B '
                                         'at UTC\\+00:00, logger A at UTC\\+01:00; logger B used'):
        periods = _get_logger_utc_offsets(station, data_end_date='2024-06-01T00:00:00')
    assert periods == [
        {'logger_serial_number': 'A', 'date_from': '2024-01-01T00:00:00', 'date_to': '2024-02-01T00:00:00',
         'offset_from_utc_hrs': 1.0},
        {'logger_serial_number': 'B', 'date_from': '2024-02-01T00:00:00', 'date_to': None, 'offset_from_utc_hrs': 0.0}]
    # with no data_end_date, B covers up to the present time
    with pytest.warns(UserWarning, match='logger B used'):
        assert _get_logger_utc_offsets(station) == periods

    # with the data ending on 2024-02-10, B covers nine days, so A is used
    periods_a_first = [
        {'logger_serial_number': 'A', 'date_from': '2024-01-01T00:00:00', 'date_to': '2024-03-01T00:00:00',
         'offset_from_utc_hrs': 1.0},
        {'logger_serial_number': 'B', 'date_from': '2024-03-01T00:00:00', 'date_to': None, 'offset_from_utc_hrs': 0.0}]
    with pytest.warns(UserWarning, match='logger A used'):
        assert _get_logger_utc_offsets(station, data_end_date=pd.Timestamp('2024-02-10')) == periods_a_first

    # convert_measurement_station_timestamps_to_utc uses the last timestamp of the data as data_end_date
    data = _utc_test_data('2024-02-09 22:00', '2024-02-10 00:00')
    with pytest.warns(UserWarning, match='logger A used'):
        data_utc = bw.convert_measurement_station_timestamps_to_utc(data, station)
    assert data_utc.index[0] == pd.Timestamp('2024-02-09 21:00')

    # in the order of priority given, with no warning
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert _get_logger_utc_offsets(station, logger_serial_numbers=['B', 'A']) == [
            {'logger_serial_number': 'A', 'date_from': '2024-01-01T00:00:00', 'date_to': '2024-02-01T00:00:00',
             'offset_from_utc_hrs': 1.0},
            {'logger_serial_number': 'B', 'date_from': '2024-02-01T00:00:00', 'date_to': None,
             'offset_from_utc_hrs': 0.0}]
        # only the loggers given are used
        assert _get_logger_utc_offsets(station, logger_serial_numbers=['B']) == [
            {'logger_serial_number': 'B', 'date_from': '2024-02-01T00:00:00', 'date_to': None,
             'offset_from_utc_hrs': 0.0}]

    # converting with the priority given, logger A's data to 2024-02-01 00:00 then logger B's
    data = _utc_test_data('2024-01-31 22:00', '2024-02-01 02:00')
    with pytest.warns(UserWarning, match='gap of 1 hours') as record:
        data_utc = bw.convert_measurement_station_timestamps_to_utc(data, station, logger_serial_numbers=['B', 'A'])
    assert not any('Loggers with different offsets' in str(warning.message) for warning in record)
    assert list(data_utc['Spd80mN']) == [0, 1, 2, 3, 4]
    assert data_utc.index[0] == pd.Timestamp('2024-01-31 21:00')
    assert data_utc.index[2] == pd.Timestamp('2024-02-01 00:00')


def test_convert_timestamps_to_utc_single_offset():
    data = _utc_test_data()
    data_utc = _convert_timestamps_to_utc(data, [{'date_from': None, 'date_to': None, 'offset_from_utc_hrs': 2}])
    assert (data_utc.index == data.index - pd.Timedelta(hours=2)).all()
    assert (data_utc['Spd80mN'].values == data['Spd80mN'].values).all()
    assert data_utc.index.name == 'Timestamp'
    # input not changed
    assert data.index[0] == pd.Timestamp('2024-01-01 00:00')


def test_convert_timestamps_to_utc_negative_offsets_not_shifted_twice():
    # Logger on UTC-05:00 then UTC-04:00 (clock moved forward at 02:00, so 02:00 to 03:00 is not logged)
    data = _utc_test_data('2024-03-10 00:00', '2024-03-10 05:00')
    data = data.drop(pd.Timestamp('2024-03-10 02:00'))
    utc_offsets = [{'date_from': None, 'date_to': '2024-03-10T02:00:00', 'offset_from_utc_hrs': -5},
                   {'date_from': '2024-03-10T03:00:00', 'date_to': None, 'offset_from_utc_hrs': -4}]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        data_utc = _convert_timestamps_to_utc(data, utc_offsets)
    assert list(data_utc.index) == list(pd.date_range('2024-03-10 05:00', '2024-03-10 09:00', freq='1h'))
    assert list(data_utc['Spd80mN']) == [0, 1, 3, 4, 5]


def test_convert_timestamps_to_utc_end_of_summer_time_gap():
    # Logger on UTC+01:00 until 02:00 logger time, then on UTC+00:00. The repeated hour was overwritten.
    data = _utc_test_data('2024-10-27 00:00', '2024-10-27 04:00')
    utc_offsets = [{'date_from': None, 'date_to': '2024-10-27T02:00:00', 'offset_from_utc_hrs': 1},
                   {'date_from': '2024-10-27T02:00:00', 'date_to': None, 'offset_from_utc_hrs': 0}]
    with pytest.warns(UserWarning, match='gap of 1 hours in the converted timestamps from 2024-10-27 01:00:00 to '
                                         '2024-10-27 02:00:00'):
        data_utc = _convert_timestamps_to_utc(data, utc_offsets)
    assert list(data_utc.index) == [pd.Timestamp(t) for t in ['2024-10-26 23:00', '2024-10-27 00:00',
                                                              '2024-10-27 02:00', '2024-10-27 03:00',
                                                              '2024-10-27 04:00']]


def test_convert_timestamps_to_utc_inclusive_date_to():
    # date_to given as the last timestamp of each period (inclusive) rather than exclusive
    data = _utc_test_data('2024-01-01 00:00', '2024-01-01 05:00')
    utc_offsets = [{'date_from': '2024-01-01T00:00:00', 'date_to': '2024-01-01T02:00:00', 'offset_from_utc_hrs': 9},
                   {'date_from': '2024-01-01T03:00:00', 'date_to': '2024-01-01T05:00:00', 'offset_from_utc_hrs': 10}]
    with pytest.warns(UserWarning) as record:
        data_utc = _convert_timestamps_to_utc(data, utc_offsets)
    assert not any('not covered' in str(warning.message) for warning in record)
    # 02:00, the last timestamp of the first period, is shifted by -9 hours, and 05:00, the last timestamp of the
    # data, by -10 hours. 03:00 at UTC+10:00 lands on 17:00, the same as 02:00 at UTC+09:00, and is removed.
    assert list(data_utc.index) == [pd.Timestamp(t) for t in ['2023-12-31 15:00', '2023-12-31 16:00',
                                                              '2023-12-31 17:00', '2023-12-31 18:00',
                                                              '2023-12-31 19:00']]
    assert list(data_utc['Spd80mN']) == [0, 1, 2, 4, 5]


def test_convert_timestamps_to_utc_overlap_removes_duplicates():
    data = _utc_test_data('2024-01-01 00:00', '2024-01-01 05:00')
    utc_offsets = [{'date_from': None, 'date_to': '2024-01-01T03:00:00', 'offset_from_utc_hrs': 0},
                   {'date_from': '2024-01-01T03:00:00', 'date_to': None, 'offset_from_utc_hrs': 2}]
    with pytest.warns(UserWarning) as record:
        data_utc = _convert_timestamps_to_utc(data, utc_offsets)
    messages = [str(warning.message) for warning in record]
    assert any('overlap from 2024-01-01 01:00:00 to 2024-01-01 02:00:00 (inclusive, UTC)' in m for m in messages)
    assert any('2 duplicate timestamp(s)' in m and '2024-01-01 01:00:00, 2024-01-01 02:00:00' in m
               for m in messages)
    assert list(data_utc['Spd80mN']) == [0, 1, 2, 5]


def test_convert_timestamps_to_utc_unknown_offset_and_not_covered():
    data = _utc_test_data('2024-01-01 00:00', '2024-01-01 05:00')
    utc_offsets = [{'date_from': '2024-01-01T01:00:00', 'date_to': '2024-01-01T03:00:00', 'offset_from_utc_hrs': None},
                   {'date_from': '2024-01-01T03:00:00', 'date_to': '2024-01-01T04:00:00', 'offset_from_utc_hrs': 0.5}]
    with pytest.warns(UserWarning) as record:
        data_utc = _convert_timestamps_to_utc(data, utc_offsets)
    messages = [str(warning.message) for warning in record]
    assert any('No logger offset from UTC is on record from 2024-01-01T01:00:00 to 2024-01-01T03:00:00 (exclusive)'
               in m for m in messages)
    assert any('3 timestamp(s) are not covered' in m
               and '2024-01-01 00:00:00, 2024-01-01 04:00:00, 2024-01-01 05:00:00' in m for m in messages)
    assert list(data_utc.index) == [pd.Timestamp(t) for t in ['2024-01-01 00:00', '2024-01-01 01:00',
                                                              '2024-01-01 02:00', '2024-01-01 02:30',
                                                              '2024-01-01 04:00', '2024-01-01 05:00']]


def test_convert_timestamps_to_utc_series_inplace():
    series = _utc_test_data()['Spd80mN']
    result = _convert_timestamps_to_utc(series, [{'date_from': None, 'date_to': None, 'offset_from_utc_hrs': 5.5}],
                                        inplace=True)
    assert result is series
    assert series.index[0] == pd.Timestamp('2023-12-31 18:30')


def test_convert_measurement_station_timestamps_to_utc():
    station = _station_with_logger_configs([('A', '2024-01-01T00:00:00', None, 2)])
    data = _utc_test_data()
    data_utc = bw.convert_measurement_station_timestamps_to_utc(data, station)
    assert (data_utc.index == data.index - pd.Timedelta(hours=2)).all()
    assert data_utc.index.name == 'Timestamp'
    # input not changed
    assert data.index[0] == pd.Timestamp('2024-01-01 00:00')

    # Series and inplace
    series = _utc_test_data()['Spd80mN']
    result = bw.convert_measurement_station_timestamps_to_utc(series, station, inplace=True)
    assert result is series
    assert series.index[0] == pd.Timestamp('2023-12-31 22:00')

    # the demo measurement station has no offset from UTC on record
    with pytest.warns(UserWarning, match='No logger offset from UTC is on record'):
        data_utc = bw.convert_measurement_station_timestamps_to_utc(DATA_CLND.head(5), STATION)
    assert (data_utc.index == DATA_CLND.head(5).index).all()


def test_convert_measurement_station_timestamps_to_utc_invalid_inputs():
    data = _utc_test_data()
    with pytest.raises(TypeError):
        bw.convert_measurement_station_timestamps_to_utc(data.reset_index(), STATION)
    with pytest.raises(TypeError):
        bw.convert_measurement_station_timestamps_to_utc(data.tz_localize('UTC'), STATION)
    with pytest.raises(ValueError, match='duplicate timestamp'):
        bw.convert_measurement_station_timestamps_to_utc(pd.concat([data, data.head(1)]), STATION)
    with pytest.raises(TypeError, match='must be a bw.MeasurementStation'):
        bw.convert_measurement_station_timestamps_to_utc(data, STATION.data_model)
    with pytest.raises(ValueError, match='not found in the logger main configs'):
        bw.convert_measurement_station_timestamps_to_utc(data, STATION, logger_serial_numbers=['999'])
    with pytest.raises(ValueError, match='outside the valid range'):
        bw.convert_measurement_station_timestamps_to_utc(
            data, _station_with_logger_configs([('A', '2024-01-01T00:00:00', None, 15)]))


def test_convert_timestamps_to_utc_invalid_utc_offsets():
    data = _utc_test_data()
    with pytest.raises(TypeError):
        _convert_timestamps_to_utc(data, 'UTC+1')
    with pytest.raises(TypeError):
        _convert_timestamps_to_utc(data, [{'date_from': None, 'date_to': None, 'offset_from_utc_hrs': '1'}])
    with pytest.raises(ValueError):
        _convert_timestamps_to_utc(data, [{'date_from': None, 'date_to': None}])
    with pytest.raises(ValueError, match='outside the valid range'):
        _convert_timestamps_to_utc(data, [{'date_from': None, 'date_to': None, 'offset_from_utc_hrs': 15}])
