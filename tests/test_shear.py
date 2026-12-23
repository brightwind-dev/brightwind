import pytest
import brightwind as bw
import numpy as np
import pandas as pd
import matplotlib.colors as mpl_colors

DATA = bw.load_csv(bw.demo_datasets.demo_data)
DATA = bw.apply_cleaning(DATA, bw.demo_datasets.demo_cleaning_file)
WSPD_COLS = ['Spd80mN', 'Spd80mS', 'Spd60mN', 'Spd60mS', 'Spd40mN', 'Spd40mS']
WDIR_COLS = ['Dir78mS', 'Dir58mS', 'Dir38mS']


def test_average():
    # Specify columns in data which contain the anemometer measurements from which to calculate shear
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    # Specify the heights of these anemometers
    heights = [80, 60, 40]

    # Test initialisation
    shear_avg_power_law = bw.Shear.Average(anemometers, heights)
    shear_avg_log_law = bw.Shear.Average(anemometers, heights, calc_method='log_law')

    # Test attributes
    assert round(shear_avg_power_law.alpha, 4) == 0.1434
    assert round(shear_avg_log_law.roughness, 4) == 0.0549

    # Test plot axis labels
    assert shear_avg_power_law.plot.axes[0].get_xlabel() == 'Wind Speed [m/s]'
    assert shear_avg_power_law.plot.axes[0].get_ylabel() == 'Height AGL [m]'
    assert shear_avg_log_law.plot.axes[0].get_xlabel() == 'Wind Speed [m/s]'
    assert shear_avg_log_law.plot.axes[0].get_ylabel() == 'Height AGL [m]'

    # Test apply
    shear_avg_power_law.apply(DATA['Spd80mN'], 40, 60)
    shear_avg_log_law.apply(DATA['Spd80mN'], 40, 60)

    assert True
    # Test specific values
    wspds = [7.74, 8.2, 8.57]
    heights = [60, 80, 100]
    specific_test = bw.Shear.Average(wspds, heights)
    assert round(specific_test.alpha, 9) == 0.199474297

    wspds = [8, 8.365116]
    heights = [80, 100]
    specific_test = bw.Shear.Average(wspds, heights)
    assert round(specific_test.alpha, 1) == 0.2
    specific_test_log = bw.Shear.Average(wspds, heights, calc_method='log_law')
    assert round(specific_test_log.roughness, 9) == 0.602156994

    wspds = [8, np.nan]
    heights = [80, 100]
    with pytest.raises(ValueError) as except_info:
        bw.Shear.Average(wspds, heights)
    assert str(except_info.value) == "There is no valid data within the dataset provided to calculate the shear."

    wspds = [8, 2]
    heights = [80, 100]
    with pytest.raises(ValueError) as except_info:
        bw.Shear.Average(wspds, heights)
    assert str(except_info.value) == "There is no valid data above 3 m/s within the dataset provided to calculate the shear."


def test_by_sector():
    # Specify columns in data which contain the anemometer measurements from which to calculate shear
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    # Specify the heights of these anemometers
    heights = [80, 60, 40]
    # Specify directions
    directions = DATA['Dir78mS']
    # custom bins
    custom_bins = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360]

    # Test initialisation
    shear_by_sector_power_law = bw.Shear.BySector(anemometers, heights, directions)
    shear_by_sector_log_law = bw.Shear.BySector(anemometers, heights, directions, calc_method='log_law')
    shear_by_sector_custom_bins = bw.Shear.BySector(anemometers, heights, directions,
                                                    direction_bin_array=custom_bins)
    # test attributes
    shear_by_sector_power_law.plot
    assert round(shear_by_sector_power_law.alpha.mean(), 4) == 0.1235
    shear_by_sector_custom_bins.plot
    assert round(shear_by_sector_custom_bins.alpha.mean(), 4) == 0.1265
    assert shear_by_sector_power_law.alpha.to_dict() == pytest.approx({
        '345.0-15.0': 0.11937, '15.0-45.0': 0.145463, '45.0-75.0': 0.096945, '75.0-105.0': 0.044056,
        '105.0-135.0': 0.054538, '135.0-165.0': 0.116558, '165.0-195.0': 0.354113, '195.0-225.0': 0.213977,
        '225.0-255.0': 0.096221, '255.0-285.0': 0.054575, '285.0-315.0': 0.077513, '315.0-345.0': 0.10868}, abs=1e-6)
    assert shear_by_sector_power_law.alpha_count.to_list() == [
        1874, 3456, 2494, 3415, 3501, 1978, 8667, 13311, 8554, 10077, 7511, 1697]
    assert shear_by_sector_log_law.roughness.to_list() == pytest.approx(
        [0.013213, 0.058274, 0.001885, 0.0, 1e-06, 0.010458, 3.696403, 0.53858, 0.001695, 1e-06, 0.000143, 0.005848],
        abs=1e-6)
    assert shear_by_sector_custom_bins.alpha.to_list() == pytest.approx([
        0.147848, 0.122666, 0.071071, 0.032401, 0.073788, 0.291367, 0.286366, 0.164111, 0.061095, 0.059813, 0.101548,
        0.105536], abs=1e-6)
    period = slice('2017-06-15 12:00', '2017-06-15 12:40')
    assert shear_by_sector_power_law.apply(DATA['Spd80mN'][period], directions[period], 40,
                                           60).to_list() == pytest.approx([8.09578, 9.81557, 9.7012, 8.38067, 8.81738],
                                                                          abs=1e-5)

    # Test apply
    shear_by_sector_power_law.apply(DATA['Spd80mN'], directions, 40, 60)
    shear_by_sector_log_law.apply(DATA['Spd80mN'], directions, 40, 60)
    shear_by_sector_custom_bins.apply(DATA['Spd80mN'], directions, 40, 60)

    data_test = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN', 'Dir78mS']].copy()
    data_test.loc[(data_test.Dir78mS >= 15) & (data_test.Dir78mS <= 45), "Spd80mN"] = 2
    anemometers = data_test[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    shear_by_sector_power_law = bw.Shear.BySector(anemometers, heights, directions)
    assert pd.isna(shear_by_sector_power_law.alpha.at["15.0-45.0"])#

    data_test = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN', 'Dir78mS']].copy()
    data_test.loc[(data_test.Dir78mS >= 45) & (data_test.Dir78mS <= 75), "Spd80mN"] = np.nan
    anemometers = data_test[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    shear_by_sector_power_law = bw.Shear.BySector(anemometers, heights, directions)
    assert pd.isna(shear_by_sector_power_law.alpha.at["45.0-75.0"])

    assert True


def test_time_of_day():
    # Specify columns in data which contain the anemometer measurements from which to calculate shear
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    # Specify the heights of these anemometers
    heights = [80, 60, 40]

    # Test initialisation
    shear_by_tod_power_law1 = bw.Shear.TimeOfDay(anemometers, heights)
    assert shear_by_tod_power_law1.alpha['Jan'].round(6).to_list()[0:5] == [
        0.203745, 0.184187, 0.165501, 0.187611, 0.191284]
    shear_by_tod_power_law2 = bw.Shear.TimeOfDay(anemometers, heights, by_month=False)
    assert shear_by_tod_power_law2.alpha['12 Month Average'].round(6).to_list()[0:5] == [
        0.177502, 0.177530, 0.179454, 0.176763, 0.175528]
    shear_by_tod_power_law3 = bw.Shear.TimeOfDay(anemometers, heights, segment_start_time=8)
    assert shear_by_tod_power_law3.alpha['Jan'].round(6).to_list()[5:10] == [
        0.181648, 0.185978, 0.198043, 0.18695, 0.171201]
    shear_by_tod_log_law1 = bw.Shear.TimeOfDay(anemometers, heights, calc_method='log_law')
    assert shear_by_tod_log_law1.roughness['Jan'].round(6).to_list()[0:5] == [
        0.434260, 0.256827, 0.139850, 0.283929, 0.314679]
    shear_by_tod_log_law2 = bw.Shear.TimeOfDay(anemometers, heights, by_month=False, calc_method='log_law')
    assert shear_by_tod_log_law2.roughness['12_month_average'].round(6).to_list()[0:5] == [
        0.236910, 0.244433, 0.267135, 0.248233, 0.242695]
    shear_by_tod_log_law3 = bw.Shear.TimeOfDay(anemometers, heights, by_month=False,
                                               calc_method='log_law', segments_per_day=12)
    assert shear_by_tod_log_law3.roughness['12_month_average'].round(6).to_list()[5:10] == [
        0.036186, 0.023027, 0.023544, 0.065522, 0.140514]
    shear_by_tod_power_law4 = bw.Shear.TimeOfDay(anemometers['2016-05-01':], heights)
    assert shear_by_tod_power_law4.alpha['Jan'].round(6).to_list()[0:5] == [
        0.219158, 0.183266, 0.159368, 0.159639, 0.170001]
    assert shear_by_tod_power_law4.alpha['May'].round(6).to_list()[0:5] == \
        shear_by_tod_power_law1.alpha['May'].round(6).to_list()[0:5]
    shear_by_tod_log_law4 = bw.Shear.TimeOfDay(anemometers['2016-05-01':], heights, calc_method='log_law')
    assert shear_by_tod_log_law4.roughness['Jan'].round(6).to_list()[0:5] == [
        0.613791, 0.252135, 0.111832, 0.111367, 0.162696]
    assert shear_by_tod_log_law4.roughness['Jun'].round(6).to_list()[0:5] == \
        shear_by_tod_log_law1.roughness['Jun'].round(6).to_list()[0:5]
    shear_by_tod_log_law5 = bw.Shear.TimeOfDay(anemometers[anemometers.index.month != 5], heights, calc_method='log_law')
    assert 'May' not in shear_by_tod_log_law5.roughness.columns
    

    # Test attributes
    assert round(shear_by_tod_power_law2.alpha.mean().iloc[0], 4) == 0.1473
    assert round(shear_by_tod_log_law2.roughness.mean().iloc[0], 4) == 0.1450

    # Test apply
    assert (round(DATA['Spd80mN']['2017-11-23 10:10:00':'2017-11-23 10:40:00'] * (
            60 / 40) ** 0.141777, 5) == round(shear_by_tod_power_law1.apply(DATA['Spd80mN'][
                                    '2017-11-23 10:10:00':'2017-11-23 10:40:00'], 40, 60), 5)).all()
    assert (round(DATA['Spd80mN']['2017-11-23 10:10:00':'2017-11-23 10:40:00'] * (
            60/40) ** 0.126957, 5) == round(shear_by_tod_power_law2.apply(DATA['Spd80mN'][
                                    '2017-11-23 10:10:00':'2017-11-23 10:40:00'], 40, 60), 5)).all()
    assert (round(DATA['Spd80mN']['2017-11-23 10:10:00':'2017-11-23 10:40:00'] * (
            60 / 40) ** 0.141777, 5) == round(shear_by_tod_power_law1.apply(DATA['Spd80mN'][
                                    '2017-11-23 10:10:00':'2017-11-23 10:40:00'], 40, 60), 5)).all()
    assert  list(round(shear_by_tod_log_law1.apply(DATA['Spd80mN']['2017-11-23 10:10:00':'2017-11-23 10:40:00'],
                                                   40, 60), 5)) == [11.11452, 9.95853, 9.69339, 8.40695]
    assert list(round(shear_by_tod_log_law2.apply(DATA['Spd80mN']['2017-11-23 10:10:00':'2017-11-23 10:40:00'],
                                                  40, 60), 5)) == [11.16479, 10.00356, 9.73723, 8.44497]
    assert (round(DATA['Spd80mN']['2016-05-10 10:10:00':'2016-05-10 10:40:00'] * (
            60 / 40) ** 0.096166, 5) == round(shear_by_tod_power_law4.apply(DATA['Spd80mN'][
                                    '2016-05-10 10:10:00':'2016-05-10 10:40:00'], 40, 60), 5)).all()
    assert (round(DATA['Spd80mN']['2017-01-23 01:10:00':'2017-01-23 01:40:00'] * (
            60 / 40) ** 0.183266, 5) == round(shear_by_tod_power_law4.apply(DATA['Spd80mN'][
                                    '2017-01-23 01:10:00':'2017-01-23 01:40:00'], 40, 60), 5)).all()
    
    # Test plot
    shear_plot4 = shear_by_tod_log_law4.plot
    legend = shear_plot4.get_axes()[0].get_legend()
    assert legend.get_lines()[0].get_color() == bw.analyse.plot._colormap_to_colorscale(
        bw.analyse.plot.COLOR_PALETTE.color_map_cyclical, 13)[0]
    assert legend.get_lines()[11].get_color() == bw.analyse.plot._colormap_to_colorscale(
        bw.analyse.plot.COLOR_PALETTE.color_map_cyclical, 13)[11]
    shear_plot5 = shear_by_tod_log_law5.plot
    legend = shear_plot5.get_axes()[0].get_legend()
    assert legend.get_lines()[0].get_color() == bw.analyse.plot._colormap_to_colorscale(
        bw.analyse.plot.COLOR_PALETTE.color_map_cyclical, 13)[0]
    assert legend.get_lines()[10].get_color() == bw.analyse.plot._colormap_to_colorscale(
        bw.analyse.plot.COLOR_PALETTE.color_map_cyclical, 13)[11]
    

    # Test errors
    with pytest.raises(ValueError) as except_info:
        bw.Shear.TimeOfDay(anemometers, heights, segments_per_day=23)
    assert str(except_info.value) == "'segments_per_day' must be a divisor of 24."
    with pytest.raises(ValueError) as except_info:
        bw.Shear.TimeOfDay(anemometers, heights, segment_start_time=24)
    assert str(except_info.value) == "'segment_start_time' must be an integer between 0 and 23 (inclusive)."
    with pytest.raises(ValueError) as except_info:
        bw.Shear.TimeOfDay(anemometers, heights, by_month=False, plot_type='12x24')
    assert str(except_info.value) == "12x24 plot is only possible when 'by_month=True'."

    data_test = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN', 'Dir78mS']].copy()
    data_test.loc[data_test.index.hour == 2, "Spd80mN"] = 2
    anemometers = data_test[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    shear_by_time_power_law = bw.Shear.TimeOfDay(anemometers, heights)
    assert shear_by_time_power_law.alpha.iloc[2].isna().all()

    data_test = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN', 'Dir78mS']].copy()
    data_test.loc[data_test.index.hour == 5, "Spd80mN"] = np.nan
    anemometers = data_test[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    shear_by_time_power_law = bw.Shear.TimeOfDay(anemometers, heights)
    assert shear_by_time_power_law.alpha.iloc[5].isna().all()


def test_time_of_day_apply():
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    heights = [80, 60, 40]
    # one timestamp for each month, at a different hour each time
    timestamps = pd.to_datetime(['2016-01-10 01:00', '2016-02-01 03:00', '2016-03-01 05:00', '2016-04-01 07:00',
                                 '2016-05-01 09:00', '2016-06-01 11:00', '2016-07-01 13:00', '2016-08-01 15:00',
                                 '2016-09-01 17:00', '2016-10-01 19:00', '2016-11-01 21:00', '2016-12-01 23:00'])
    cases = [
        ({}, 40, 80, 7.470713,
         [5.255952, 11.854113, 11.554538, 13.060339, 11.888655, 6.860667, 6.905871, 4.522068, 15.488296, 7.620377,
          7.488793, 5.23901]),
        ({'calc_method': 'log_law'}, 40, 80, 7.475318,
         [5.261172, 11.863411, 11.565096, 13.064503, 11.893347, 6.863552, 6.906965, 4.522997, 15.50949, 7.624915,
          7.493248, 5.242754]),
        ({'by_month': False}, 40, 100, 7.725035,
         [5.443171, 12.522484, 11.929505, 13.886765, 12.533407, 7.158539, 7.215577, 4.690742, 15.374625, 7.838723,
          7.694895, 5.354785]),
        ({'segments_per_day': 2, 'segment_start_time': 7}, 40, 80, 7.469702,
         [5.258712, 11.801394, 11.53134, 12.526182, 11.726311, 6.879178, 6.964924, 4.590044, 15.477017, 7.608653,
          7.48853, 5.183642]),
        ({'calc_method': 'log_law', 'segments_per_day': 6, 'segment_start_time': 3}, 40, 80, 7.474933,
         [5.262591, 11.906175, 11.579636, 12.746705, 12.006999, 6.836182, 6.926862, 4.590298, 15.389964, 7.606758,
          7.503646, 5.206709]),
    ]
    for kwargs, height, shear_to, expected_mean, expected_values in cases:
        shear_by_tod = bw.Shear.TimeOfDay(anemometers, heights, **kwargs)
        scaled = shear_by_tod.apply(DATA['Spd40mN'], height, shear_to)
        assert scaled.name == 'Spd40mN_scaled_to_' + str(shear_to) + 'm'
        assert scaled.index.equals(DATA.index)
        assert scaled.isna().sum() == DATA['Spd40mN'].isna().sum() == 449
        assert scaled.mean() == pytest.approx(expected_mean, abs=1e-6)
        np.testing.assert_allclose(scaled[timestamps], expected_values, rtol=0, atol=1e-6)

    # input out of time order gives the same result, sorted by time
    shear_by_tod = bw.Shear.TimeOfDay(anemometers, heights)
    scaled = shear_by_tod.apply(DATA['Spd40mN'], 40, 80)
    scaled_shuffled = shear_by_tod.apply(DATA['Spd40mN'].sample(frac=1, random_state=0), 40, 80)
    pd.testing.assert_series_equal(scaled_shuffled, scaled)

    # error if the object has no shear for a month in the input time series
    shear_by_tod = bw.Shear.TimeOfDay(anemometers[anemometers.index.month != 5], heights)
    with pytest.raises(ValueError) as except_info:
        shear_by_tod.apply(DATA['Spd40mN'], 40, 80)
    assert str(except_info.value) == ("The shear by TimeOfDay object doesn't have shear values for May. The shear "
                                      "cannot be applied to the input time series for this month.")


def test_calc_linear_fit():
    rng = np.random.default_rng(0)
    for heights in [[80, 40], [80, 60, 40], [40, 60, 80, 100, 120], [80, 80, 60, 40]]:
        log_heights = np.log(heights)
        log_wspds = np.log(rng.uniform(3, 20, size=(50, len(heights))))
        slope, intercept = bw.Shear._calc_linear_fit(log_heights, log_wspds)
        expected_slope, expected_intercept = np.polyfit(log_heights, log_wspds.T, deg=1)
        np.testing.assert_allclose(slope, expected_slope, rtol=0, atol=1e-12)
        np.testing.assert_allclose(intercept, expected_intercept, rtol=0, atol=1e-12)

    # fit only the values selected by the mask in each row
    heights = [40, 60, 80, 100, 120]
    log_heights = np.log(heights)
    log_wspds = np.log(rng.uniform(3, 20, size=(200, len(heights))))
    mask = rng.random(size=log_wspds.shape) > 0.4
    mask[:, :2] = [True, True]
    log_wspds[~mask] = np.nan
    slope, intercept = bw.Shear._calc_linear_fit(log_heights, log_wspds, mask=mask)
    for i in range(len(log_wspds)):
        expected_slope, expected_intercept = np.polyfit(log_heights[mask[i]], log_wspds[i, mask[i]], deg=1)
        assert slope[i] == pytest.approx(expected_slope, abs=1e-12)
        assert intercept[i] == pytest.approx(expected_intercept, abs=1e-12)
    # a full mask gives the same result as no mask
    full_slope, full_intercept = bw.Shear._calc_linear_fit(log_heights, log_wspds[mask.all(axis=1)])
    np.testing.assert_allclose(slope[mask.all(axis=1)], full_slope, rtol=0, atol=1e-12)
    np.testing.assert_allclose(intercept[mask.all(axis=1)], full_intercept, rtol=0, atol=1e-12)
    # a row with fewer than two different heights can't be fitted
    slope, intercept = bw.Shear._calc_linear_fit(np.log([80, 80, 60]), np.log([[8.0, 8.1, 7.5], [8.0, np.nan, 7.5]]),
                                                 mask=np.array([[True, True, False], [True, False, False]]))
    assert np.isnan(slope).all() and np.isnan(intercept).all()


def assert_height_combinations(shear, valid, heights, values):
    """
    Check TimeSeries.height_combinations against a count of each combination of valid heights.

    valid is a boolean array with one row per timestamp shear was calculated for and one column per different height,
    in the order of heights, and values are the alpha or roughness coefficients for the same timestamps.
    """
    table = shear.height_combinations
    assert shear.info['output data']['height_combinations'] is table
    stat = 'mean_alpha' if shear.calc_method == 'power_law' else 'median_roughness'
    order = np.argsort(heights)
    height_cols = [f'{heights[i]} m' for i in order]
    valid = valid[:, order]
    assert list(table.columns) == height_cols + ['count', 'percent', stat]
    assert table['count'].is_monotonic_decreasing
    assert table['count'].sum() == len(valid)
    assert len(table) == len(np.unique(valid, axis=0))
    for _, row in table.iterrows():
        rows = (valid == row[height_cols].values.astype(bool)).all(axis=1)
        assert row['count'] == rows.sum()
        assert row['percent'] == round(100 * rows.sum() / len(valid), 1)
        expected = values[rows].mean() if stat == 'mean_alpha' else np.median(values[rows])
        np.testing.assert_allclose(row[stat], expected, rtol=1e-12)


def test_time_series_maximise_data():
    heights = [80, 60, 40]
    # NaN in one height and below min_speed in another, so some timestamps only have two valid heights
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']].copy()
    anemometers.iloc[::5, 0] = np.nan
    anemometers.iloc[1::7, 1] = 2.0
    anemometers.iloc[2::11, 2] = np.nan
    valid = (anemometers > 3).values
    two_valid = valid.sum(axis=1) == 2
    # positions of the two valid heights in each row with exactly two
    first, second = np.argsort(~valid[two_valid], axis=1, kind='stable')[:, :2].T
    speeds = anemometers.values[two_valid]
    rows = np.arange(len(speeds))
    u1, u2 = speeds[rows, first], speeds[rows, second]
    z1, z2 = np.array(heights)[first], np.array(heights)[second]

    for calc_method in ['power_law', 'log_law']:
        all_heights = bw.Shear.TimeSeries(anemometers, heights, calc_method=calc_method)
        maximised = bw.Shear.TimeSeries(anemometers, heights, calc_method=calc_method, maximise_data=True)
        name = 'alpha' if calc_method == 'power_law' else 'roughness'
        shear_all, shear_max = getattr(all_heights, name), getattr(maximised, name)

        assert shear_max.index.equals(anemometers.index)
        assert all_heights.info['input data']['maximise_data'] is False
        assert maximised.info['input data']['maximise_data'] is True
        assert all_heights.info['output data']['concurrent_period'] == 0.941
        assert maximised.info['output data']['concurrent_period'] == 1.455
        assert shear_all.notna().sum() == 49513
        assert shear_max.notna().sum() == 76552 == (valid.sum(axis=1) >= 2).sum()
        # timestamps with all heights valid are unchanged, timestamps with fewer than two are NaN
        complete = valid.all(axis=1)
        np.testing.assert_allclose(shear_max[complete].values, shear_all[complete].values, rtol=0, atol=1e-12)
        assert shear_max[valid.sum(axis=1) < 2].isna().all()
        # with maximise_data=False only the combination of all heights is used
        assert len(all_heights.height_combinations) == 1
        assert all_heights.height_combinations['percent'].iloc[0] == 100
        assert_height_combinations(all_heights, valid[complete], heights, shear_all[complete].values)
        used = valid.sum(axis=1) >= 2
        assert_height_combinations(maximised, valid[used], heights, shear_max[used].values)
        assert len(maximised.height_combinations) == 4

        # timestamps with two valid heights use only those two
        if calc_method == 'power_law':
            expected = np.log(u1 / u2) / np.log(z1 / z2)
            np.testing.assert_allclose(shear_max[two_valid].values, expected, rtol=0, atol=1e-12)
        else:
            slope = (u1 - u2) / np.log(z1 / z2)
            intercept = u1 - slope * np.log(z1)
            expected = np.exp(-intercept / slope)
            np.testing.assert_allclose(shear_max[two_valid].values, expected, rtol=1e-8, equal_nan=True)


def _get_plot_line(fig, label_start):
    return [line for line in fig.axes[0].get_lines() if line.get_label().startswith(label_start)][0]


def test_time_series_plot_maximise_data():
    heights = [80, 60, 40]
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']].copy()
    anemometers.iloc[::5, 0] = np.nan
    anemometers.iloc[1::7, 1] = 2.0
    valid = anemometers[anemometers > 3]
    complete_means = valid.dropna().mean().values

    for maximise_data in [False, True]:
        shear_ts = bw.Shear.TimeSeries(anemometers, heights, maximise_data=maximise_data)
        # the profile of the mean wind speeds only uses timestamps where every height is valid, so the means are
        # concurrent
        expected_alpha = bw.Shear._calc_power_law(complete_means, heights)
        mean_line = _get_plot_line(shear_ts.plot, 'Profile of mean wind speeds')
        assert mean_line.get_label() == 'Profile of mean wind speeds (\u03b1 = {:.3f})'.format(expected_alpha)
        plot_heights = mean_line.get_ydata()
        np.testing.assert_allclose(mean_line.get_xdata(), (plot_heights / 80) ** expected_alpha)

    # with no timestamp where every height is valid, no mean profile is drawn
    anemometers.iloc[:, 0] = np.nan
    for calc_method in ['power_law', 'log_law']:
        shear_ts = bw.Shear.TimeSeries(anemometers, heights, calc_method=calc_method, maximise_data=True)
        labels = [line.get_label() for line in shear_ts.plot.axes[0].get_lines()]
        assert not any(label.startswith('Profile of mean wind speeds') for label in labels)


def test_time_series_plots():
    heights = [80, 60, 40]
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    shear_ts = bw.Shear.TimeSeries(anemometers, heights, max_plot_height=120, wtg_spec_inner_range=(0, 0.3))
    alpha = shear_ts.alpha.dropna()

    # profile plot normalised to the top height, with the median at the median alpha
    ax = shear_ts.plot.axes[0]
    assert ax.get_xlabel() == 'Wind Speed normalised to 80 m [-]'
    assert ax.get_ylabel() == 'Height AGL [m]'
    median_line = _get_plot_line(shear_ts.plot, 'Median of timestamp profiles')
    assert median_line.get_label() == 'Median of timestamp profiles (\u03b1 = {:.3f})'.format(alpha.median())
    plot_heights = median_line.get_ydata()
    assert plot_heights.max() == 120
    np.testing.assert_allclose(median_line.get_xdata(), (plot_heights / 80) ** alpha.median(), rtol=1e-4)
    assert median_line.get_xdata()[plot_heights == 80] == pytest.approx(1)
    # grey lines of up to 1000 individual timestamps
    assert len(ax.collections[0].get_segments()) == 1000
    # measured wind speeds of the timestamp with the median alpha, normalised by its fitted wind speed at 80 m
    median_timestamp = (alpha - alpha.median()).abs().idxmin()
    measured = anemometers.loc[median_timestamp].values
    slope, intercept = np.polyfit(np.log(heights), np.log(measured), deg=1)
    np.testing.assert_allclose(ax.collections[-1].get_offsets()[:, 0],
                               measured / np.exp(slope * np.log(80) + intercept))
    assert ax.collections[-1].get_label() == 'Measured at median shear timestamp ({})'.format(
        median_timestamp.strftime('%Y-%m-%d %H:%M'))

    # distribution plot in % of all timestamps, inner range in a darker colour
    # bins start at multiples of 0.05, with bars shaded darker within the inner range
    def _dist_bars(fig):
        bars = fig.axes[0].patches
        dark = bw.analyse.plot.COLOR_PALETTE.primary_35
        is_dark = np.array([mpl_colors.same_color(bar.get_facecolor(), dark) for bar in bars])
        starts = np.array([bar.get_x() for bar in bars])
        ends = np.array([bar.get_x() + bar.get_width() for bar in bars])
        heights = np.array([bar.get_height() for bar in bars])
        order = np.argsort(starts)
        return starts[order], ends[order], heights[order], is_dark[order]

    starts, ends, bar_heights, is_dark = _dist_bars(shear_ts.plot_dist)
    bar_centres = (starts + ends) / 2
    # the inner range limits are on bin edges, so no bar is split
    np.testing.assert_allclose(np.diff(bar_centres), 0.05)
    np.testing.assert_allclose(ends - starts, 0.04)
    in_bin = (alpha >= 0) & (alpha < 0.05)
    assert bar_heights[np.isclose(bar_centres, 0.025)][0] == pytest.approx(in_bin.mean() * 100)
    assert bar_heights.sum() == pytest.approx(100, abs=0.2)
    np.testing.assert_array_equal(is_dark, (bar_centres > 0) & (bar_centres < 0.3))
    within = alpha.between(0, 0.3).mean() * 100
    assert bar_heights[is_dark].sum() == pytest.approx(within, abs=0.01)
    assert [text.get_text() for text in shear_ts.plot_dist.axes[0].get_legend().get_texts()] == [
        'Within WTG specification inner range ({:.1f}%)'.format(within),
        'Outside WTG specification inner range ({:.1f}%)'.format(100 - within)]
    # limits inside a bin split the bar at the limit into two bars, each with the frequency of the values on its side
    split_fig = bw.analyse.plot.plot_shear_time_series_dist(alpha, wtg_spec_inner_range=(0.12, 0.28))
    starts, ends, bar_heights, is_dark = _dist_bars(split_fig)
    lower_parts = (starts >= 0.1) & (ends <= 0.15)
    np.testing.assert_allclose(starts[lower_parts], [0.105, 0.12])
    np.testing.assert_allclose(ends[lower_parts], [0.12, 0.145])
    np.testing.assert_array_equal(is_dark[lower_parts], [False, True])
    np.testing.assert_allclose(bar_heights[lower_parts], [((alpha >= 0.1) & (alpha < 0.12)).mean() * 100,
                                                          ((alpha >= 0.12) & (alpha < 0.15)).mean() * 100])
    upper_parts = (starts >= 0.25) & (ends <= 0.3)
    np.testing.assert_allclose(starts[upper_parts], [0.255, 0.28])
    np.testing.assert_array_equal(is_dark[upper_parts], [True, False])
    assert bar_heights[is_dark].sum() == pytest.approx(alpha.between(0.12, 0.28).mean() * 100, abs=0.01)
    assert split_fig.axes[0].get_legend().get_texts()[0].get_text() == \
        'Within WTG specification inner range ({:.1f}%)'.format(alpha.between(0.12, 0.28).mean() * 100)

    # reference height and log law
    shear_ts_log = bw.Shear.TimeSeries(anemometers, heights, calc_method='log_law', plot_reference_height=60)
    median_line = _get_plot_line(shear_ts_log.plot, 'Median of timestamp profiles')
    assert median_line.get_xdata()[median_line.get_ydata() == 60] == pytest.approx(1)
    assert shear_ts_log.plot_dist.axes[0].get_xlabel() == 'Roughness coefficient z0 [m]'
    # plots work with maximise_data where the heights are never all valid at the same time
    no_overlap = anemometers.iloc[:1000].copy()
    no_overlap.iloc[::2, 0] = np.nan
    no_overlap.iloc[1::2, 2] = np.nan
    for calc_method in ['power_law', 'log_law']:
        shear_ts_max = bw.Shear.TimeSeries(no_overlap, heights, calc_method=calc_method, maximise_data=True)
        assert shear_ts_max.plot is not None and shear_ts_max.plot_dist is not None
        assert np.isnan(shear_ts_max.plot.axes[0].collections[-1].get_offsets().filled(np.nan)[:, 0]).sum() == 1

    with pytest.raises(ValueError) as except_info:
        bw.Shear.TimeSeries(anemometers[:100], heights, calc_method='log')
    assert str(except_info.value) == "Please enter a valid calculation method, either 'power_law' or 'log_law'."


def test_time_series_maximise_data_validation():
    heights = [80, 60, 40]
    # heights never all valid at the same timestamp
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']].iloc[:100].copy()
    anemometers.iloc[::2, 0] = np.nan
    anemometers.iloc[1::2, 2] = np.nan
    with pytest.raises(ValueError) as except_info:
        bw.Shear.TimeSeries(anemometers, heights)
    assert str(except_info.value) == "There is no valid data above 3 m/s within the dataset provided to calculate the shear."

    # a whole height NaN is only allowed with maximise_data
    with pytest.raises(ValueError) as except_info:
        bw.Shear.TimeSeries(anemometers.assign(Spd40mN=np.nan), heights)
    assert str(except_info.value) == "There is no valid data within the dataset provided to calculate the shear."

    # maximise_data still needs two valid heights at some timestamp
    one_height = anemometers.assign(Spd60mN=np.nan, Spd40mN=np.nan)
    with pytest.raises(ValueError) as except_info:
        bw.Shear._valid_wsp_data_error_msg(one_height, 3, maximise_data=True, heights=heights)
    assert str(except_info.value) == "There is no valid data within the dataset provided to calculate the shear."
    below_min_speed = anemometers.assign(Spd60mN=2.0)
    with pytest.raises(ValueError) as except_info:
        bw.Shear._valid_wsp_data_error_msg(below_min_speed, 3, maximise_data=True, heights=heights)
    assert str(except_info.value) == "There is no valid data above 3 m/s within the dataset provided to calculate the shear."
    bw.Shear._valid_wsp_data_error_msg(anemometers, 3, maximise_data=True, heights=heights)
    bw.Shear._valid_wsp_data_error_msg(anemometers.assign(Spd40mN=np.nan), 3, maximise_data=True, heights=heights)

    # two sensors at the same height only count as one height
    same_height = DATA[['Spd80mN', 'Spd80mS', 'Spd60mN']].iloc[:100].assign(Spd60mN=np.nan)
    with pytest.raises(ValueError) as except_info:
        bw.Shear.TimeSeries(same_height, [80, 80, 60], maximise_data=True, plot=False)
    assert str(except_info.value) == "There is no valid data within the dataset provided to calculate the shear."


def test_time_series_maximise_data_no_overlap():
    heights = [80, 60, 40]
    # heights never all valid at the same timestamp
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']].iloc[:1000].copy()
    anemometers.iloc[::2, 0] = np.nan
    anemometers.iloc[1::2, 2] = np.nan
    valid = (anemometers > 3).values
    two_valid = valid.sum(axis=1) == 2
    first, second = np.argsort(~valid[two_valid], axis=1, kind='stable')[:, :2].T
    speeds = anemometers.values[two_valid]
    rows = np.arange(len(speeds))
    u1, u2 = speeds[rows, first], speeds[rows, second]
    z1, z2 = np.array(heights)[first], np.array(heights)[second]

    for calc_method in ['power_law', 'log_law']:
        shear = bw.Shear.TimeSeries(anemometers, heights, calc_method=calc_method, maximise_data=True, plot=False)
        values = shear.alpha if calc_method == 'power_law' else shear.roughness
        assert shear.plot is None and shear.plot_dist is None
        assert values.notna().sum() == two_valid.sum() > 0
        assert values[~two_valid].isna().all()
        assert shear.info['input data']['maximise_data'] is True
        assert_height_combinations(shear, valid[two_valid], heights, values[two_valid].values)
        assert shear.height_combinations[['40 m', '60 m', '80 m']].sum(axis=1).eq(2).all()
        if calc_method == 'power_law':
            expected = np.log(u1 / u2) / np.log(z1 / z2)
            np.testing.assert_allclose(values[two_valid].values, expected, rtol=0, atol=1e-12)
        else:
            slope = (u1 - u2) / np.log(z1 / z2)
            expected = np.exp(-(u1 - slope * np.log(z1)) / slope)
            np.testing.assert_allclose(values[two_valid].values, expected, rtol=1e-8, equal_nan=True)

    # a whole height NaN, so shear uses the other two heights
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']].iloc[:1000].assign(Spd40mN=np.nan)
    valid = (anemometers > 3).values
    used = valid[:, 0] & valid[:, 1]
    u1, u2 = anemometers.values[used, 0], anemometers.values[used, 1]
    for calc_method in ['power_law', 'log_law']:
        shear = bw.Shear.TimeSeries(anemometers, heights, calc_method=calc_method, maximise_data=True, plot=False)
        values = shear.alpha if calc_method == 'power_law' else shear.roughness
        assert values.notna().sum() == used.sum() > 0
        assert values[~used].isna().all()
        assert_height_combinations(shear, valid[used], heights, values[used].values)
        assert shear.height_combinations[['40 m', '60 m', '80 m']].values.tolist() == [[False, True, True]]
        if calc_method == 'power_law':
            expected = np.log(u1 / u2) / np.log(80 / 60)
            np.testing.assert_allclose(values[used].values, expected, rtol=0, atol=1e-12)
        else:
            slope = (u1 - u2) / np.log(80 / 60)
            expected = np.exp(-(u1 - slope * np.log(80)) / slope)
            np.testing.assert_allclose(values[used].values, expected, rtol=1e-8, equal_nan=True)


def test_time_series_maximise_data_same_height():
    # two sensors at 80 m and one at 60 m
    heights = [80, 80, 60]
    anemometers = DATA[['Spd80mN', 'Spd80mS', 'Spd60mN']].iloc[:1000].copy()
    anemometers.iloc[::3, 2] = np.nan
    valid = (anemometers > 3).values
    # needs a valid 80 m sensor and the 60 m sensor
    used = (valid[:, 0] | valid[:, 1]) & valid[:, 2]
    only_80m = valid[:, 0] & valid[:, 1] & ~valid[:, 2]
    assert only_80m.sum() > 0

    shear = bw.Shear.TimeSeries(anemometers, heights, maximise_data=True, plot=False)
    assert shear.alpha.notna().sum() == used.sum()
    assert shear.alpha[only_80m].isna().all()
    expected_cvg = bw.coverage(pd.Series(1, index=anemometers.index[used], name='count'), period='1YS').sum()
    assert shear.info['output data']['concurrent_period'] == float("{:.3f}".format(expected_cvg))
    # the two 80 m sensors are one height in the combinations
    by_height = np.column_stack([valid[used, 0] | valid[used, 1], valid[used, 2]])
    assert_height_combinations(shear, by_height, [80, 60], shear.alpha[used].values)
    assert len(shear.height_combinations) == 1


def test_time_series_full_data():
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    heights = [80, 60, 40]
    shear_by_ts_power_law = bw.Shear.TimeSeries(anemometers, heights)
    shear_by_ts_log_law = bw.Shear.TimeSeries(anemometers, heights, calc_method='log_law')

    # test against a np.polyfit fit of every valid timestamp
    valid = (anemometers > 3).all(axis=1)
    slope, intercept = np.polyfit(np.log(heights), anemometers[valid].values.T, deg=1)
    expected_roughness = bw.Shear._calc_roughness(slope=slope, intercept=intercept)
    expected_alpha = np.polyfit(np.log(heights), np.log(anemometers[valid].values.T), deg=1)[0]
    assert shear_by_ts_power_law.alpha.isna().to_list() == (~valid).to_list()
    np.testing.assert_allclose(shear_by_ts_power_law.alpha[valid], expected_alpha, rtol=0, atol=1e-12)
    realistic = expected_roughness < 10
    np.testing.assert_allclose(shear_by_ts_log_law.roughness[valid][realistic], expected_roughness[realistic],
                               rtol=1e-9, atol=1e-12)

    # test specific values
    assert shear_by_ts_power_law.alpha.count() == 79514
    assert shear_by_ts_power_law.alpha.mean() == pytest.approx(0.150953, abs=1e-6)
    assert shear_by_ts_log_law.roughness.median() == pytest.approx(0.118889, abs=1e-6)
    assert shear_by_ts_power_law.alpha['2017-06-15 12:00':'2017-06-15 12:40'].to_list() == pytest.approx([
        0.068212, 0.060139, 0.057766, 0.006736, 0.039497], abs=1e-6)
    assert shear_by_ts_log_law.roughness['2017-06-15 12:00':'2017-06-15 12:40'].to_list() == pytest.approx(
        [2.4e-05, 3e-06, 2e-06, 0.0, 0.0], abs=1e-6)
def test_time_series_apply():
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    heights = [80, 60, 40]
    wspd = DATA['Spd40mS']
    period = slice('2017-06-15 12:00', '2017-06-15 12:40')
    cases = [('power_law', 8.658303, 79514, [7.272863, 9.237136, 9.076239, 7.957066, 8.335099]),
             ('log_law', 8.680348, 79030, [7.272426, 9.236304, 9.076508, 7.956999, 8.334357])]
    for calc_method, expected_mean, expected_count, expected_values in cases:
        shear_by_ts = bw.Shear.TimeSeries(anemometers, heights, calc_method=calc_method)
        scaled = shear_by_ts.apply(wspd, 40, 80)

        # every timestamp of the input is returned, NaN where the wind speed can't be scaled
        assert scaled.index.equals(wspd.index)
        assert scaled.name == 'Spd40mS_scaled_to_80m'
        assert scaled.count() == expected_count
        shear_values = shear_by_ts.alpha if calc_method == 'power_law' else shear_by_ts.roughness
        assert scaled[shear_values.isna() | wspd.isna()].isna().all()
        assert scaled.mean() == pytest.approx(expected_mean, abs=1e-6)
        np.testing.assert_allclose(scaled[period], expected_values, rtol=0, atol=1e-6)

        # input out of time order gives the same result, sorted by time
        pd.testing.assert_series_equal(shear_by_ts.apply(wspd.sample(frac=1, random_state=0), 40, 80), scaled)

    # timestamps outside the period the shear was calculated for are NaN
    shear_by_ts = bw.Shear.TimeSeries(anemometers['2016-06-01':'2016-12-31'], heights)
    scaled = shear_by_ts.apply(wspd, 40, 80)
    assert scaled.index.equals(wspd.index)
    assert scaled[:'2016-05-31'].isna().all()
    assert scaled['2017-01-01':].isna().all()
    assert scaled['2016-06-01':'2016-12-31'].notna().any()


def test_time_series():
    # Specify columns in data which contain the anemometer measurements from which to calculate shear
    anemometers = DATA[['Spd80mN', 'Spd60mN', 'Spd40mN']]
    # Specify the heights of these anemometers
    heights = [80, 60, 40]
    anemometers = anemometers[:100]
    # Test initialisation
    shear_by_ts_power_law = bw.Shear.TimeSeries(anemometers, heights)
    shear_by_ts_log_law = bw.Shear.TimeSeries(anemometers, heights, calc_method='log_law')
    shear_by_ts_power_law_max = bw.Shear.TimeSeries(anemometers, heights, maximise_data=True)
    shear_by_ts_log_law_max = bw.Shear.TimeSeries(anemometers, heights, calc_method='log_law',
                                                  maximise_data=True)

    # Test attributes
    assert round(shear_by_ts_power_law.alpha.mean(), 4) == 0.1786
    # Changed to support equality for very large numbers
    assert abs(shear_by_ts_log_law.roughness.mean() / 4.306534305567819e+68 - 1) < 1e-6
    # maximise_data also uses timestamps where only two heights are valid
    assert shear_by_ts_power_law.alpha.count() == 90
    assert shear_by_ts_power_law_max.alpha.count() == 93
    assert shear_by_ts_power_law_max.alpha.mean() == pytest.approx(0.191743, abs=1e-6)
    assert shear_by_ts_log_law_max.roughness.count() == 93
    assert shear_by_ts_log_law_max.roughness.median() == pytest.approx(0.562503, abs=1e-6)

    # Test apply
    shear_by_ts_power_law.apply(DATA['Spd80mN'], 40, 60)
    shear_by_ts_log_law.apply(DATA['Spd80mN'], 40, 60)

    DATA.loc[DATA.index[0], 'Spd80mN'] = 2
    shear_ts = bw.Shear.TimeSeries(anemometers, heights)
    alpha = shear_ts.alpha
    assert pd.isna(alpha.iloc[0])

    DATA.loc[DATA.index[0], 'Spd80mN'] = np.nan
    shear_ts = bw.Shear.TimeSeries(anemometers, heights, calc_method='log_law')
    roughness = shear_ts.roughness
    assert pd.isna(roughness.iloc[0])
    assert True

    # Test plot switched off gives same results with no plot
    shear_ts_no_plot = bw.Shear.TimeSeries(anemometers, heights, calc_method='log_law', plot=False)
    assert shear_ts_no_plot.plot is None
    assert shear_ts.plot is not None
    pd.testing.assert_series_equal(shear_ts_no_plot.roughness, roughness)


def test_scale():
    # Specify columns in data which contain the anemometer measurements from which to calculate shear
    bw.Shear.scale(DATA['Spd40mN'], 40, 60, alpha=.2)
    bw.Shear.scale(DATA['Spd40mN'], 40, 60, calc_method='log_law', roughness=.03)
    assert True
