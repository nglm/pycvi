import numpy as np
from numpy.testing import assert_array_equal
import pytest
from aeon.clustering import TimeSeriesKMeans
from sklearn.cluster import (
    KMeans, DBSCAN, OPTICS, HDBSCAN, AffinityPropagation
)
from sklearn.preprocessing import StandardScaler
from typing import List

from ..dist import time_series_metric_with_sklearn
from ..datasets._mini import mini
from ..cluster import (
    sliding_window, prepare_data, _generate_clustering,
    cluster_noisy_datapoints, generate_all_clusterings,
    generate_uniform, compute_center, compute_centers
)


def test_generate_uniform():
    """
    Test type and shapes of the output for each zero_type.
    Test with both data shapes: (N, T, d) and (N, T * d).
    """
    N_zero = 36
    for multivariate in [True, False]:
        data, time = mini(multivariate=multivariate)
        (N, T, d) = data.shape
        # generate_uniform receives data in one of two shapes, depending
        # on ts_dist in prepare_data:
        # (N, T, d) when ts_dist=True, (N, T * d) when ts_dist=False
        # (time merged into the features)
        for X in [data, data.reshape(N, T * d)]:
            for zero_type in ["bounds", "pca", "variance"]:
                l_data0 = generate_uniform(X, zero_type=zero_type, N_zero=N_zero)
                assert type(l_data0) == list
                assert len(l_data0) == N_zero
                for data0 in l_data0:
                    assert type(data0) == np.ndarray
                    assert data0.shape == X.shape


def test_generate_uniform_same_shape_across_zero_types():
    """
    Test that all zero_types ("bounds", "pca" and "variance") give the
    same output shape, for both data shapes (N, T, d) and (N, T * d).
    """
    for multivariate in [True, False]:
        data, time = mini(multivariate=multivariate)
        (N, T, d) = data.shape
        for X in [data, data.reshape(N, T * d)]:
            shapes = {
                zero_type: generate_uniform(X, zero_type=zero_type)[0].shape
                for zero_type in ["bounds", "pca", "variance"]
            }
            assert shapes["bounds"] == shapes["pca"] == shapes["variance"]


def test_prepare_data():
    """
    Test shapes of the output

    Test with/without ts_dist/sliding window
    """
    for multivariate in [True, False]:
        data, time = mini(multivariate=multivariate)
        (N, T, d) = data.shape
        scaler = StandardScaler().fit(data.reshape(N*T, d))
        l_w = [1, T//2, T]

        # Using ts_dist and window
        # data_clus is a list of T (N, w_t, d) arrays
        ts_dist = True
        for w in l_w:
            window = sliding_window(T, w)
            data_clus = prepare_data(
                data,
                ts_dist=ts_dist, window=window, transformer=None,
                scaler=scaler,
            )

            exp_len = T
            exp_shape = [
                (N, window["length"][t], d)
                for t in range(T)
            ]
            assert (len(data_clus) == exp_len)
            for t in range(T):
                assert data_clus[t].shape == exp_shape[t]

        # Using ts_dist but not window
        # data_clus is a list of 1 (N, T, d) array
        data_clus = prepare_data(
            data,
            ts_dist=ts_dist, window=None, transformer=None,
            scaler=scaler,
        )
        assert len(data_clus) == 1
        assert data_clus[0].shape == (N, T, d)

        # Not using ts_dist but using window
        # data_clus is a list of T (N, w_t*d) arrays
        ts_dist = False
        for w in l_w:
            window = sliding_window(T, w)
            data_clus = prepare_data(
                data,
                ts_dist=ts_dist, window=window, transformer=None,
                scaler=None,
            )

            exp_len = T
            exp_shape = [
                (N, window["length"][t]*d)
                for t in range(T)
            ]
            assert (len(data_clus) == exp_len)
            for t in range(T):
                assert data_clus[t].shape == exp_shape[t]

        # Not using ts_dist nor window
        # data_clus is a list of 1 (N, T*d) array
        data_clus = prepare_data(
            data,
            ts_dist=ts_dist, window=None, transformer=None,
            scaler=None,
        )
        assert len(data_clus) == 1
        assert data_clus[0].shape == (N, T*d)

def test_sliding_window():
    # From examples drawn by hand
    windows = list(range(1,7))
    T = 7
    p_r =     [0, 1, 1, 2, 2, 3]
    p_l =     [0, 0, 1, 1, 2, 2]
    lengths = [
        [1, 1, 1, 1, 1, 1, 1], # 1
        [2, 2, 2, 2, 2, 2, 1], # 2
        [2, 3, 3, 3, 3, 3, 2], # 3
        [3, 4, 4, 4, 4, 3, 2], # 4
        [3, 4, 5, 5, 5, 4, 3], # 5
        [4, 5, 6, 6, 5, 4, 3], # 6
    ]
    midpoints = [
        [0, 0, 0, 0, 0, 0, 0], # 1
        [0, 0, 0, 0, 0, 0, 0], # 2
        [0, 1, 1, 1, 1, 1, 1], # 3
        [0, 1, 1, 1, 1, 1, 1], # 4
        [0, 1, 2, 2, 2, 2, 2], # 5
        [0, 1, 2, 2, 2, 2, 2], # 6
    ]
    origins = [
        [[0], [1], [2], [3], [4], [5], [6]], # 1
        [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6]], # 2
        [[0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6]], # 3
        [[0, 1, 2], [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6], [5, 6]], # 4
        [[0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6], [4, 5, 6]], # 5
        [[0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6], [3, 4, 5, 6], [4, 5, 6]], # 6
    ]
    for i, w in enumerate(windows):
        window = sliding_window(T, w)

        output = [window["padding_left"], window["padding_right"]]
        output_exp = [p_l[i], p_r[i]]

        output_np = [
            window["length"], window["midpoint_w"],
        ]
        output_np += window["origin"]
        output_np_exp = [lengths[i], midpoints[i]]
        output_np_exp += origins[i]

        for out, out_exp in zip(output, output_exp):
            assert out == out_exp , "out: " + str(out) + " expected " + str(out_exp)
        for out, out_exp in zip(output_np, output_np_exp):
            assert_array_equal(out, out_exp)

def test_cluster_noisy_datapoints():

    # Toy dataset
    data = np.array([
        [0, 0],
        [0, 2],
        [10, 0],
        [10, 2],
        [1, 0],
        [9, 0],
        [10, 1],
    ])
    labels = np.array([4, 4, 9, 9, -1, -1, -1])
    noisy = labels == -1

    time_series = np.repeat(data[:, np.newaxis, :], repeats=3, axis=1)

    # Test that all noisy datapoints are assigned to the closest non-noisy datapoint
    for X in (data, time_series):
        result = cluster_noisy_datapoints(X, labels.copy())

        assert result.shape == labels.shape
        assert not np.any(result == -1)
        assert_array_equal(result[~noisy], labels[~noisy])
        assert_array_equal(result[noisy], [4, 9, 9])

    # Test that when there is no noisy datapoint, nothing changes
    labels = np.array([4, 4, 9, 9, 2, 1, 0])
    for X in (data, time_series):
        result = cluster_noisy_datapoints(X, labels.copy())

        assert_array_equal(result, labels)
        assert not np.any(result == -1)


def test__generate_clustering():
    """
    Test shape and type of output of _generate_clustering

    Test with/without ts_dist/sliding window
    """
    model_kw = {
        "n_clusters": 2
    }
    k = 2
    model_TS = TimeSeriesKMeans
    model = KMeans
    for multivariate in [True, False]:
        data, time = mini(multivariate=multivariate)
        (N, T, d) = data.shape
        scaler = StandardScaler().fit(data.reshape(N*T, d))
        l_w = [1, T//2, T]

        # Using ts_dist and window
        # data_clus is a list of T (N, w_t, d) arrays
        ts_dist = True
        for w in l_w:
            window = sliding_window(T, w)
            data_clus = prepare_data(
                data,
                ts_dist=ts_dist, window=window, transformer=None,
                scaler=scaler,
            )
            fit_predict_kw = {
                "X" : data_clus[0]
            }

            clusters = _generate_clustering(
                model_class=model_TS, model_kw=model_kw,
                fit_predict_kw=fit_predict_kw,
            )

            exp_shape = (N, window["length"][0], d)
            assert (len(clusters) == k)
            # [1: because N differs]
            assert (data_clus[0][clusters[0]].shape[1:] == exp_shape[1:])
            assert (type(clusters[0]) == list)
            assert (type(clusters[0][0]) == int)

        # Using ts_dist but not window
        # data_clus is a list of 1 (N, T, d) array
        data_clus = prepare_data(
            data,
            ts_dist=ts_dist, window=None, transformer=None,
            scaler=scaler,
        )
        fit_predict_kw = {
            "X" : data_clus[0]
        }

        clusters = _generate_clustering(
            model_class=model_TS, model_kw=model_kw,
            fit_predict_kw=fit_predict_kw,
        )

        exp_shape = (N, T, d)
        assert (len(clusters) == k)
        # [1: because N differs]
        assert (data_clus[0][clusters[0]].shape[1:] == exp_shape[1:])
        assert (type(clusters[0]) == list)
        assert (type(clusters[0][0]) == int)

        # Not using ts_dist but using window
        # data_clus is a list of T (N, w_t*d) arrays
        ts_dist = False
        for w in l_w:
            window = sliding_window(T, w)
            data_clus = prepare_data(
                data,
                ts_dist=ts_dist, window=window, transformer=None,
                scaler=scaler,
            )
            fit_predict_kw = {
                "X" : data_clus[0]
            }

            clusters = _generate_clustering(
                model_class=model, model_kw=model_kw,
                fit_predict_kw=fit_predict_kw,
            )

            exp_shape = (N, window["length"][0]*d)
            assert (len(clusters) == k)
            # [1: because N differs]
            assert (data_clus[0][clusters[0]].shape[1:] == exp_shape[1:])
            assert (type(clusters[0]) == list)
            assert (type(clusters[0][0]) == int)

        # Not using ts_dist nor window
        # data_clus is a list of 1 (N, T*d) array
        data_clus = prepare_data(
            data,
            ts_dist=ts_dist, window=None, transformer=None,
            scaler=scaler,
        )
        fit_predict_kw = {
            "X" : data_clus[0]
        }

        clusters = _generate_clustering(
            model_class=model, model_kw=model_kw,
            fit_predict_kw=fit_predict_kw,
        )

        exp_shape = (N, T*d)
        assert (len(clusters) == k)
        # [1: because N differs]
        assert (data_clus[0][clusters[0]].shape[1:] == exp_shape[1:])
        assert (type(clusters[0]) == list)
        assert (type(clusters[0][0]) == int)

def test_generate_all_clusterings():
    """
    Test shape and type of output of generate_all_clusterings

    Test with/without ts_dist/sliding window
    """
    model_TS = TimeSeriesKMeans
    model = KMeans
    for multivariate in [True, False]:
        data, time = mini(multivariate=multivariate)
        (N, T, d) = data.shape
        l_w = [1, T//2, T]
        n_clusters_range = range(N+1)

        # Using ts_dist and window
        # data_clus is a list of T (N, w_t, d) arrays
        for w in l_w:
            clusterings_t_k = generate_all_clusterings(
                data, model_TS,
                n_clusters_range=n_clusters_range,
                ts_dist=True, time_window=w, transformer=None,
                scaler=StandardScaler(),
                model_kw={}, fit_predict_kw={}, model_class_kw={}
            )

            # T_w = 1
            assert (len(clusterings_t_k) == T)
            for k in range(N+1):
                # all clusterings were computed
                assert k in clusterings_t_k[0]
                # k clusters in the clustering k
                exp_len = k
                if k == 0:
                    exp_len = 1
                assert len(clusterings_t_k[0][k]) == exp_len
            # type List[Dict[int, List[List[int]]]]
            assert (type(clusterings_t_k) == list)
            assert (type(clusterings_t_k[0]) == dict)
            assert (type(clusterings_t_k[0][0]) == list)
            assert (type(clusterings_t_k[0][0][0]) == list)
            assert (type(clusterings_t_k[0][0][0][0]) == int)

        # Using ts_dist but not window
        # data_clus is a list of 1 (N, T, d) array
        clusterings_t_k = generate_all_clusterings(
                data, model_TS,
                n_clusters_range=n_clusters_range,
                ts_dist=True, time_window=None, transformer=None,
                scaler=None,
                model_kw={}, fit_predict_kw={}, model_class_kw={}
            )

        # T_w = 1
        for k in range(N+1):
            # all clusterings were computed
            assert k in clusterings_t_k
            # k clusters in the clustering k
            exp_len = k
            if k == 0:
                exp_len = 1
            assert len(clusterings_t_k[k]) == exp_len
        # type Dict[int, List[List[int]]]
        assert (type(clusterings_t_k) == dict)
        assert (type(clusterings_t_k[0]) == list)
        assert (type(clusterings_t_k[0][0]) == list)
        assert (type(clusterings_t_k[0][0][0]) == int)

        # Not using ts_dist but using window
        # data_clus is a list of T (N, w_t*d) arrays
        for w in l_w:
            clusterings_t_k = generate_all_clusterings(
                data, model,
                n_clusters_range=n_clusters_range,
                ts_dist=False, time_window=w, transformer=None,
                scaler=StandardScaler(),
                model_kw={}, fit_predict_kw={}, model_class_kw={}
            )

            # T_w = T
            assert (len(clusterings_t_k) == T)
            for k in range(N+1):
                # all clusterings were computed
                assert k in clusterings_t_k[0]
                # k clusters in the clustering k
                exp_len = k
                if k == 0:
                    exp_len = 1
                assert len(clusterings_t_k[0][k]) == exp_len
            # type List[Dict[int, List[List[int]]]]
            assert (type(clusterings_t_k) == list)
            assert (type(clusterings_t_k[0]) == dict)
            assert (type(clusterings_t_k[0][0]) == list)
            assert (type(clusterings_t_k[0][0][0]) == list)
            assert (type(clusterings_t_k[0][0][0][0]) == int)

        # Not using ts_dist nor window but forcing output to be list
        # data_clus is a list of 1 (N, T*d) array
        clusterings_t_k = generate_all_clusterings(
                data, model,
                n_clusters_range=n_clusters_range,
                ts_dist=False, time_window=None, transformer=None,
                scaler=None,
                model_kw={}, fit_predict_kw={}, model_class_kw={},
                return_list=True,
            )

        # T_w = 1
        assert (len(clusterings_t_k) == 1)
        for k in range(N+1):
            # all clusterings were computed
            assert k in clusterings_t_k[0]
            # k clusters in the clustering k
            exp_len = k
            if k == 0:
                exp_len = 1
            assert len(clusterings_t_k[0][k]) == exp_len
        # type List[Dict[int, List[List[int]]]]
        assert (type(clusterings_t_k) == list)
        assert (type(clusterings_t_k[0]) == dict)
        assert (type(clusterings_t_k[0][0]) == list)
        assert (type(clusterings_t_k[0][0][0]) == list)
        assert (type(clusterings_t_k[0][0][0][0]) == int)


def test_generate_all_clusterings_indpt_of_k_and_force_clustering():
    """
    Test shape and type of output of generate_all_clusterings
    When k is not the main parameter
    forcing all datapoints to be clustered (e.g. DBSCAN, HDBSCAN),
    that is to say, there are no -1 labels.
    """

    for multivariate in [True, False]:
        data, time = mini(multivariate=multivariate)
        (N, T, d) = data.shape
        # NOTE: `data` is kept as (N, T, d): `generate_all_clusterings`
        # reshapes/windows it internally (via `set_data_shape` and
        # `prepare_data`), so pre-flattening it here would make it
        # misinterpret the flattened T*d features as d with T=1.


        # Defining ts metric function to use with sklearn clustering
        metric = time_series_metric_with_sklearn(d=d)

        model_class = {
            "01" : DBSCAN,
            "02" : DBSCAN,
            "03" : HDBSCAN,
        }
        model_kw = {
            "01" : {"eps": 0.3, "min_samples" : 2},
            "02" : {"eps": 0.5, "min_samples" : 3},
            "03" : { "min_samples" : 4 },
        }

        fit_predict_kw = {
            "01": {},
            "02": {},
            "03": {}
        }

        # ------------- Not using a sliding window -------------------
        # ---------------- Nor time-series metric --------------------


        clusterings_t_k = generate_all_clusterings(
            data, model_class,
            n_clusters_range=None,
            ts_dist=False, time_window=None, transformer=None,
            scaler=StandardScaler(),
            model_kw=model_kw,
            fit_predict_kw=fit_predict_kw,
            model_class_kw={},
            force_cluster_all=True,
        )

        for key in model_class.keys():
            # all clusterings were computed
            assert key in clusterings_t_k

        # type Dict[int, List[List[int]]]
        assert (type(clusterings_t_k) == dict)
        assert (type(clusterings_t_k["01"]) == list)
        assert (type(clusterings_t_k["01"][0]) == list)
        assert (type(clusterings_t_k["01"][0][0]) == int)

def test_generate_all_clusterings_indpt_of_k_and_ts_metric():
    """
    Test shape and type of output of generate_all_clusterings
    When k is not the main parameter and when metric is
    time_series_metric_with_sklearn (e.g. OPTICS, HDBSCAN)

    """

    for multivariate in [True, False]:
        data, time = mini(multivariate=multivariate)
        (N, T, d) = data.shape
        # NOTE: `data` is kept as (N, T, d): `generate_all_clusterings`
        # reshapes/windows it internally (via `set_data_shape` and
        # `prepare_data`), so pre-flattening it here would make it
        # misinterpret the flattened T*d features as d with T=1.


        # Defining ts metric function to use with sklearn clustering
        metric = time_series_metric_with_sklearn(d=d)

        model_class = {
            "01" : OPTICS,
            "02" : OPTICS,
            "03" : HDBSCAN,
        }
        model_kw = {
            "01" : {"metric": metric,"xi": 0.01, "min_samples" : 2},
            "02" : {"metric": metric, "min_samples" : 2},
            "03" : {
                "metric_params": {"method": "msm", "window": 0.5},
                "metric": metric, "min_samples" : 2
            },
        }

        fit_predict_kw = {
            "01": {},
            "02": {},
            "03": {}
        }

        l_w = [1, T//2, T]

        # -------------- Using ts_dist and window ---------------------
        # data_clus is a list of T (N, w_t, d) arrays
        for w in l_w:


            clusterings_t_k = generate_all_clusterings(
                data, model_class,
                n_clusters_range=None,
                ts_dist=True, time_window=w, transformer=None,
                scaler=StandardScaler(),
                model_kw=model_kw,
                fit_predict_kw=fit_predict_kw,
                model_class_kw={}
            )

            for key in model_class.keys():
                # all clusterings were computed
                assert key in clusterings_t_k[0]
            # type List[Dict[int, List[List[int]]]]
            assert (type(clusterings_t_k) == list)
            assert (type(clusterings_t_k[0]) == dict)
            assert (type(clusterings_t_k[0]["01"]) == list)
            assert (type(clusterings_t_k[0]["01"][0]) == list)
            assert (type(clusterings_t_k[0]["01"][0][0]) == int)

        # ------------- Not using a sliding window -------------------
        # ---------------- Nor time-series metric --------------------
        metric = time_series_metric_with_sklearn(d=d)
        model_kw["01"].pop("metric", None)
        model_kw["02"].pop("metric", None)
        model_kw["03"].pop("metric", None)
        model_kw["03"].pop("metric_params", None)
        clusterings_t_k = generate_all_clusterings(
            data, model_class,
            n_clusters_range=None,
            ts_dist=False, time_window=None, transformer=None,
            scaler=StandardScaler(),
            model_kw=model_kw,
            fit_predict_kw=fit_predict_kw,
            model_class_kw={}
        )

        # T_w = 1
        for key in model_class.keys():
            # all clusterings were computed
            assert key in clusterings_t_k

        # type Dict[int, List[List[int]]]
        assert (type(clusterings_t_k) == dict)
        assert (type(clusterings_t_k["01"]) == list)
        assert (type(clusterings_t_k["01"][0]) == list)
        assert (type(clusterings_t_k["01"][0][0]) == int)



def test_compute_center():

    for multivariate in [True, False]:

        data, _ = mini(multivariate=multivariate)
        N = len(data)

        clusters = [list(range(N // 2)), list(range(N // 2, N))]
        # Take a specific cluster to compute its center
        cluster_ind = clusters[0]

        # ---------------  Time series case -----------------

        (N, T, d) = data.shape

        # Testing keepdim
        center = compute_center(data[cluster_ind], keepdims=False)
        assert np.shape(center) == (T, d)

        center = compute_center(data[cluster_ind], keepdims=True)
        assert np.shape(center) == (1, T, d)

        # ---------------  Static case -----------------
        data = data.reshape(N, T*d)

        center = compute_center(data[cluster_ind], keepdims=False)
        assert np.shape(center) == (T*d,)
        center = compute_center(data[cluster_ind], keepdims=True)
        assert np.shape(center) == (1, T*d)


def test_compute_centers():

    for multivariate in [True, False]:

        data, _ = mini(multivariate=multivariate)
        N = len(data)
        clusters = [list(range(N // 2)), list(range(N // 2, N))]

        # ---------------  Time series case -----------------

        (N, T, d) = data.shape

        # Testing keepdim: False
        avg_kwargs = {
            "distance" : "dtw",
            "window" : 0.3,
            "init_barycenter" : "medoids",
            "method" : "petitjean",
        }
        centers = compute_centers(
            data, clusters=clusters, keepdims=False, avg_kwargs=avg_kwargs
        )
        assert isinstance(centers, list)
        assert len(centers) == len(clusters)
        for center in centers:
            assert isinstance(center, np.ndarray)
            assert np.shape(center) == (T, d)

        # Testing keepdim: True
        avg_kwargs = {
            "distance" : "msm",
            "window" : 0.3,
            "init_barycenter" : "mean",
            "method" : "subgradient",
        }
        centers = compute_centers(
            data, clusters=clusters, keepdims=True, avg_kwargs=avg_kwargs
        )
        assert isinstance(centers, list)
        assert len(centers) == len(clusters)
        for center in centers:
            assert isinstance(center, np.ndarray)
            assert np.shape(center) == (1, T, d)

