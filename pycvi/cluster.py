"""
Generate clusterings and compute clustering-related information.

.. rubric:: Main functions

The main functions of this module are:

- :func:`pycvi.cluster.generate_all_clusterings`, that generate all clusterings for a given range of number of clusters :math:`k`.
- :func:`pycvi.cluster.compute_center`, that computes the center of a cluster.
- :func:`pycvi.cluster.compute_centers`, that computes the centers of
  all clusters.
- :func:`pycvi.cluster.get_clustering`, that converts an array of predicted label for each datapoint (sklearn type of clustering encoding) to a list of datapoints for each cluster (PyCVI type of clustering encoding)

"""
import numpy as np
from numpy.random import Generator, RandomState
from sklearn.preprocessing import StandardScaler
from aeon.clustering.averaging import elastic_barycenter_average
from typing import Callable, List, Sequence, Union, Dict, Optional
import time
from copy import deepcopy

from .config import (
    set_data_shape, _get_model_parameters, default_ts_average_kwargs,
    set_random_state, _use_ts_metric_with_sklearn
)
from .dist import f_cdist
from .exceptions import ShapeError, EmptyClusterError
from ._utils import _check_model_ids


def compute_center(
        cluster: np.ndarray,
        keepdims: bool = False,
        avg_kwargs: dict = {},
) -> np.ndarray:
    """
    Compute the center of a cluster.

    **In the case of static data**

    For non time-series data, this is simply the average of all
    datapoints in the given cluster using the usual mean function, and
    more precisely, calling `numpy.mean
    <https://numpy.org/doc/stable/reference/generated/numpy.mean.html>`_.

    **In the case of time series data**

    For time-series data the cluster center is by default defined as the
    MBA (MSM DTW barycentric average) as defined by Holder et al. [MBA]_.
    In this case, additional parameters can be passed in
    ``avg_kwargs``, as described in
    `aeon.clustering.averaging.elastic_barycenter_average
    <https://www.aeon-toolkit.org/en/latest/api_reference/auto_generated/aeon.clustering.averaging.elastic_barycenter_average.html#elastic-barycenter-average>`_.
    By default, uses
    ``{ "distance": "msm", "init_barycenter": "medoids", "method":
    "petitjean", "random_state" : 221}``
    .


    For more information about the importance of using an elastic
    average instead of the euclidean mean for time series data, see our
    example `Computing cluster centers
    <https://pycvi.readthedocs.io/en/latest/examples/cluster_center.html>`_

    See :func:`pycvi.config.default_ts_average_kwargs` for
    more information about default averaging kwargs used in PyCVI.

    .. [MBA] Christopher Holder, David Guijo-Rubio, and Anthony Bagnall.
       Barycentre averaging for the move-split-merge time series
       distance measure. 15th International Joint Conference on
       Knowledge Discovery, Knowledge Engineering and Knowledge
       Management (2023)

    Parameters
    ----------
    cluster : np.ndarray, shape ``(N, d*w_t)`` or ``(N, w_t, d)`` if
    ``ts_dist=True``.
        Data values in this cluster.
    keepdims : bool, optional
        Whether to keep the dimension ``N`` of the input cluster, by
        default False.
    avg_kwargs : dict, optional
        Keyword arguments for the average function. See
        :func:`pycvi.cluster.compute_center` and
        :func:`pycvi.cluster.compute_centers` for more information.

    Returns
    -------
    np.ndarray, shape ``(d*w_t)``, ``(w_t, d)``, ``(1, d*w_t)`` or ``(1,
    w_t, d)``
        The cluster center.

        - If ``keepdims=True`` then the shape is ``(1, d*w_t)`` or ``(1,
          w_t, d)`` if ``ts_dist=True``.
        - If ``keepdims=False`` then the shape is ``(d*w_t)`` or ``(w_t,
          d)`` if ``ts_dist=True``.

    Raises
    ------
    ShapeError
        Raised if cluster doesn't have the shape ``(N, d*w_t)`` or
        ``(N, w_t, d)``.
    """
    dims = cluster.shape

    # Regular case
    # center shape: (d)
    if len(dims) == 2:
        # TODO: allow for different types of center
        center = np.mean(cluster, axis=0).reshape(-1)

    # Time series case
    # center shape: (w_t, d)
    elif len(dims) == 3:

        # aeon doesn't handle well the case with only one sample
        if dims[0] == 1:
            center = cluster[0]
        else:

            avg_kwargs_final = default_ts_average_kwargs(avg_kwargs)

            center = elastic_barycenter_average(
                np.swapaxes(cluster, 1, 2),
                **avg_kwargs_final,
            )

            center = np.swapaxes(center, 0, 1)

    else:
        msg = (
                "Clusters should be of dimension (N, d*w_t) or (N, w_t, d)."
                + "and not " + str(dims)
        )
        raise ShapeError(msg)

    if keepdims:
        center = np.expand_dims(center, 0)

    return center


def compute_centers(
        X: np.ndarray,
        clusters: List[List[int]] = [],
        keepdims: bool = False,
        avg_kwargs: dict = {},
) -> List[np.ndarray]:
    """
    Compute the centers of all clusters.

    **In the case of static data**

    For non time-series data, this is simply the average of all
    datapoints in the given cluster using the usual mean function, and
    more precisely, calling `numpy.mean
    <https://numpy.org/doc/stable/reference/generated/numpy.mean.html>`_.

    **In the case of time series data**

    For time-series data the cluster center is by default defined as an
    elastic barycenter average. With the default MSM distance, this is
    the MBA (MSM DTW barycentric average) described by Holder et al.
    [MBA]_.
    In this case, additional parameters can be passed in
    ``avg_kwargs``, as described in
    `aeon.clustering.averaging.elastic_barycenter_average
    <https://www.aeon-toolkit.org/en/latest/api_reference/auto_generated/aeon.clustering.averaging.elastic_barycenter_average.html#elastic-barycenter-average>`_.
    By default, uses
    ``{ "distance": "msm", "init_barycenter": "medoids", "method":
    "petitjean", "random_state" : 221}``
    .

    For more information about the importance of using an elastic
    average instead of the euclidean mean for time series data, see our
    example `Computing cluster centers
    <https://pycvi.readthedocs.io/en/latest/examples/cluster_center.html>`_

    See :func:`pycvi.config.default_ts_average_kwargs` for
    more information about default averaging kwargs used in PyCVI.

    .. [MBA] Christopher Holder, David Guijo-Rubio, and Anthony Bagnall.
       Barycentre averaging for the move-split-merge time series
       distance measure. 15th International Joint Conference on
       Knowledge Discovery, Knowledge Engineering and Knowledge
       Management (2023)
    Parameters
    ----------
    X : np.ndarray, shape ``(N, d*w_t)`` or ``(N, w_t, d)``
        The original data.
    clusters : List[List[int]]
        A list of clusters with indices.
    keepdims : bool, optional
        Whether to keep the dimension ``N`` of the input cluster, by
        default False.
    avg_kwargs : dict, optional
        Keyword arguments for the average function. See
        :func:`pycvi.cluster.compute_center` and
        :func:`pycvi.cluster.compute_centers` for more information.

    Returns
    -------
    List[np.ndarray]
        A list of cluster centers. If ``clusters`` is empty, the whole
        dataset is treated as one cluster. For each center:

        - If ``keepdims=True`` then the shape is ``(1, d*w_t)`` or ``(1,
          w_t, d)`` if ``ts_dist=True``.
        - If ``keepdims=False`` then the shape is ``(d*w_t)`` or ``(w_t,
          d)`` if ``ts_dist=True``.
    """

    if len(clusters) == 0:
        clusters = [list(range(X.shape[0]))]

    centers = [
        compute_center(X[c], keepdims=keepdims, avg_kwargs=avg_kwargs)
        for c in clusters
    ]
    return centers


def generate_uniform(
    data: np.ndarray,
    zero_type: str = "bounds",
    N_zero: int = 10,
    rng: Union[Generator, int, RandomState] = np.random.default_rng(611),
) -> List[np.ndarray]:
    """
    Generate ``N_zero`` samples from a uniform distribution based on ``data``.

    ``data`` and each element of the returned list have the same shape
    (``(N, T, d)`` or ``(N, T * d)``).

    Parameters
    ----------
    data : np.ndarray
        The original dataset, with shape ``(N, T, d)`` or ``(N, T*d)``.
    zero_type : str, optional
        Determines how to parametrize the uniform distribution to sample
        from in the case :math:`k = 0`, by default ``"bounds"``.
        Possible options:

        - ``"bounds"``: the uniform distribution is defined such that it
          has the same bounds as the original data.
        - ``"pca"``: the uniform distribution is defined over a box
          aligned with the principal components of the original data
          (method (b) in Tibshirani et al., 2001, "Estimating the
          number of clusters in a data set via the gap statistic",
          Section 4).
        - ``"variance"``: the uniform distribution is defined such that
          it has the same variance and mean as the original data.

    N_zero : int, optional
        Number of uniform distributions sampled, by default 10
    rng : Union[Generator, int, RandomState], optional
        The numpy random generator to use to sample from the uniform
        distribution, by default ``np.random.default_rng(611)``

    Returns
    -------
    List[np.ndarray]
        A list of samples from a uniform distribution, parametrized
        according to the original dataset ``data``.
    """
    # Determine how to measure the score of the 0th component
    # TODO: We should use a mean and a var that make sense in the
    # case of time series
    rng = set_random_state(rng, Generator)

    if zero_type == 'bounds':
        # Get the parameters of the uniform distribution using min and
        # max. We keep all the dims except the first one (hence the [0])
        # because the number of datapoints dimension is added back when
        # sampling.
        # Data of shape (N, T, d) even if d and T were initially omitted.
        # Mins and maxs of shape (T, d) (the [0] gets rid of the N dim).
        mins = np.amin(data, axis=0, keepdims=True)[0]
        maxs = np.amax(data, axis=0, keepdims=True)[0]

        # Sample N_zero datasets uniformly inside the box, each with
        # the same shape as data
        l_data0 = [
            rng.uniform(low=mins, high=maxs, size=data.shape)
            for _ in range(N_zero)
        ]
    elif zero_type == 'pca':
        # Tibshirani et al. (2001), "Estimating the number of clusters
        # in a data set via the gap statistic", Section 4, method (b)
        N = data.shape[0]
        X = data.reshape(N, -1)

        # Center the columns
        mean = np.mean(X, axis=0)
        Xc = X - mean

        # SVD: Xc = U D V^T (rows of Vt are the principal directions)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)

        # Rotate into PC coordinates: X' = Xc V
        X_rot = Xc @ Vt.T

        # Box = ranges of the columns of X'
        mins = np.amin(X_rot, axis=0)
        maxs = np.amax(X_rot, axis=0)

        l_data0 = []
        # Generate N_zero reference datasets, each drawn uniformly
        # from the PCA-aligned bounding box of the data
        for _ in range(N_zero):
            # Sample Z' uniformly inside the box (in PC coordinates)
            Z_rot = rng.uniform(low=mins, high=maxs, size=(N, len(mins)))

            # Rotate back to feature space: Z = Z' V^T
            Z_centered = Z_rot @ Vt

            # Shift back to where the data lives
            Z = Z_centered + mean

            # Restore the original shape
            Z = Z.reshape(data.shape)

            l_data0.append(Z)
    elif zero_type == 'variance':
        # Get the parameters of the uniform distribution using mean and
        # variance:
        # mean = (1/2) * (a + b)
        # var  = (1/12) * (b - a)**2
        var = np.var(data, axis=0, keepdims=True)[0]
        mean = np.mean(data, axis=0, keepdims=True)[0]

        mins = (2 * mean - np.sqrt(12 * var)) / 2
        maxs = (2 * mean + np.sqrt(12 * var)) / 2

        # Sample N_zero datasets uniformly inside the box, each with
        # the same shape as data
        l_data0 = [
            rng.uniform(low=mins, high=maxs, size=data.shape)
            for _ in range(N_zero)
        ]
    else:
        raise ValueError(
            "zero_type must be one of 'bounds', 'pca' or 'variance', "
            f"got {zero_type!r}"
        )

    return l_data0


def prepare_data(
    X: np.ndarray,
    ts_dist: bool = False,
    window: Optional[dict] = None,
    transformer: Optional[Callable] = None,
    scaler = StandardScaler(),
) -> List[np.ndarray]:
    """
    Prepare data for computing clusters and CVIs.

    Scaler has to be fit beforehand on the original data (even for the
    case :math:`k=0`).

    ``X_clus`` is:

    - a list of :math:`T` ``(N, w_t, d)`` arrays if sliding window and
      ``ts_dist=True``
    - a list of :math:`T` ``(N, w_t*d)`` arrays if sliding window was
      used but ``ts_dist=False``
    - a list of one ``(N, T, d)`` array if ``ts_dist=True`` but
      sliding window was not used
    - a list of one ``(N, T*d)`` array if ``ts_dist=False`` and
      sliding window was not used

    This function is notably called in
    :func:`pycvi.cluster.generate_all_clusterings`.

    Parameters
    ----------
    X : np.ndarray, shape ``(N, T, d)``
        Original data.
    ts_dist : bool, optional
        Determines whether a time series distance should be used on the
        data (concerns only time series data). If so, the time dimension
        is kept, otherwise it is "merged" with the feature dimension. By
        default, ``False``.
    window : dict, optional
        Information related to the sliding windows of time-series. By
        default ``None``, which means that no sliding window is done on
        the data. For more information, see
        :func:`pycvi.cluster.sliding_window`.
    transformer : callable, optional
        A potential additional preprocessing step, by default ``None``. If
        ``None``, no transformation is applied to the data.
    scaler : A sklearn-like scaler model, optional
        A data scaler, by default `StandardScaler()
        <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html>`_.
        In the case of time series data (i.e. :math:`T > 1`), all the
        time steps of all samples of a given feature are aggregated
        before fitting the scaler. If ``None``, no scaling is applied on
        the data.

    Returns
    -------
    List[np.ndarray]
        The processed data, ready to be clustered. The list contains one
        array when no sliding window is used and one array per window
        otherwise.
    """

    (N, T, d) = X.shape
    X_clus = []

    if transformer is not None:
        X_trans = transformer(X)
    else:
        X_trans = np.copy(X)

    # Scaling for each variable and not time step wise
    if scaler is not None:
        X_trans = scaler.transform(X_trans.reshape(N * T, d)).reshape(N, T, d)

    # If we use sliding windows, we return a list of extracted windows
    if window is not None:

        for t in range(T):
            ind = window["origin"][t]
            extracted_window = X_trans[:, ind, :]
            if ts_dist:
                # List of T (N, w_t, d) arrays
                X_clus.append(extracted_window)
            else:
                # List of T (N, w_t*d) arrays
                X_clus.append(extracted_window.reshape(N, -1))
    # Otherwise we return an array
    else:
        if ts_dist:
            # List of one array of shape (N, T, d)
            X_clus = [X_trans]
        else:
            # List of one array of shape (N, T*d)
            X_clus = [X_trans.reshape(N, -1)]

    # X_clus is:
    # - a list of T (N, w_t, d) arrays if sliding window and ts_dist
    # - a list of T (N, w_t*d) arrays if sliding window but not ts_dist
    # - a list of 1 (N, T, d) array  if ts_dist but not sliding window
    # - a list of 1 (N, T*d) array if ts_dist and sliding window were not used
    return X_clus


def sliding_window(T: int, w: int) -> dict:
    """
    Compute information related to the sliding windows of time-series.

    Assuming that we consider an array of length :math:`T`, and with indices
    :math:`[0 \\cdots T-1]`.

    Windows extracted are shorter when considering the beginning and the
    end of the array. Which means that a padding is implicitly included.

    When the time window :math:`w` is an *even* number, favor future
    time steps, i.e., when extracting a time window around the datapoint
    :math:`t`, the time window indices are :math:`[t - (w-1)//2, ...,
    t, ..., t + w/2]`.
    When `w` is odd then the window is :math:`[t - (w-1)/2 \\cdots t
    \\cdots t + (w-1)/2]`.

    Which means that the padding is as follows:

    - beginning: ``(w-1)//2``
    - end: ``w//2``

    And that the original indices are as follows:

    - :math:`[0, ..., t + w//2]`, until :math:`t = (w-1)//2`
    - :math:`[t - (w-1)//2, ..., t, ..., t + w//2]` for datapoints in
      :math:`[(w-1)//2, ..., T-1 - w//2]`
    - :math:`[t - (w-1)//2, ..., T-1]` from :math:`t = T-1 - w//2`
    - Note that for :math:`t = (w-1)//2` or :math:`t = (T-1 - w//2)`,
      both formulas apply.
    - Note also that the left side of the end case is the same as the
      left side of the base case

    Window sizes:

    - :math:`(1 + w//2)` at :math:`t=0`, then :math:`t + (1 + w//2)`
      until :math:`t = (w-1)//2`
    - All datapoints from :math:`[(w-1)//2, ..., T-1 - w//2]` have a
      normal window size.
    - :math:`(w+1)//2` at :math:`t=T-1`, then :math:`T-1-t + (w+1)//2`
      from :math:`t = T-1 - w//2`
    - Note that for :math:`t = (w-1)//2` or :math:`t = (T-1 - w//2)`,
      both formulas apply

    Consider an extracted time window of length `w_real` (with
    :math:`w_{real} \\leq w`, if the window was extracted at the
    beginning or the end of the array). The midpoint of the extracted
    window (i.e. the index in that window that corresponds to the
    datapoint around which the time window was extracted in the original
    array) is:

    - :math:`0` at :math:`t=0`, then :math:`t`, until :math:`t =
      pad\\_left`, i.e. :math:`t = (w-1)//2`
    - For all datapoints between, :math:`[(w-1)//2, ..., (T-1 - w//2)]`,
      the midpoint is :math:`(w-1)//2` (so it is the same as the base
      case)
    - :math:`w_{real}-1` at :math:`t=T-1`, then :math:`w_{real} - (T-t)`,
      from :math:`t=T-1-pad_{right}`, i.e. from :math:`t = (T-1 - w//2)`
    - Note that for :math:`t = (w-1)//2` or :math:`t = (T-1 - w//2)`,
      both formulas apply.

    The midpoint in the original array is actually simply :math:`t`.

    Available keys:

    - `"padding_left"`: Padding to the left
    - `"padding_right"`: Padding to the right
    - `"length"`: Actual length of the time window
    - `"midpoint_w"`: Midpoint in the window reference
    - `"midpoint_o"`: Midpoint in the origin reference
    - `"origin"`: Original indices

    This function is notably called in
    :func:`pycvi.cluster.generate_all_clusterings`.

    Parameters
    ----------
    T : int
        Length of the time series.
    w : int
        Length of the sliding window.

    Returns
    -------
    dict
        Information about windows of length :math:`w` extracted from a
        time series of length :math:`T`.
    """
    # Boundaries between regular cases and extreme ones
    ind_start = (w - 1) // 2
    ind_end = T - 1 - w // 2
    pad_l = (w - 1) // 2
    pad_r = (w // 2)
    window = {}
    window["padding_left"] = pad_l
    window["padding_right"] = pad_r

    # For each t in [0, ..., T-1]...
    # ------- Real length of the time window -------
    window["length"] = [w for t in range(T)]
    window["length"][:ind_start] = [
        t + (1 + w // 2)
        for t in range(0, ind_start)
    ]
    window["length"][ind_end:] = [
        T - 1 - t + (w + 1) // 2
        for t in range(ind_end, T)
    ]
    # ------- Midpoint in the window reference -------
    # Note that the end case is the same as the base case
    window["midpoint_w"] = [(w - 1) // 2 for t in range(T)]
    window["midpoint_w"][:ind_start] = [t for t in range(0, ind_start)]
    # ------- Midpoint in the origin reference -------
    window["midpoint_o"] = [t for t in range(T)]
    # ------- Original indices -------
    window["origin"] = [
        # add a +1 to the range to include last original index
        list(range((t - (w - 1) // 2), (t + w // 2) + 1))
        for t in range(T)
    ]
    window["origin"][:ind_start] = [
        # add a +1 to the range to include last original index
        list(range(0, (t + w // 2) + 1))
        for t in range(0, ind_start)
    ]
    window["origin"][ind_end:] = [
        # Note that the left side is the same as the base case
        list(range((t - (w - 1) // 2), (T - 1) + 1))
        for t in range(ind_end, T)
    ]
    return window


def get_clustering(y: np.ndarray) -> List[List[int]]:
    """
    Get a list of clusters with indices based on labels.

    The labels can either be the true labels when loading the data, or
    the output of a sklearn-like ``fit_predict`` or ``predict``
    method.

    Parameters
    ----------
    y : np.ndarray, shape (N, )
        The labels for each datapoint

    Returns
    -------
    List[List[int]]
        ``clusters``: a list of datapoint indices for each cluster.
        ``clusters[i]``: contains the indices of the datapoints that
        belong to the ith cluster.

    Raises
    ------
    EmptyClusterError
        Raised if the clustering algorithm didn't find the expected
        number of clusters because it couldn't converge.
    """
    classes = np.unique(y)
    clusters = []
    for label in classes:

        # Members belonging to that clusters
        cluster = [i for i in range(len(y)) if y[i] == label]
        if cluster == []:
            raise EmptyClusterError('No datapoints in cluster')

        clusters.append(cluster)
    return clusters

def cluster_noisy_datapoints(
        X: np.ndarray,
        labels:np.ndarray,
        dist_kwargs: dict = {},
) -> np.ndarray:
    """
    Label noisy datapoints with the label of their closest datapoints.

    Note: this function label noisy datapoints simultaneously, thus
    labelling datapoints to the closest non-noisy datapoint.

    Distances are computed with :func:`pycvi.dist.f_cdist`. If
    ``dist_kwargs`` is omitted, its default distance metric is used for
    the given data shape (see
    :func:`pycvi.config.set_default_distance_metric` for static data and
    :func:`pycvi.config.set_default_ts_distance_metric` for time series
    data.)

    Parameters
    ----------
    X : np.ndarray, shape (N, d) or (N, T, d)
        The original data.
    labels : np.ndarray, shape (N, )
        The labels for each datapoint, with -1 for noisy datapoints.
    Returns
    -------
    np.ndarray, shape (N, )
        The updated labels for each datapoint.
    """

    # Get the indices of the noisy datapoints
    noisy_indices = np.where(labels == -1)[0]

    # Get the indices of the non-noisy datapoints
    non_noisy_indices = np.where(labels != -1)[0]

    # Get the non-noisy datapoints
    non_noisy_points = X[non_noisy_indices]

    # For each noisy datapoint, find the closest non-noisy datapoint
    for noisy_index in noisy_indices:
        noisy_point = X[noisy_index]

        distances = f_cdist(
            noisy_point[np.newaxis, ...],
            non_noisy_points,
            dist_kwargs=dist_kwargs.copy(),
        )[0]

        closest_non_noisy_index = np.argmin(distances)
        labels[noisy_index] = labels[non_noisy_indices[closest_non_noisy_index]]

    return labels

def _generate_clustering(
    model_class: Callable,
    model_kw : Dict = {},
    fit_predict_kw : Dict = {},
    force_cluster_all:bool = False,
    X:np.ndarray = None,
    force_cluster_all_dist_kwargs: dict = {},
) -> List[List[int]]:
    """
    Generate a clustering instance with the given model/fit parameters

    Parameters
    ----------
    model_class : A sklearn-like clustering class
        A class implementing a clustering algorithm.
    model_kw : dict, optional
        Specific kwargs to give to `model` init method, by default
        {}.
    fit_predict_kw : dict, optional
        Dict of kw for the fit_predict method, defaults to {}
    force_cluster_all : bool, optional
        If True, force all datapoints to be assigned to a cluster, by default False
    X : np.ndarray, shape (N, d) or (N, d, T), optional
        The original data (note that ``(N, d, T)`` is for compatibility with
        aeon), by default None
    force_cluster_all_dist_kwargs : dict, optional
        Keyword arguments for the distance function, by default {}. If
        not provided, will use the default distance metric defined in
        :func:`pycvi.config.set_default_distance_metric` for static data
        and the default distance metric defined in
        :func:`pycvi.config.set_default_ts_distance_metric` for time
        series data.

    Returns
    -------
    List[List[int]]
        Datapoints affiliation to the generated clustering

    Raises
    ------
    EmptyClusterError
        Raised if the clustering algorithm didn't find the expected
        number of clusters because it couldn't converge.
    """
    # ====================== Fit & predict part =======================
    labels = model_class(**model_kw).fit_predict(**fit_predict_kw)

    if force_cluster_all and X is not None:
        labels = cluster_noisy_datapoints(X, labels, dist_kwargs=force_cluster_all_dist_kwargs)
    # ==================== clusters ======================
    clusters = get_clustering(labels)

    return clusters


def generate_all_clusterings(
    data: np.ndarray,
    model_class: Union[Callable, Dict[str, Callable]],
    n_clusters_range: Optional[Sequence] = None,
    ts_dist: bool = True,
    time_window: Optional[int] = None,
    transformer: Optional[Callable] = None,
    scaler = StandardScaler(),
    model_kw: dict = {},
    fit_predict_kw: dict = {},
    model_class_kw: dict = {},
    force_cluster_all:bool = False,
    force_cluster_all_dist_kwargs: dict = {},
    return_list: bool = False,
    verbose: int = 0,
) -> Union[
    List[Dict[Union[int, str], Optional[List[List[int]]]]],
    Dict[Union[int, str], Optional[List[List[int]]]]
]:
    """
    Generate all clusterings for the given data and clustering model.

    If ``time_window`` is None: ``clusterings_t_k[k][i]`` is a list of
    datapoint indices contained in cluster :math:`i` for the clustering
    that assumes :math:`k` clusters.

    If time_window is not None (concerns only time series with sliding
    window): ``clusterings_t_k[t_w][k][i]`` is a list of datapoint
    indices contained in cluster :math:`i` for the clustering that
    assumes :math:`k` clusters for the extracted time window
    :math:`t_w`.

    If some clusterings could not be defined because the clustering
    algorithm did not converge
    (:class:`pycvi.exceptions.EmptyClusterError`) then
    ``clusterings_t_k[t_w][n_clusters] = None``.

    If the provided ``n_clusters_range`` goes beyond the number of
    datapoints, then ``clusterings_t_k[t_w][n_clusters] = None`` for
    ``n_clusters > N`` where ``N`` is the number of datapoints.

    For more information about the preprocessing steps done on the data
    before the clustering operation, see
    :func:`pycvi.cluster.prepare_data` and
    :func:`pycvi.cluster.sliding_window`.

    Parameters
    ----------
    data : np.ndarray,
        Original data. Acceptable input shapes and their corresponding
        output shapes in the PyCVI package:

        - `(N,)` -> `(N, 1, 1)`
        - `(N, d)` -> `(N, 1, d)`
        - `(N, T, d)` -> `(N, T, d)`

    model_class : Union[Callable, Dict[str, Callable]]
        A sklearn-like clustering class (or a dictionary of classes if
        the main clustering parameter is not the number of clusters. In
        that case, keys must match keys in ``model_kw`` and
        ``fit_predict_kw``).
    n_clusters_range : Sequence, optional
        Assumptions on the number of clusters to try out, by default
        None. If None, `n_clusters_range=range(N+1)`.
    ts_dist : bool, optional
        Determines if the data should be shaped for time-series
        clustering methods and distances. This parameter is only used if
        the original data has a time dimension, i.e. is a 3D array. By
        default ``True``.

        Note: In the case of time-series data, it is at the moment not
        possible to use in the same call of ``generate_all_clusterings``
        static clustering sklearn-like methods using euclidean distance
        *and* static clustering sklearn-like methods using
        :func:`pycvi.dist.time_series_metric_with_sklearn` because of
        incompatibility issues in data shape requirements. You can
        however run the function twice, once for each type case, specify
        once `ts_dist = True` and once ``ts_dist = False`` and then
        merge the results. It is however possible to use static
        sklearn-like methods that accept a metric argument with
        time-series clustering methods in one call of
        ``generate_all_clusterings``.
    time_window : int, optional
        Length of the sliding window (concerns only time-series data),
        by default None. If None, no sliding window is used, and the
        time series is considered as a whole. The output is a dictionary
        unless a sliding window is used or ``return_list=True``.
    transformer : callable, optional
        A potential additional preprocessing step, by default None. If
        None, no transformation is applied to the data.
    scaler : A sklearn-like scaler model, optional
        A data scaler, by default `StandardScaler()
        <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html>`_
        . In the case of time series data (i.e. :math:`T > 1`), all the
        time steps of all samples of a given feature are aggregated
        before fitting the scaler. If None, no scaling is applied on the
        data.
    model_kw : dict, optional
        Specific kwargs to give to `model_class` init method, by default
        {}. Alternatively, it can a dictionary of of kwargs dictionaries
        if the main clustering parameter is not the number of clusters.
        In that case, keys must match keys in ``model_class`` and
        ``fit_predict_kw``)
    fit_predict_kw : dict, optional
        Specific kwargs to give to the `fit_predict` method of the
        `model_class` clustering model, by default {}. Alternatively, it
        can a dictionary of of kwargs dictionaries if the main
        clustering parameter is not the number of clusters. In that
        case, keys must match keys in ``model_class`` and ``model_kw``)
    model_class_kw : dict, optional
        Dictionary that contains the argument names of the number of
        clusters and the data to give to the clustering model, by
        default {}, which then updated as follows: `{"k_arg_name" :
        "n_clusters", "X_arg_name" : "X" }` to follow sklearn
        conventions. This argument is only compatible with sklearn-like
        clustering models taking the number of cluster as the main
        parameter.
    force_cluster_all : bool, optional
        If True, force all datapoints to be assigned to a cluster, by default False
    force_cluster_all_dist_kwargs : dict, optional
        Keyword arguments for the distance function when forcing all
        datapoints to be assigned to a cluster, by default {}. If not
        provided, will use the default distance metric defined in
        :func:`pycvi.config.set_default_distance_metric` for static data
        and the default distance metric defined in
        :func:`pycvi.config.set_default_ts_distance_metric` for time
        series data.
    return_list: bool, optional
        Determines whether the output should be forced to be a list,
        even when no sliding window is used, by default False.
    verbose : int, optional
        Controls the verbosity of the function, by default 0, which
        means that the function will be quiet. Max level of verbosity:
        2.

    Returns
    -------
    Union[List[Dict[Union[int, str], Optional[List[List[int]]]]],
    Dict[Union[int, str], Optional[List[List[int]]]]]
        All clusterings for the given range on the number of clusters
        and for the potential sliding windows if applicable.

        The type is:

        - ``Dict[Union[int, str], Optional[List[List[int]]]]``: if no
          sliding window was used and ``return_list=False``.
        - ``List[Dict[Union[int, str], Optional[List[List[int]]]]]``: if
          a sliding window was used or if ``return_list=True``. The list
          contains one dictionary per sliding window.

        The keys of the dictionaries are of type ``int`` if :math:`k`
        was the main clustering parameter, and of type ``str``
        otherwise.

        The values of the dictionaries are either a list of clusters
        (each cluster is a list of datapoint indices) or ``None`` if the
        clustering algorithm did not converge for that number of clusters.
    """
    # --------------------------------------------------------------
    # --------------------- Preliminary ----------------------------
    # --------------------------------------------------------------

    data_copy = set_data_shape(data)
    (N, T, d) = data_copy.shape
    if scaler is not None:
        scaler.fit(data_copy.reshape(N * T, d))

    # If n_clusters_range is provided, use a dummy value for model_ids
    if n_clusters_range is not None:
        model_ids = []
    # If n_clusters_range not provided, use a dummy value for n_clusters_range
    else:
        model_ids = _check_model_ids(
            model_class, model_kw, fit_predict_kw
        )
        n_clusters_range = []

    # Should the output be a List[Dict] or a Dict?
    if time_window is not None:
        wind = sliding_window(T, time_window)
        return_list = True
    else:
        wind = None
        return_list = False or return_list

    # list of T (if sliding window) or 1 array(s) of shape:
    # (N, T|w_t, d) if ts_dist
    # (N, (T|w_t)*d) if not ts_dist
    data_clus = prepare_data(
        data_copy, ts_dist=ts_dist, window=wind, transformer=transformer,
        scaler=scaler
    )
    n_windows = len(data_clus)

    # --------------------------------------------------------------
    # --------------------- Find clusters --------------------------
    # --------------------------------------------------------------

    # clusterings_t_k[t_w][k][i] is a list of datapoint indices contained
    # in cluster i for the clustering assuming k clusters for the
    # extracted time window t_w
    clusterings_t_k = [{} for _ in range(n_windows)]

    for t_w in range(n_windows):
        # ---- clustering method specific parameters --------
        # X_clus of shape (N, w_t*d) or (N, w_t, d)
        X_clus = data_clus[t_w]

        # X_clus of shape (N, w_t*d) or (N, d, T) for aeon compatibility
        if len(X_clus.shape) == 3:
            X_clus = np.swapaxes(X_clus, 1, 2)


        # -------------------------------------------------------------
        #              Case where k is the main parameter
        # -------------------------------------------------------------
        for n_clusters in n_clusters_range:

            # Get clustering model parameters required by the
            # clustering model
            model_kw, fit_predict_kw, model_class_kw = _get_model_parameters(
                model_class,
                model_kw = model_kw,
                fit_predict_kw = fit_predict_kw,
                model_class_kw = model_class_kw,
            )
            # Update fit_predict_kw with the data
            # and reshape for ts_metric_with_sklearn compatibility
            ts_metric_with_sklearn_used = _use_ts_metric_with_sklearn(model_kw)
            if ts_metric_with_sklearn_used:
                fit_predict_kw[model_class_kw["X_arg_name"]] = X_clus.reshape(N, -1)
            else:
                fit_predict_kw[model_class_kw["X_arg_name"]] = X_clus

            # All datapoints in the same cluster. Go to next iteration
            if n_clusters <= 1:
                clusterings_t_k[t_w][n_clusters] = [[i for i in range(N)]]
            # More clusters than datapoints.
            elif n_clusters > N:
                clusterings_t_k[t_w][n_clusters] = None
                if verbose >= 1:
                    msg = (
                        f"Ignored k value {n_clusters}, because it is greater than the number of datapoints: {N}."
                    )
                    print(msg, flush=True)
            # General case
            else:

                # Update model_kw with the number of clusters
                model_kw[model_class_kw["k_arg_name"]] = n_clusters

                # ---------- Fit & predict using clustering model-------
                t_start = time.time()

                try:
                    clusters = _generate_clustering(
                        model_class,
                        model_kw=model_kw,
                        fit_predict_kw=fit_predict_kw,
                        force_cluster_all=force_cluster_all,
                        X=fit_predict_kw[model_class_kw["X_arg_name"]],
                        force_cluster_all_dist_kwargs=force_cluster_all_dist_kwargs,
                    )
                except EmptyClusterError as e:
                    if verbose >= 1:
                        print(str(e))
                    clusters = None

                if len(clusters) != n_clusters:
                    if verbose >= 1:
                        msg = (
                            f"Clustering with {n_clusters} clusters generated only {len(clusters)} clusters."
                        )
                        print(msg, flush=True)
                    clusters = None

                t_end = time.time()
                if verbose >= 2:
                    dt = t_end - t_start
                    msg = (
                            f"Clustering with {n_clusters} clusters generated in:" + f" {dt:.2f}s."
                    )
                    print(msg, flush=True)

                clusterings_t_k[t_w][n_clusters] = clusters

        # -------------------------------------------------------------
        #           Case where k is not the main parameter
        # -------------------------------------------------------------
        for model_id in model_ids:

            # Update fit_predict_kw with the data
            # and reshape for ts_metric_with_sklearn compatibility
            fit_predict_kw_copy = deepcopy(fit_predict_kw)
            ts_metric_with_sklearn_used = _use_ts_metric_with_sklearn(model_kw[model_id])
            if ts_metric_with_sklearn_used:
                fit_predict_kw_copy[model_id]["X"] = X_clus.reshape(N, -1)
            else:
                fit_predict_kw_copy[model_id]["X"] = X_clus

            # ---------- Fit & predict using clustering model-------
            t_start = time.time()

            try :
                clusters = _generate_clustering(
                    model_class[model_id],
                    model_kw = model_kw[model_id],
                    fit_predict_kw = fit_predict_kw_copy[model_id],
                    X=fit_predict_kw_copy[model_id]["X"],
                    force_cluster_all_dist_kwargs=force_cluster_all_dist_kwargs,
                )
            except EmptyClusterError as e:
                if verbose >= 1:
                    print(str(e))
                clusters = None
            t_end = time.time()
            if verbose >= 2:
                dt = t_end - t_start
                msg = (
                    f"Clustering with {model_id} generated in:"+ f" {dt:.2f}s."
                )
                print(msg, flush=True)

            clusterings_t_k[t_w][model_id] = clusters

    # If no sliding window was used, return a Dict, else a List[Dict]
    if return_list:
        return clusterings_t_k
    else:
        return clusterings_t_k[0]
