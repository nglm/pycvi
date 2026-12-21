"""
Python implementation of state-of-the-art internal CVIs.

Internal Cluster Validity Indices (CVIs)
-----------------------------------------

Internal CVIs are used to select the best clustering among a set of
pre-computed clusterings when no information about the true clusters nor
the number of clusters is available. To assess the quality of different
clusterings, CVIs compute distances between datapoints and most of them
also rely on the concept of cluster center.

In general for static data, the distance function used to compute
pairwise distances is usually the Euclidean distance and the center of a
group of datapoints is defined as the barycentric average. Time-series
data, however, are usually compared using time-series specific distances
such as Dynamic Time Warping (DTW) [DTW]_ or Move-Split-Merge (MSM) [MSM]_, and the concept of average is
non-trivial and can, for example, be defined using DTW Barycentric Average
(DBA) [DBA]_ or MBA (MSM DTW barycentric average) [MBA]_.

PyCVI extends state-of-the-art internal CVIs to make them compatible
with time-series data as well by using for example DTW or MSM and DBA or
MBA when necessary.

Implementation and usage of CVIs in PyCVI
-----------------------------------------

PyCVI implements a large number of CVIs, all inheriting from the base
class :class:`pycvi.cvi.CVI` and they can be used with both static and
time-series data, with exactly the same interface.

.. literalinclude:: ../examples/cvi_call/cvi_call.py
   :linenos:
   :emphasize-lines: 29, 32
   :lines: 7-39

.. literalinclude:: ../examples/cvi_call/output-cvi_call.txt
   :language: text

Once instantiated (line 35 in the example above), a CVI can be called
with a dataset ``X`` and a clustering ``clustering`` and a dictionary of
additional keyword arguments available for this specific CVI, to
compute the CVI value of this clustering (line 38 in the example above).

For more details about the ``__call__`` method, common to all CVIs, see the dedicated section below.

In addition, there is a functional API for each CVI class implemented in this module. For more information about the functional API and the Object-Oriented API in practice, see the example described in :doc:`/examples/functional_or_OO`.

.. automethod:: pycvi.cvi.CVI.__call__

For more detailed examples on using the implemented CVIs, you can take a
look at the examples in this documentation, notably
:doc:`/examples/basic_usage` and
:doc:`/examples/basic_usage_time_series` and
:doc:`/examples/cvi_aggregator`.


.. [DTW] Donald J. Berndt and James Clifford. Using dynamic time warping
   to find patterns in time series. In Proceedings of the 3rd
   International Conference on Knowledge Discovery and Data Mining,
   AAAIWS’94, page 359–370. AAAI Press, 1994
.. [DBA] F. Petitjean, A. Ketterlin, and P. Gan carski, “A global
   averaging method for dynamic time warping, with applications to
   clustering,” *Pattern Recognition*, vol. 44, pp. 678–693, Mar.
   2011.
.. [MSM] Stefan, Alexandra et al. “The Move-Split-Merge Metric for Time
   Series.” IEEE Transactions on Knowledge and Data Engineering 25
   (2013): 1425-1438.
.. [MBA] Christopher Holder, David Guijo-Rubio, and Anthony Bagnall.
   Barycentre averaging for the move-split-merge time series distance
   measure. 15th International Joint Conference on Knowledge Discovery,
   Knowledge Engineering and Knowledge Management (2023)
.. [Hartigan] D. J. Strauss and J. A. Hartigan, “Clustering algorithms,”
   Biometrics, vol. 31, p. 793, sep 1975.
.. [CH] T. Calinski and J. Harabasz, “A dendrite method for cluster
   analysis,” Communications in Statistics - Theory and Methods, vol. 3,
   no. 1, pp. 1–27, 1974.
.. [Gap] R. Tibshirani, G. Walther, and T. Hastie, “Estimating the
   number of clusters in a data set via the gap statistic,” Journal
   of the Royal Statistical Society Series B: Statistical
   Methodology, vol. 63, pp. 411–423, July 2001.
.. [Silhouette] P. J. Rousseeuw, “Silhouettes: a graphical aid to the
   interpretation and validation of cluster analysis,” Journal of
   computational and applied mathematics, vol. 20, pp. 53–65, 1987.
.. [Dunn] J. C. Dunn, “Well-separated clusters and optimal fuzzy
   partitions,” Journal of Cybernetics, vol. 4, pp. 95–104, Jan. 1974.
.. [DB] D. L. Davies and D. W. Bouldin, “A cluster separation measure,”
   IEEE Transactions on Pattern Analysis and Machine Intelligence, vol.
   PAMI-1, pp. 224–227, Apr. 1979.
.. [SD] M. Halkidi, M. Vazirgiannis, and Y. Batistakis, “Quality scheme
   assessment in the clustering process,” in Principles of Data Mining
   and Knowledge Discovery, pp. 265–276, Springer Berlin Heidelberg,
   2000
.. [SDbw] M. Halkidi and M. Vazirgiannis, “Clustering validity
   assessment: finding the optimal partitioning of a data set,” in
   Proceedings 2001 IEEE International Conference on Data Mining, pp.
   187–194, IEEE Comput. Soc, 2001.
.. [XB] X. Xie and G. Beni, “A validity measure for fuzzy clustering,”
   IEEE Transactions on Pattern Analysis and Machine Intelligence, vol.
   13, no. 8, pp. 841–847, 1991.
.. [XB*] M. Kim and R. Ramakrishna, “New indices for cluster validity
   assessment,” Pattern Recognition Letters, vol. 26, pp. 2353–2363, Nov.
   2005.
.. [SF] S. Saitta, B. Raphael, and I. F. C. Smith, “A bounded index for
   cluster validity,” in Machine Learning and Data Mining in Pattern
   Recognition, pp. 174–187, Springer Berlin Heidelberg, 2007.
.. [MB] U. Maulik and S. Bandyopadhyay, “Performance evaluation of some
   clustering algorithms and validity indices,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 24, pp. 1650–1654, Dec. 2002.
"""

import warnings
import numpy as np
from numpy.random import Generator, RandomState
from typing import Callable, List, Sequence, Union, Any, Dict, Tuple, Optional

from .cvi_func import (
    gap_statistic, silhouette, score_function, CH, hartigan, MB, SD_index,
    SDbw_index, dunn, xie_beni, xie_beni_star, davies_bouldin,
    NO_REFERENCE_MODEL_MSG,
)
from .dist import reduce
from .compute_scores import _compute_score
from ._compare_scores import (
    best_score, better_score, worst_score, argbest, argworst
)
from .exceptions import InvalidKError, SelectionError, IncompatibleCVIError
from ._utils import _check_list_of_dict
from .config import set_random_state

class CVI():
    """
    Base class for all Cluster Validity Indices in PyCVI.

    To create a custom CVI class, inherit from this class with well
    defined parameters.

    Parameters
    ----------
    cvi_function : Callable, optional
        Function used to assess each clustering, by default None
    maximise : bool, optional
        Determines whether higher values mean better clustering
        quality according to this CVI, by default True
    improve : bool, optional
        Determines whether the quality of the clustering is expected
        to improve with increasing values of :math:`k` (concerns
        only monotone CVIs), by default True
    cvi_type : str, optional
        Determines whether the CVI is to be interpreted as being
        "absolute", "monotonous" or "original" (note that not all
        CVIs can have these 3 interpretations), by default
        "monotonous"
    k_as_main_param : bool, optional
        Specifies whether the CVI must be used only with clustering methods that use :math:`k` as the main parameter, by default True.
    criterion_function : Callable, optional
        Determines how the best clustering should be selected
        according to their corresponding CVI values, by default None
    k_condition : Callable, optional
        :math:`k` values that are compatible with this CVI, by
        default None
    ignore0 : bool, optional
        Determines how to treat the special case :math:`k=0` (when
        available) when selecting the best clustering. This is for
        example used in the Hartigan index where we don't use
        :math:`k=0` as a reference score if :math:`k=0` is more
        relevant than :math:`k=1`, by default False
    rng : Union[Generator, int, RandomState], optional
        The numpy random generator (or seed) to use when sampling from
        random distributions, by default ``np.random.default_rng(611)``

    Raises
    ------
    ValueError
        Raised if the `cvi_type` given is not among the available
        options for this CVI.
    """

    cvi_types: List[str] = ["monotonous", "absolute"]
    reductions: List[str] = None

    def __init__(
        self,
        cvi_function: Optional[Callable] = None,
        maximise: bool = True,
        improve: bool = True,
        cvi_type: str = "monotonous",
        k_as_main_param: bool = True,
        criterion_function: Optional[Callable] = None,
        k_condition: Optional[Callable] = None,
        ignore0: bool = False,
        rng:  Union[Generator, int, RandomState] = np.random.default_rng(611),
    ) -> None:
        self.function = cvi_function
        self.criterion_function = criterion_function
        self.maximise = maximise
        # If cvi_type == "absolute", 'improve' is irrelevant
        self.improve = improve
        if cvi_type in self.cvi_types:
            self.cvi_type = cvi_type
        else:
            raise ValueError(
                "cvi_type {} invalid for {}. Please choose among {}".format(cvi_type, str(self), self.cvi_types)
            )
        self.k_condition = k_condition
        self.k_as_main_param = bool(k_as_main_param)
        self.ignore0 = ignore0
        self.N = None
        self.d = None
        self.rng = set_random_state(rng, Generator)

    def __call__(
        self,
        X: np.ndarray,
        clustering: List[List[int]],
        cvi_kwargs: dict = {},
    ) -> Any:
        """
        Computes the CVI value of the clustering.

        Parameters
        ----------
        X : np.ndarray
            Dataset of shape ``(N, d*w_t)`` or ``(N, w_t, d)``.
        clustering : List[List[int]]
            List of clusters.
        cvi_kwargs : dict, optional
            Kwargs specific for the CVI, by default {}. Please see the documentation of each CVI for more information, notably the functional API of each CVI in :mod:`pycvi.cvi_func` module.

            In particular, all CVI functions accept a ``dist_kwargs``
            and a ``avg_kwargs`` parameter that can be used to specify
            the parameters of the distance and averaging functions
            respectively. used to compute pairwise distances between
            datapoints.

            - See :func:`pycvi.dist.f_pdist` and
              :func:`pycvi.dist.f_cdist` for more information on
              available parameters and distances options.
            - See :func:`pycvi.cluster.compute_center` and
              :func:`pycvi.cluster.compute_centers` for more information
              on available parameters and averaging options.

        Returns
        -------
        Any
            The CVI value for this clustering. Most CVIs return a float;
            a CVI function may return another type, such as the
            ``(gap, s)`` tuple returned by the Gap statistic when
            requested.

        Raises
        ------
        InvalidKError
            If the CVI has been called with an incompatible number of
            clusters. Note that most CVIs don't accept the case
            :math:`k=0`
        """
        dims = X.shape
        self.N = dims[0]
        self.d = dims[-1]
        if "k" in cvi_kwargs:
            n_clusters = cvi_kwargs["k"]
        else:
            n_clusters = len(clustering)
        if self.k_condition(n_clusters):
            return self.function(X, clustering, **cvi_kwargs)
        else:
            msg = (
                f"{self.__class__} called with an incompatible number of "
                + f"clusters: {n_clusters}"
            )
            raise InvalidKError(msg)

    def get_cvi_kwargs(
        self,
        X_clus: Optional[np.ndarray] = None,
        clusterings_t: Optional[Dict[int, List]] = None,
        n_clusters: Optional[int] = None,
        cvi_kwargs: dict = {},
    ) -> dict:
        """
        Get the kwargs parameters specific to the CVI.

        Base method to override when defining a CVI if the CVI function
        requires additional parameters than the standard `X` and
        `clusters` representing respectively the data values (already
        processed) and the partition representing the clustering.

        Parameters
        ----------
        X_clus : np.ndarray, shape ``(N, d*w_t)`` or ``(N, w_t, d)``,
        optional
            Dataset to cluster (already processed), by default None
        clusterings_t : Dict[int, List], optional
            All the clusterings computed for the provided :math:`k`
            range. Having an overview of the clusterings can be needed
            in some CVI such as the Hartigan index. By default None.
        n_clusters : int, optional
            Current number of clusters considered, by default None
        cvi_kwargs : dict, optional
            Kwargs specific for the CVI, by default {}. Please see the documentation of each CVI for more information, notably the functional API of each CVI in :mod:`pycvi.cvi_func` module.

            In particular, all CVI functions accept a ``dist_kwargs``
            and a ``avg_kwargs`` parameter that can be used to specify
            the parameters of the distance and averaging functions
            respectively. used to compute pairwise distances between
            datapoints.

            - See :func:`pycvi.dist.f_pdist` and
              :func:`pycvi.dist.f_cdist` for more information on
              available parameters and distances options.
            - See :func:`pycvi.cluster.compute_center` and
              :func:`pycvi.cluster.compute_centers` for more information
              on available parameters and averaging options.

        Returns
        -------
        dict
            The dictionary of kwargs necessary to compute the CVI.
        """
        return cvi_kwargs

    def check_compatible_CVI_values(
            self,
            scores: Dict[Union[int, str], Optional[float]],
            cvi_type: Optional[str] = None,
    ) -> None:
        """
        Check if the CVI values are compatible with the CVI type.

        Parameters
        ----------
        scores : Dict[Union[int, str], Optional[float]]
            The CVI values obtained for the provided :math:`k` range or
            the provided clustering experiments identifiers, if
            :math:`k` was not the main parameter.

            Some (and actually even all) elements can be `None` if the
            number of clusters was incompatible with the CVI used or if
            the clustering model didn't converge for a given :math:`k`
            value.
        cvi_type : str, optional
            The type of CVI to use in the selection scheme. Note that
            for most cases it is redundant with the attribute
            `CVI.cvi_type` but it may facilitate the selection for
            CVIs that use base cases with small adjustments, by
            default None.

        Raises
        ------
        IncompatibleCVIError
            If the CVI values are not compatible with the CVI type.
            Notably, if the CVI is monotonous or if the CVI relies on k
            being the main parameter, then the CVI values identifiers
            must be of type int.
        """
        # Because some custom criterion_function relies on the general
        # case "monotonous"/"absolute"
        if cvi_type is None:
            cvi_type = self.cvi_type
        # For monotonous CVIs
        if cvi_type == "monotonous":

            if not all(isinstance(k, int) for k in scores.keys()):
                raise IncompatibleCVIError(
                    f"Monotonous CVIs are only compatible with clustering "
                    + "methods where k is the main parameter. Computed CVIs "
                    + "seem to be coming from clustering methods that didn't "
                    + "use k as the main parameter because clustering "
                    + f"identifiers are not of type int but: \n"
                    + f"{[type(key) for key in scores.keys()]} "
                    + f"\n\nPlease use clustering methods where k is the main parameter or use a CVI of type 'absolute' for these clusterings."
                )
        else:

            if (
                self.k_as_main_param and
                not all(isinstance(k, int) for k in scores.keys())
            ):
                raise IncompatibleCVIError(
                    f"{self} is only compatible with clustering methods where"
                    + " k is the main parameter. Computed CVIs values"
                    + " seem to be coming from clustering methods that didn't "
                    + "use k as the main parameter because clustering "
                    + f"identifiers are not of type int but: \n"
                    + f"{[type(key) for key in scores.keys()]} "
                    + f"\n\nPlease use clustering methods where k is the main"
                    + "parameter or use a CVI compatible with clustering "
                    + "methods not using k as the main parameter"
                )

    def criterion(
        self,
        scores: Dict[Union[int, str], Optional[float]],
        cvi_type: Optional[str] = None,
    ) -> Union[int, str, None]:
        """
        The default selection method for regular cases.

        Regular cases included: monotonous/absolute/pseudo-monotonous and
        maximise=True/False with improve=True/False. In the monotonous
        case, the CVI values are expected to increase (or decrease) as
        the number of clusters increases, and the selection is based on
        the biggest increase or drop.

        This function does not take into account rules that are specific
        to a CVI, such as the Gap statistic, Hartigan, etc. In that
        case, the CVI class should implement its own selection method.
        See for example the implementation of the `_f_criterion` method
        in the :class:`pycvi.cvi.GapStatistic` class.

        Returns `None` if no clustering could be selected because all
        scores were invalid or because all valid and relevant scores were
        equal.

        Parameters
        ----------
        scores : Dict[Union[int, str], Optional[float]]
            The CVI values obtained for the provided :math:`k` range or
            the provided clustering experiments identifiers, if
            :math:`k` was not the main parameter.

            Some (and actually even all) elements can be `None` if the
            number of clusters was incompatible with the CVI used or if
            the clustering model didn't converge for a given :math:`k`
            value.
        cvi_type : str, optional
            The type of CVI to use in the selection scheme. Note that
            for most cases it is redundant with the attribute
            `CVI.cvi_type` but it may facilitate the selection for
            CVIs that use base cases with small adjustments, by
            default None.

        Returns
        -------
        Union[int, str, None]
            The :math:`k` value corresponding to the selected clustering
            :math:`k` was the main parameter of the clustering method.
            If :math:`k` was not the main parameter, this is the unique
            identifier referring to the selected clustering among the keys
            in ``scores``. Returns ``None`` if no clustering could be
            selected.

        Raises
        ------
        IncompatibleCVIError
            If the CVI values are not compatible with the CVI type, for
            example if a monotonous CVI is used with a clustering method
            that doesn't use :math:`k` as the main parameter.
        """
        # Because some custom criterion_function relies on the general
        # case "monotonous"/"absolute"
        if cvi_type is None:
            cvi_type = self.cvi_type

        self.check_compatible_CVI_values(scores, cvi_type=cvi_type)

        # For monotonous CVIs
        if cvi_type == "monotonous":
            # Remove special cases if the score couldn't be computed
            # either because this CVI doesn't allow this k or because
            # the clustering model didn't converge
            scores_valid = {k: s for k,s in scores.items() if s is not None}

            selected_id = None
            max_diff = 0

            # Sort k in increasing order
            list_k = sorted(scores_valid.keys())

            # --- Take care of special cases with many None values ---
            if len(list_k) == 0:
                list_k_compare = []
                selected_id = None
            elif len(list_k) == 1:
                list_k_compare = []
                selected_id = list_k[0]
            # ------ Else prepare regular case ------
            else:
                # If score improving with k, then compare last to current
                # Otherwise compare current to next
                if self.improve:
                    # Take the 1st score / k as the initial relevant score / k
                    last_relevant_score = scores_valid[list_k[0]]
                    last_relevant_k = list_k[0]
                    list_k_compare = list_k[1:]
                else:
                    # Take the last score / k as the initial relevant score / k
                    last_relevant_score = scores_valid[list_k[-1]]
                    last_relevant_k = list_k[-1]
                    list_k_compare = list_k[:-1]

            # ---- Regular monotonous case: Find the biggest increase/drop ----
            for k in list_k_compare:

                # Special case for example for Hartigan where
                # we don't use k=0 as a reference score if k=0 is more
                # relevant than k=1
                if (last_relevant_k==0 and self.ignore0 and not self.is_relevant(
                        scores_valid[k], k,
                        last_relevant_score, last_relevant_k)
                    ):
                    # Use k for next iterations
                    last_relevant_k = k
                    last_relevant_score = scores_valid[k]
                    # If all scores are worse than the case k=0,
                    # choose the current k as the selected k
                    # This value will be overwritten if there is a better k
                    selected_id = k
                # Otherwise,
                # If the current score is relevant
                # Then, update relevant k and score
                elif (
                    self.is_relevant(
                        scores_valid[k], k,
                        last_relevant_score, last_relevant_k
                    )
                ):

                    # The final selected k is the k that maximises the diff
                    diff = abs(scores_valid[k] - last_relevant_score)
                    if max_diff < diff:
                        selected_id = k
                        max_diff = diff
                    # If e.g. scores_valid[k] = last_relevant_score = np.inf
                    # Then diff is NaN. If so, stop already, the selected k
                    # is the k that gave the first np.inf diff.
                    elif np.isnan(diff):
                        break

                    last_relevant_k = k
                    last_relevant_score = scores_valid[k]

                # If the score was not relevant, just ignore this k, and
                # keep going (i.e. pseudo-monotonous score made monotonous)
                else:
                    pass

            # Additional checks
            # If max_diff=0 means that relevant scores were all the same
            # So no k can be selected
            if max_diff == 0:
                selected_id = None
        # For absolute CVIs
        elif cvi_type == "absolute":

            scores_valid = {id: s for id, s in scores.items() if s is not None}

            # Special case if None if all scores were None (because of
            # the condition on k or because the model didn't converge)
            if scores_valid == {}:
                selected_id = None
            # Special case if all valid scores were equal, no k can be selected
            elif np.all(np.isclose(
                list(scores_valid.values()), list(scores_valid.values())[0]
            )):
                selected_id = None
            else:
                if self.maximise:
                    selected_id = max(scores_valid, key=scores_valid.get)
                else:
                    selected_id = min(scores_valid, key=scores_valid.get)
        # For CVIs with a special selection process
        else:
            selected_id = self.criterion_function(scores)
        return selected_id

    def is_relevant(
        self,
        score: float,
        k: int,
        score_prev: float,
        k_prev: int,
    ) -> bool:
        """
        Determines if a score is relevant based on the CVI properties.

        This is particularly useful for pseudo-monotonous CVIs, to know
        whether we should ignore a specific CVI value.

        Parameters
        ----------
        score : float
            The current CVI value.
        k : int
            The current :math:`k` value.
        score_prev : float
            The previous CVI value.
        k_prev : int
            The previous :math:`k` value (which must be smaller).

        Returns
        -------
        bool
            True is the current value is relevant, which means that it
            is following the expected scheme of CVI values given the
            properties of the CVI (its `cvi_type`, `maximise`,
            `improve` properties).
        """
        # A score is always relevant when the CVI is absolute
        if self.cvi_type == "absolute":
            return True
        else:
            # When relative:
            if self.improve:
                # better "and" greater or worse and lesser
                return (
                    self.better_score(score, score_prev) == (k > k_prev)
                )
            else:
                # worse "and" greater or better and lesser
                return (
                    self.better_score(score_prev, score) == (k_prev > k)
                )

    def select(
        self,
        scores_t_k: Union[
            List[List[Dict[Union[int, str], Optional[float]]]],
            List[Dict[Union[int, str], Optional[float]]],
            Dict[Union[int, str], Optional[float]]
        ],
        return_list: bool = False,
    ) -> Union[List[Union[int, str]], Union[int, str]]:
        """
        Select the best clusterings according to the CVI values given.

        Select the best clustering and return its identifier (based on
        :math:`k` values if :math:`k` is the main clustering parameters)
        for each :math:`t` according to the CVI values given. If the
        data is not time series or if the time series are clustered
        considering all time steps at once, then the returned list has
        only one element.

        If no clustering could be selected given the `scores_t_k`
        values, raises a :class:`pycvi.exceptions.SelectionError`.

        Parameters
        ----------
        scores_t_k : Union[ List[List[Dict[Union[int, str], Optional[float]]]], List[Dict[Union[int, str], Optional[float]]], Dict[Union[int, str], Optional[float]] ],
            The CVI values obtained for the provided :math:`k` range (or
            the provided clustering experiments identifiers, if
            :math:`k` was not the main parameter) and for the potential
            :math:`t` iterations to consider in time.

            Some (and actually even all) elements can be `None` if the
            number of clusters was incompatible with the CVI used or if
            the clustering model didn't converge for a given :math:`k`
            value.
        return_list: bool, optional
            Determines whether the output should be forced to be a
            list, even when no sliding window is used, by default
            False.

        Returns
        -------
        Union[List[Union[int, str]], Union[int, str]]
            The clustering identifier(s) (:math:`k` values if
            :math:`k` was the main clustering parameter, and a string
            identifier otherwise) corresponding to the best clustering
            for each potential number :math:`t` of iterations to
            consider in time. Some elements can be `None` if no
            clustering could be selected at a given iteration :math:`t`.

        Raises
        ------
        ValueError
            If ``scores_t_k`` is empty or not of the right type (a
            list of dictionaries in the case of time series data
            clustered by sliding windows or a dictionary).
        SelectionError
            If no clustering could be selected with the given CVI values
            (probably because the CVI values are None or NaN or all
            equal).
        """
        try:
            scores_t_k, was_list = _check_list_of_dict(scores_t_k)
        except ValueError as e:
            msg = f"scores_t_k in CVI.select: {e}"
            raise ValueError(msg)
        # Time series case with sliding window
        return_list = return_list or was_list
        if return_list:
            id_selected = [self.criterion(s_t) for s_t in scores_t_k]
            if None in id_selected:
                msg = (
                    f"No clustering could be selected by {self} "
                    + f"with the CVI values given: {scores_t_k}"
                )
                raise SelectionError(msg)
        # Other cases (non time-series or time-series without sliding window)
        else:
            id_selected = self.criterion(scores_t_k[0])
            if id_selected == None:
                msg = (
                    f"No clustering could be selected by {self} "
                    + f"with the CVI values given: {scores_t_k}"
                )
                raise SelectionError(msg)
        return id_selected

    def better_score(
        self,
        score1: float,
        score2: float,
        or_equal: bool = False
    ) -> bool:
        """
        Checks if a CVI value is better than another.

        Takes into account the properties of the CVI (its `cvi_type`,
        `maximise`, `improve` properties)

        Parameters
        ----------
        score1 : float
            The first CVI value
        score2 : float
            The second CVI value
        or_equal : bool, optional
            Determines whether 2 equal scores should yield `True` or
            not, by default False

        Returns
        -------
        bool
            True if `score1` is better than `score2`.
        """
        return better_score(score1, score2, self.maximise, or_equal)

    def argbest(
        self,
        scores: List[Optional[float]],
        ignore_None: bool = False,
    ) -> int:
        """
        Returns the index of the best score.

        Parameters
        ----------
        scores : List[float]
            A list of CVI values
        ignore_None : bool, optional
            If `True`, `None` values will be ignored, otherwise, a
            `None` value will be considered as the best score, by
            default False

        Returns
        -------
        int
            The index of the best score
        """
        return argbest(scores, self.maximise, ignore_None)

    def best_score(
        self,
        scores: List[Optional[float]],
        ignore_None: bool = False,
    ) -> Optional[float]:
        """
        Returns the best score.

        Parameters
        ----------
        scores : List[float]
            A list of CVI values
        ignore_None : bool, optional
            If `True`, `None` values will be ignored, otherwise, a
            `None` value will be considered as the best score, by
            default False

        Returns
        -------
        float
            The best score
        """
        return best_score(scores, self.maximise, ignore_None)

    def argworst(
        self,
        scores: List[Optional[float]],
    ) -> int:
        """
        Returns the index of the worst score.

        Parameters
        ----------
        scores : List[float]
            A list of CVI values

        Returns
        -------
        int
            The index of the worst score
        """
        return argworst(scores, self.maximise)

    def worst_score(
        self,
        scores: List[Optional[float]],
    ) -> Optional[float]:
        """
        Returns the worst score.

        Parameters
        ----------
        scores : List[float]
            A list of CVI values

        Returns
        -------
        float
            The worst score
        """
        return worst_score(scores, self.maximise)

class CVIAggregator():
    """
    An aggregator of multiple CVIs.

    Parameters
    ----------
    cvi_classes : list[CVI] or None, optional
        List of CVIs to aggregate to select the best clustering. Default
        to `None`, in which case all CVIs implemented in PyCVI are used
        with their default parameters (see :attr:`pycvi.cvi.CVIs`).
    cvi_kwargs : list[dict] or None, optional
        List of CVI-specific kwargs to give to the corresponding CVI.
        Default to `None`, in which case each CVI uses its default
        parameters. If a list is given, its length must match the number
        of CVIs used in `cvi_classes`.

    Raises
    ------
    ValueError
        Raised if lengths of `cvi_classes` and `cvi_kwargs` not consistent.
    """

    def __init__(
        self,
        cvi_classes: Union[List[CVI], None] = None,
        cvi_kwargs: Union[List[dict], None] = None
    ) -> None:
        cvis = []
        if cvi_classes is None:
            cvi_classes = CVIs.copy()
        for cvi_class in cvi_classes:
            cvis.append(cvi_class())
        if cvi_kwargs is None:
            cvi_kwargs = [{} for _ in range(len(cvis))]
        else:
            if len(cvi_kwargs) != len(cvis):
                msg = "lengths of cvi_kwargs and cvis don't match. "
                msg += f"{len(cvi_kwargs)} versus len(cvis)"
                raise ValueError(msg)
        self.cvis = cvis
        self.cvi_kwargs = cvi_kwargs
        self.n_cvis = len(self.cvis)
        # Dict[Union[int, str], int] or a list of such dictionaries.
        # The list form is used with a time window or return_list.
        self.votes = None
        # List[int] or List[List[int]]: Selected k for each individual CVI
        # it's a List[List[int]] if time window or return_list was used
        self.all_selected_k = None
        # Helper for the compute_all_scores function
        self._is_aggregator = True

    def select(
        self,
        scores_i_t_k: Union[
            List[List[Dict[Union[int, str], Optional[float]]]],
            List[Dict[Union[int, str], Optional[float]]]
        ],
        return_list: bool = False,
    ) -> Union[List[Union[int, str]], Union[int, str]]:
        """
        Select the best clusterings according to the CVI values given.

        Select the best clustering and return its identifier (based on
        :math:`k` values if :math:`k` is the main clustering parameters)
        for each :math:`t` according to the majority vote of the
        selected clustering according to each CVI. Each CVI select k
        based on their corresponding CVI values and selection rule. In
        case of a tie for the best clustering, the clustering with fewer
        clusters is selected. If the data is not time series or if the
        time series are clustered considering all time steps at once,
        then the returned list has only one element.

        If no k could be selected given the `scores_i_t_k` values
        because no CVI could select one clustering, raises a
        :class:`pycvi.exceptions.SelectionError`.

        After calling this functions, all votes will be available in the
        `CVIAggregator.votes` property and each individual selected k
        will be available in the `CVIAggregator.all_selected_k`
        property.

        Parameters
        ----------
        scores_i_t_k : Union[List[List[Dict[Union[int, str], Optional[float]]]], List[Dict[Union[int, str], Optional[float]]]]
            The CVI values obtained for the provided :math:`k` range (or
            the provided clustering experiments identifiers, if
            :math:`k` was not the main parameter) and for the potential
            :math:`t` iterations to consider in time and for each CVI
            :math:`i` aggregated.

            Some (and actually even all) elements can be `None` if the
            number of clusters was incompatible with the CVI used or if
            the clustering model didn't converge for a given :math:`k`
            value.
        return_list: bool, optional
            Determines whether the output should be forced to be a
            list, even when no sliding window is used, by default
            False.

        Returns
        -------
        Union[List[Union[int, str]], Union[int, str]]
            The clustering identifier(s) (:math:`k` values if
            :math:`k` was the main clustering parameters, and a string
            identifier otherwise) corresponding to the best clustering
            for each potential number :math:`t` of iterations to
            consider in time. Some elements can be `None` if no
            clustering could be selected at a given iteration :math:`t`.

        Raises
        ------
        SelectionError
            If no clustering could be selected with the given CVIs and
            their corresponding CVI values.
        """
        # ------------------------ Initialisation ----------------------
        # Just to force the list format and get the number of time windows
        scores_0_t_k, was_list = _check_list_of_dict(scores_i_t_k[0])
        n_time_windows = len(scores_0_t_k)

        # Preparing votes (Dict[Union[int, str], int] for each time window)
        votes = [{} for _ in range(n_time_windows)]

        # Preparing all k_selected for each CVI
        all_selected = [
            [None for _ in range(n_time_windows)]
            for _ in range(self.n_cvis)
        ]
        # Preparing k selected after aggregation by majority vote
        k_selected = [None for _ in range(n_time_windows)]


        # --------------------- Select k for each CVI ------------------
        for i in range(self.n_cvis):
            # Select k (and force return_list to facilitate the majority vote)
            scores_t_k, was_list = _check_list_of_dict(scores_i_t_k[i])
            try:
                k = self.cvis[i].select(scores_t_k)
            # If no k could be selected with this CVI
            except SelectionError as e:
                k = [None for _ in range(n_time_windows)]
            # Otherwise update votes:  votes[t][k[t]] += 1
            else:
                for t in range(n_time_windows):
                    assert k[t] != None, (
                        f"Internal error: by then, k[t] should not be Ǹone"
                    )
                    votes[t][k[t]] = votes[t].pop(k[t], 0) + 1
            # And in any case, keep track of the selected k for each CVI
            # Note that this one can contain some None.
            finally:
                all_selected[i] = k.copy()

        # --------------------- Majority vote --------------------------
        # If each individual CVI gave None, raise SelectionError
        if {} in votes:
            msg = (
                f"No clustering could be selected by {self} "
                + f"with the CVIs {self.cvis} and CVI values "
                + f"given: {scores_i_t_k}"
            )
            raise SelectionError(msg)
        # Otherwise find majority vote (take the lowest one in case of a tie)
        else:

            assert None not in votes, (
                f"Internal error: by then, votes keys should not contain None"
            )

            # update attributes
            self.votes = votes
            self.all_selected_k = all_selected
            for t in range(n_time_windows):
                best_k = np.inf
                best_vote = 0
                for k, vote in self.votes[t].items():
                    if (vote > best_vote) or (vote == best_vote and k < best_k):
                        best_vote = vote
                        best_k = k
                k_selected[t] = best_k

        # --------------------- Fix output type ------------------------
        if return_list or was_list:
            return k_selected
        else:
            self.votes = self.votes[0]
            self.all_selected_k = self.all_selected_k[0]
            return k_selected[0]

    def __str__(self) -> str:
        name = "-".join([str(cvi) for cvi in self.cvis])
        return name

class Hartigan(CVI):
    """
    The Hartigan index. [Hartigan]_

    Originally, this index is absolute and the selection criteria is as
    follows:

    According to de Amorim and Hennig [2015] "In the original paper, the
    lowest :math:`k` to yield Hartigan :math:`<= 10` was proposed as the
    optimal choice. However, if no :math:`k` meets this criteria, choose
    the :math:`k` whose difference in Hartigan for :math:`k` and
    :math:`k+1` is the smallest". According to Tibshirani et al. [2001]
    it is "the estimated number of clusters is the smallest :math:`k`
    such that Hartigan :math:`<= 10` and :math:`k=1` could then be
    possible.

    A monotonous approach can also be taken.

    In any case, the Hartigan index is not compatible with clustering
    methods not using :math:`k` as the main parameter.

    Possible `cvi_type` values: "monotonous" or "original".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "monotonous".
    """

    cvi_types: List[str] = ["monotonous", "original"]

    def __init__(
        self,
        cvi_type: str = "monotonous"
    ) -> None:
        f_k_condition = lambda k: (
            k>=0 if cvi_type == "monotonous" else k>=1
        )

        super().__init__(
            cvi_function=hartigan,
            maximise=False,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=True,
            criterion_function=self._f_criterion,
            k_condition= f_k_condition,
            ignore0 = True,
        )

    def _f_criterion(
        self,
        scores: Dict[int, Optional[float]],
    ) -> Optional[int]:
        valid_k = {
            k: s for k,s in scores.items()
            if ((s is not None) and (s<=10))
        }
        if valid_k:
            # Take the lowest $k$ to yield Hartigan $<= 10$
            selected_k = min(valid_k)
        else:
            # Otherwise, choose the $k$ whose difference in Hartigan for
            # $k$ and $k+1$ is the smallest, or when
            # hartigan(k)<hartigan(k+1)
            ks = sorted([k for k in scores.keys() if scores[k] is not None])
            if len(ks) > 1:
                arg_selected_k = np.argmin(
                    [
                        max(scores[ks[i]]-scores[ks[i+1]], 0)
                        for i in range(len(ks)-1)
                    ]
                )
                selected_k = ks[arg_selected_k]
            else:
                selected_k = None
        return selected_k

    def get_cvi_kwargs(
        self,
        X_clus: np.ndarray = None,
        clusterings_t: Dict[int, List] = None,
        n_clusters: int = None,
        cvi_kwargs: dict = {}
    ) -> dict:
        """
        Get the kwargs parameters specific to Hartigan.

        Hartigan has 3 additional parameters:

        - `k` (int): the current number of clusters.
        - `clusters_next` (list[list[int]]): the cluster memberships for
          the next :math:`k` value considered.
        - `X1` (np.ndarray, shape: (N, d*w_t) or (N, w_t, d)): the
          dataset to cluster (already processed). This is needed for the
          case :math:`k=0`, and in that case `X_clus` is sampled from a
          uniform distribution with similar parameters as the original
          distribution.

        Parameters
        ----------
        X_clus : np.ndarray, shape ``(N, d*w_t)`` or ``(N, w_t, d)``,
        optional
            Dataset to cluster (already processed), by default None
        clusterings_t : Dict[int, List], optional
            All the clusterings computed for the provided :math:`k`
            range. Having an overview of the clusterings can be needed
            in some CVI such as the Hartigan index. By default None.
        n_clusters : int, optional
            Current number of clusters considered, by default None
        cvi_kwargs : dict, optional
            Kwargs specific for the CVI, by default {}. Please see the
            documentation of each CVI for more information, notably the
            functional API of each CVI in :mod:`pycvi.cvi_func` module.

            In particular, all CVI functions accept a ``dist_kwargs``
            and a ``avg_kwargs`` parameter that can be used to specify
            the parameters of the distance and averaging functions
            respectively. used to compute pairwise distances between
            datapoints.

            - See :func:`pycvi.dist.f_pdist` and
              :func:`pycvi.dist.f_cdist` for more information on
              available parameters and distances options.
            - See :func:`pycvi.cluster.compute_center` and
              :func:`pycvi.cluster.compute_centers` for more information
              on available parameters and averaging options.

        Returns
        -------
        dict
            The dictionary of kwargs necessary to compute the CVI.
        """
        cvi_kw = {}
        cvi_kw["k"] = n_clusters
        cvi_kw["rng"] = self.rng
        if n_clusters < len(X_clus):
            cvi_kw["clusters_next"] = clusterings_t.get(n_clusters+1, None)
        if n_clusters == 0:
            cvi_kw["X1"] = X_clus
        cvi_kw.update(cvi_kwargs)
        return cvi_kw

    def __str__(self) -> str:
        return 'Hartigan_{}'.format(self.cvi_type)

class CalinskiHarabasz(CVI):
    """
    The Calinski-Harabasz index. [CH]_

    Originally, this index is absolute and has to be maximised to find
    the best :math:`k`. A monotonous approach can also be taken, so that
    the case k=1 can be selected, with CH(1) = 0 and CH(0) extended (see
    `pycvi.cvi.CH`)

    Possible `cvi_type` values: "monotonous", "absolute" or "original".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "original".
    """

    cvi_types: List[str] = ["monotonous", "original", "absolute"]

    def __init__(
        self,
        cvi_type: str = "original"
    ) -> None:
        # Note that the case k=1 for the absolute version will always
        # give CH=0
        f_k_condition = lambda k: (
            k>=0 if cvi_type == "monotonous" else k>=1
        )

        # original and absolute are the same
        if cvi_type == "original":
            cvi_type = "absolute"

        super().__init__(
            cvi_function=CH,
            maximise=True,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param= not bool(cvi_type == "absolute"),
            k_condition = f_k_condition,
        )

    def get_cvi_kwargs(
        self,
        X_clus: np.ndarray = None,
        clusterings_t: Dict[int, List] = None,
        n_clusters: int = None,
        cvi_kwargs: dict = {}
    ) -> dict:
        """
        Get the kwargs parameters specific to Calinski-Harabasz.

        Calinski-Harabasz has 3 additional parameters:

        - `k` (int): the current number of clusters.
        - `X1` (np.ndarray, shape: ``(N, d*w_t)`` or ``(N, w_t, d)``):
          the dataset to cluster (already processed). This is needed for
          the case :math:`k=0`, and in that case `X_clus` is sampled
          from a uniform distribution with similar parameters as the
          original distribution
        - `zero_type` (str): determines how to parametrize the uniform
          distribution to sample from in the case :math:`k=0`. Possible
          options:

          - `"variance"`: the uniform distribution is defined such that
            it has the same variance and mean as the original data.
          - `"bounds"`: the uniform distribution is defined such that
            it has the same bounds as the original data.

        Parameters
        ----------
        X_clus : np.ndarray, shape ``(N, d*w_t)`` or ``(N, w_t, d)``,
        optional
            Dataset to cluster (already processed), by default None
        clusterings_t : Dict[int, List], optional
            All the clusterings computed for the provided :math:`k`
            range. Having an overview of the clusterings can be needed
            in some CVI such as the Hartigan index. By default None.
        n_clusters : int, optional
            Current number of clusters considered, by default None
        cvi_kwargs : dict, optional
            Kwargs specific for the CVI, by default {}. Please see the documentation of each CVI for more information, notably the functional API of each CVI in :mod:`pycvi.cvi_func` module.

            In particular, all CVI functions accept a ``dist_kwargs``
            and a ``avg_kwargs`` parameter that can be used to specify
            the parameters of the distance and averaging functions
            respectively. used to compute pairwise distances between
            datapoints.

            - See :func:`pycvi.dist.f_pdist` and
              :func:`pycvi.dist.f_cdist` for more information on
              available parameters and distances options.
            - See :func:`pycvi.cluster.compute_center` and
              :func:`pycvi.cluster.compute_centers` for more information
              on available parameters and averaging options.

        Returns
        -------
        dict
            The dictionary of kwargs necessary to compute the CVI.
        """
        cvi_kw = {}
        cvi_kw["k"] = n_clusters
        cvi_kw["rng"] = self.rng
        if n_clusters == 0:
            cvi_kw["X1"] = X_clus
        if "zero_type" not in cvi_kw or cvi_kw["zero_type"] == None:
            if len(X_clus) > 100:
                cvi_kw["zero_type"] = "variance"
            else:
                cvi_kw["zero_type"] = "bounds"
        cvi_kw.update(cvi_kwargs)
        return cvi_kw

    def __str__(self) -> str:
        cvi_type = self.cvi_type
        # original and absolute are the same
        if cvi_type == "absolute":
            cvi_type = "original"
        return 'CalinskiHarabasz_{}'.format(cvi_type)

class GapStatistic(CVI):
    """
    The Gap statistic. [Gap]_

    Originally, this index is absolute and the selection criteria is as
    follow:

    Take the smallest :math:`k` such that :math:`Gap(k) \\geq Gap(k+1) -
    s(k+1)`.

    A monotonous approach can also be taken.

    Possible `cvi_type` values: "monotonous", or "original".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "original".
    model, fit_predict_kw, model_class_kw : optional
        Clustering method used on the reference datasets, see
        :func:`pycvi.cvi_func.gap_statistic`. By default k-means, with a
        warning.
    """

    cvi_types: List[str] = ["monotonous", "original"]

    def __init__(
        self,
        cvi_type: str = "original",
        model: Optional[Any] = None,
        fit_predict_kw: Optional[dict] = None,
        model_class_kw: Optional[dict] = None,
    ) -> None:

        f_k_condition = lambda k: (
            k>=0 if cvi_type == "monotonous" else k>=1
        )

        super().__init__(
            cvi_function= gap_statistic,
            maximise=True,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=True,
            k_condition=f_k_condition,
            criterion_function=self._f_criterion,
            ignore0=True,
        )

        self.s = {}
        self.reference_model = {
            "model": model,
            "fit_predict_kw": fit_predict_kw,
            "model_class_kw": model_class_kw,
        }
        if model is None:
            warnings.warn(NO_REFERENCE_MODEL_MSG, stacklevel=2)

    def _f_criterion(
        self,
        scores: Dict[int, Optional[float]],
    ) -> Optional[int]:
        """
        Select the smallest k such that "Gap(k) >= Gap(k+1) - s(k+1)"
        """
        # Keep only k corresponding to scores that are not None
        ks = sorted([k for k in scores.keys() if scores[k] is not None])
        # Get all k such that "Gap(k) >= Gap(k+1) - s(k+1)"
        selected_k_tmp = [
            ks[k] for k in range(len(ks)-1)
            # Gap(k) >= Gap(k+1) - s(k+1)
            if scores[ks[k]] >= scores[ks[k+1]] - self.s[ks[k+1]]
        ]
        # Find the smallest k such that "Gap(k) >= Gap(k+1) - s(k+1)"
        if selected_k_tmp:
            selected_k = int(np.amin(selected_k_tmp))
        else:
            selected_k = None
        return selected_k

    def get_cvi_kwargs(
        self,
        X_clus: np.ndarray = None,
        clusterings_t: Dict[int, List] = None,
        n_clusters: int = None,
        cvi_kwargs: dict = {}
    ) -> dict:
        """
        Get the kwargs parameters specific to Gap statistic.

        Gap statistic has the following additional parameters:

        - `k` (int): the current number of clusters.
        - `B` (int): the number of uniform samples drawn.
        - `rng` (Generator): the random generator used to sample the
          reference datasets.
        - `zero_type` (str): determines how to parametrize the uniform
          distribution of the reference datasets. Possible options:

          - `"bounds"`: same bounds as the original data.
          - `"pca"`: box aligned with the principal components of the
            original data (method (b) in [Gap]_).
          - `"variance"`: same mean and variance as the original data.

        - `return_s` (bool): determines whether the s value should also
          be returned
        - `model`, `fit_predict_kw`, `model_class_kw`: the clustering
          method given at init.

        Parameters
        ----------
        X_clus : np.ndarray, shape ``(N, d*w_t)`` or ``(N, w_t, d)``,
        optional
            Dataset to cluster (already processed), by default None
        clusterings_t : Dict[int, List], optional
            All the clusterings computed for the provided :math:`k`
            range. Having an overview of the clusterings can be needed
            in some CVI such as the Hartigan index. By default None.
        n_clusters : int, optional
            Current number of clusters considered, by default None
        cvi_kwargs : dict, optional
            Pre-defined kwargs, typically the metric to use when
            computing the CVI values, by default {}

        Returns
        -------
        dict
            The dictionary of kwargs necessary to compute the CVI.
        """
        cvi_kw = {"B" : 10, **self.reference_model}
        cvi_kw["k"] = n_clusters
        cvi_kw["rng"] = self.rng
        if self.cvi_type == "original":
            cvi_kw["return_s"] = True
        cvi_kw.update(cvi_kwargs)
        if "zero_type" not in cvi_kw or cvi_kw["zero_type"] == None:
            if len(X_clus) > 100:
                cvi_kw["zero_type"] = "variance"
            else:
                cvi_kw["zero_type"] = "bounds"
        return cvi_kw

    def __call__(
        self,
        X: np.ndarray,
        clustering: List[List[int]],
        cvi_kwargs: dict = {}
    ) -> float:
        """
        Computes the CVI value of the clustering.

        If `cvi_type=original`, then an attribute `s[k]` is computed,
        corresponding to the std around the CVI value (with `k` being
        the number of clusters).

        Parameters
        ----------
    X : np.ndarray
        Dataset of shape ``(N, d*w_t)`` or ``(N, w_t, d)``.
        clustering : List[List[int]]
            List of clusters.
        cvi_kwargs : dict, optional
            Kwargs specific for the CVI, by default {}

        Returns
        -------
        float
            The Gap statistic value. When called internally with
            ``return_s=True``, the base implementation also provides the
            corresponding standard-deviation term.

        Raises
        ------
        InvalidKError
            If the CVI has been called with an incompatible number of
            clusters. Note that most CVIs don't accept the case
            :math:`k=0`
        """
        # Already warned at init, not once per k
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", NO_REFERENCE_MODEL_MSG)
            if self.cvi_type == "original":
                gap, s =  super().__call__(X, clustering, cvi_kwargs)
                k = cvi_kwargs["k"]
                self.s[k] = s
                return gap
            else:
                return super().__call__(X, clustering, cvi_kwargs)

    def __str__(self) -> str:
        return 'GapStatistic_{}'.format(self.cvi_type)

class Silhouette(CVI):
    """
    The Silhouette score. [Silhouette]_

    This index is absolute, bounded in :math:`[-1, 1]` range and has to
    be maximised.

    Possible `cvi_type` values: "absolute".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "absolute".
    """

    cvi_types: List[str] = ["absolute"]

    def __init__(
        self,
        cvi_type: str = "absolute",
    ) -> None:
        super().__init__(
            cvi_function=silhouette,
            maximise=True,
            improve=None,
            cvi_type=cvi_type,
            k_as_main_param=False,
            k_condition= lambda k: (k>=2)
        )

    def __str__(self) -> str:
        return 'Silhouette'

class ScoreFunction(CVI):
    """
    The Score function. [SF]_

    Two published versions of the index are available via
    ``paper_year``: 2007 (Saitta et al., "A Bounded Index for Cluster
    Validity") and 2008 (Saitta et al., "A Comprehensive Validity Index
    for Clustering"). The version determines both the formula used by
    :func:`pycvi.cvi_func.score_function` and the empirical rule used to
    detect the single-cluster case.

    This index has to be maximised to find the best clustering, but the
    original papers add special cases:

    - if the score always increases, then the number :math:`k = 1` is
      chosen.
    - if a maximum is found, outside the extreme :math:`k` values, then
      the argument of this maximum is chosen.
    - k = 1 is also chosen if the empirical single-cluster condition
      holds:
      - 2007 (Eq. 9): (SF2 - SF1) * d <= eps, with eps = 0.2 by
        default (d being the dimensionality of the data).
      - 2008 (Eq. 16): SF1 / SF2 >= eps, with eps = 0.6 by default.

      Both thresholds are empirical: the 2008 paper gives eps ~= 0.6.
      They can be changed with ``single_cluster_threshold``.

    The absolute case can also be chosen (i.e. special case are
    ignored).

    Possible `cvi_type` values: "absolute", or "original".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "original".
    paper_year : int, optional
        Version of the index to use, ``2007`` or ``2008``. By default
        ``2008``. It overrides any ``paper_year`` given in
        ``cvi_kwargs``, so that the score and the selection rule always
        come from the same paper.
    single_cluster_threshold : float, optional
        Threshold eps of the empirical single-cluster
        condition. By default ``None``, which uses the value from the
        paper selected by ``paper_year``: ``0.2`` for 2007 and ``0.6``
        for 2008.

    Raises
    ------
    ValueError
        If ``paper_year`` is not ``2007`` or ``2008``, or if
        ``single_cluster_threshold`` is not a non-negative number.
    """

    cvi_types: List[str] = ["absolute", "original"]

    def __init__(
        self,
        cvi_type: str = "original",
        paper_year: int = 2008,
        single_cluster_threshold: Optional[float] = None,
    ) -> None:
        if paper_year not in (2007, 2008):
            raise ValueError(
                f"paper_year must be 2007 or 2008, got {paper_year!r}."
            )
        if single_cluster_threshold is None:
            single_cluster_threshold = 0.2 if paper_year == 2007 else 0.6
        elif not single_cluster_threshold >= 0:
            raise ValueError(
                "single_cluster_threshold must be a non-negative number, "
                f"got {single_cluster_threshold!r}."
            )
        self.paper_year = paper_year
        self.single_cluster_threshold = float(single_cluster_threshold)
        super().__init__(
            cvi_function=score_function,
            maximise=True,
            improve=None,
            cvi_type=cvi_type,
            k_as_main_param=False,
            criterion_function=self._f_criterion,
            k_condition= lambda k: (k>=1)
        )


    def _single_cluster(
        self,
        scores: Dict[Union[int, str], Optional[float]],
    ) -> bool:
        """
        Helper method to decide whether we should select k=1 based on
        the empirical single-cluster condition
        """
        sf1 = scores.get(1)
        sf2 = scores.get(2)
        if sf1 is None or sf2 is None:
            return False
        eps = self.single_cluster_threshold
        if self.paper_year == 2007:
            # Saitta 2007, Eq. 9: more than one cluster if
            # (SF2 - SF1) * d > eps (eps = 0.2 in the paper)
            return (sf2 - sf1) * self.d <= eps
        # Saitta 2008, Eq. 16: single cluster if SF1 / SF2 >= eps
        # (eps ~= 0.6 in the paper); (written as a product so that
        # it cannot divide by zero when SF is 0)
        return sf1 >= eps * sf2

    def _f_criterion(
        self,
        scores: Dict[Union[int, str], Optional[float]],
    ) -> Optional[Union[int, str]]:
        # General case first
        best_id = self.criterion(scores, cvi_type="absolute")

        # if k is main parameter, can use the more subtle selection rules
        if all(isinstance(k, int) for k, s in scores.items()):
            # If score always increases, then choose k=1
            if best_id == max(scores):
                best_id = 1
            # Check whether the k=1 empirical rule is satisfied
            if self._single_cluster(scores):
                best_id = 1
        return best_id

    def get_cvi_kwargs(
        self,
        X_clus: np.ndarray = None,
        clusterings_t: Dict[int, List] = None,
        n_clusters: int = None,
        cvi_kwargs: dict = {}
    ) -> dict:
        """
        Get the kwargs parameters specific to Score Function.

        Score Function has no additional parameters, but :math:`k` is used to distinguish between the case :math:`k=0` and :math:`k=1`, to make sure that the case :math:`k=0` is never computed.

        Parameters
        ----------
        X_clus : np.ndarray, shape ``(N, d*w_t)`` or ``(N, w_t, d)``,
        optional
            Dataset to cluster (already processed), by default None
        clusterings_t : Dict[int, List], optional
            All the clusterings computed for the provided :math:`k`
            range. Having an overview of the clusterings can be needed
            in some CVI such as the Hartigan index. By default None.
        n_clusters : int, optional
            Current number of clusters considered, by default None
        cvi_kwargs : dict, optional
            Kwargs specific for the CVI, by default {}. Please see the documentation of each CVI for more information, notably the functional API of each CVI in :mod:`pycvi.cvi_func` module.

            In particular, all CVI functions accept a ``dist_kwargs``
            and a ``avg_kwargs`` parameter that can be used to specify
            the parameters of the distance and averaging functions
            respectively. used to compute pairwise distances between
            datapoints.

            - See :func:`pycvi.dist.f_pdist` and
              :func:`pycvi.dist.f_cdist` for more information on
              available parameters and distances options.
            - See :func:`pycvi.cluster.compute_center` and
              :func:`pycvi.cluster.compute_centers` for more information
              on available parameters and averaging options.

        Returns
        -------
        dict
            The dictionary of kwargs necessary to compute the CVI.
        """
        cvi_kw = {}
        cvi_kw["k"] = n_clusters
        cvi_kw.update(cvi_kwargs)

        # Force the instance's version so that the score and the
        # selection criterion always come from the same paper
        cvi_kw["paper_year"] = self.paper_year
        return cvi_kw

    def __str__(self) -> str:
        return 'ScoreFunction'

class MaulikBandyopadhyay(CVI):
    """
    The Maulik-Bandyopadhyay index. [MB]_

    Originally, this index is absolute and has to be maximised to find
    the best :math:`k`.

    A monotonous approach can also be taken.

    Possible `cvi_type` values: "monotonous", or "absolute".

    Note that the case :math:`k=1` always returns 0.

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "absolute".
    """

    cvi_types: List[str] = ["absolute", "monotonous"]

    def __init__(self, cvi_type: str = "absolute") -> None:
        super().__init__(
            cvi_function=MB,
            maximise=True,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=not bool(cvi_type == "absolute"),
            k_condition= lambda k: (k>=1)
        )

    def get_cvi_kwargs(
        self,
        X_clus: np.ndarray = None,
        clusterings_t: Dict[int, List] = None,
        n_clusters: int = None,
        cvi_kwargs: dict = {}
    ) -> dict:
        """Get kwargs parameters specific to Maulik-Bandyopadhyay index.

        Parameters
        ----------
        X_clus : np.ndarray, optional
            Dataset to cluster (already processed), by default None.
        clusterings_t : dict[int, list], optional
            All the clusterings computed for the provided k range, by default None.
        n_clusters : int, optional
            Current number of clusters considered, by default None.
        cvi_kwargs : dict, optional
            Kwargs specific for the CVI, by default {}. Please see the documentation of each CVI for more information, notably the functional API of each CVI in :mod:`pycvi.cvi_func` module.

            In particular, all CVI functions accept a ``dist_kwargs``
            and a ``avg_kwargs`` parameter that can be used to specify
            the parameters of the distance and averaging functions
            respectively. used to compute pairwise distances between
            datapoints.

            - See :func:`pycvi.dist.f_pdist` and
              :func:`pycvi.dist.f_cdist` for more information on
              available parameters and distances options.
            - See :func:`pycvi.cluster.compute_center` and
              :func:`pycvi.cluster.compute_centers` for more information
              on available parameters and averaging options.

        Returns
        -------
        dict
            The dictionary of kwargs necessary to compute the CVI.
        """
        cvi_kw = {"p" : 2}
        cvi_kw["k"] = n_clusters
        cvi_kw.update(cvi_kwargs)
        return cvi_kw

    def __str__(self) -> str:
        return f'MaulikBandyopadhyay_{self.cvi_type}'

class SD(CVI):
    """
    The SD index. [SD]_

    This index is absolute and has to be minimised to find the best
    :math:`k`.

    Note that if two clusters have equal centroids, then `SD = inf`
    which means that this clustering is irrelevant, which works as
    intended (even though two clusters could be well separated and still
    have equal centroids, as in the case of two concentric circles).

    The case :math:`k=1` is not possible.

    Possible `cvi_type` values: "absolute".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "absolute".
    """

    cvi_types: List[str] = ["absolute"]

    def __init__(self, cvi_type: str = "absolute") -> None:
        super().__init__(
            cvi_function=SD_index,
            maximise=False,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=False,
            k_condition= lambda k: (k>=2)
        )

    def get_cvi_kwargs(
        self,
        X_clus: np.ndarray = None,
        clusterings_t: Dict[int, List] = None,
        n_clusters: int = None,
        cvi_kwargs: dict = {}
    ) -> dict:
        """Get kwargs parameters specific to SD index.

        Parameters
        ----------
        X_clus : np.ndarray, optional
            Dataset to cluster (already processed), by default None.
        clusterings_t : dict[int, list], optional
            All the clusterings computed for the provided k range, by default None.
        n_clusters : int, optional
            Current number of clusters considered, by default None.
        cvi_kwargs : dict, optional
            Kwargs specific for the CVI, by default {}. Please see the documentation of each CVI for more information, notably the functional API of each CVI in :mod:`pycvi.cvi_func` module.

            In particular, all CVI functions accept a ``dist_kwargs``
            and a ``avg_kwargs`` parameter that can be used to specify
            the parameters of the distance and averaging functions
            respectively. used to compute pairwise distances between
            datapoints.

            - See :func:`pycvi.dist.f_pdist` and
              :func:`pycvi.dist.f_cdist` for more information on
              available parameters and distances options.
            - See :func:`pycvi.cluster.compute_center` and
              :func:`pycvi.cluster.compute_centers` for more information
              on available parameters and averaging options.

        Returns
        -------
        dict
            The dictionary of kwargs necessary to compute the CVI.
        """
        cvi_kw = {"alpha" : None}
        cvi_kw.update(cvi_kwargs)
        return cvi_kw

    def __str__(self) -> str:
        return 'SD'

class SDbw(CVI):
    """
    The SDbw index. [SDbw]_

    This index is absolute and has to be minimised to find the best
    :math:`k`.

    Note that if two clusters have all datapoints further away to
    their respective centroids than what is called in the original
    paper "the average standard deviation of clusters", then `SDbw =
    inf`, which means that this clustering is irrelevant, which
    works as intended.

    The case :math:`k=1` is not possible.

    Possible `cvi_type` values: "absolute".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "absolute".
    """

    cvi_types: List[str] = ["absolute"]

    def __init__(self, cvi_type: str = "absolute") -> None:
        super().__init__(
            cvi_function=SDbw_index,
            maximise=False,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=False,
            k_condition= lambda k: (k>=2)
        )

    def __str__(self) -> str:
        return 'SDbw'

class Dunn(CVI):
    """
    The Dunn index. [Dunn]_

    This index is absolute and has to be maximised to find the best
    :math:`k`.

    The case :math:`k=1` is not possible.

    Possible `cvi_type` values: "absolute".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "absolute".
    """

    cvi_types: List[str] = ["absolute"]

    def __init__(self, cvi_type: str = "absolute") -> None:
        super().__init__(
            cvi_function=dunn,
            maximise=True,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=False,
            k_condition= lambda k: (k>=2)
        )

    def __str__(self) -> str:
        return 'Dunn'

class XB(CVI):
    """
    The Xie-Beni index. [XB]_

    This index is absolute and has to be minimised to find the best
    :math:`k`.

    The case :math:`k=1` is not possible.

    Possible `cvi_type` values: "absolute".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "absolute".
    """

    cvi_types: List[str] = ["absolute"]

    def __init__(self, cvi_type: str = "absolute") -> None:
        """
        The case k=1 is not possible.
        """
        super().__init__(
            cvi_function=xie_beni,
            maximise=False,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=False,
            k_condition= lambda k: (k>=2)
        )

    def __str__(self) -> str:
        return 'XB'

class XBStar(CVI):
    """
    The Xie-Beni* index. [XB*]_

    This index is absolute and has to be minimised to find the best
    :math:`k`.

    The case :math:`k=1` is not possible.

    Possible `cvi_type` values: "absolute".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "absolute".
    """

    cvi_types: List[str] = ["absolute"]

    def __init__(self, cvi_type: str = "absolute") -> None:
        super().__init__(
            cvi_function=xie_beni_star,
            maximise=False,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=False,
            k_condition= lambda k: (k>=2)
        )

    def __str__(self) -> str:
        return 'XB_star'

class DB(CVI):
    """
    The Davies-Bouldin index. [DB]_

    This index is absolute and has to be minimised to find the best
    :math:`k`.

    The case :math:`k=1` is not possible.

    Possible `cvi_type` values: "absolute".

    Parameters
    ----------
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "absolute".
    """

    cvi_types: List[str] = ["absolute"]

    def __init__(self, cvi_type: str = "absolute") -> None:
        """
        The case k=1 is not possible.
        """
        super().__init__(
            cvi_function=davies_bouldin,
            maximise=False,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=False,
            k_condition= lambda k: (k>=2)
        )

    def __str__(self) -> str:
        return 'DB'

class Inertia(CVI):
    """
    The inertia of a clustering.

    This index is monotonous and smaller values are considered
    better.

    Possible `cvi_type` values: "monotonous".

    Parameters
    ----------
    reduction : str, optional
        Determines how to combine the inertia values of each cluster to
        compute the inertia of the whole clustering, by default "sum".
        Available options: `"sum"`, `"mean"`, `"max"`, `"median"`,
        `"min"`, `""`, `None` or a callable. See
        `pycvi.compute_scores.reduce` for more information.
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "monotonous".
    squared : bool, optional
        Whether to sum squared distances to the centroid (classic
        inertia / within-cluster sum of squares) or plain distances, by
        default True. Can also be overridden per call with
        ``cvi_kwargs={"squared": ...}``.
    """

    cvi_types: List[str] = ["monotonous"]
    reductions: List[str] = [
        "sum", "mean", "max", "median", "min", "", None
    ]

    def __init__(
        self,
        reduction: Union[str, callable] = "sum",
        cvi_type: str = "monotonous",
        squared: bool = True,
    ) -> None:

        f_k_condition = lambda k: k>=0

        def cvi_function(X, clusters, reduction=reduction, squared=squared):
            return reduce(_compute_score(
                "list_inertia", X, clusters, dist_kwargs={},
                score_kwargs={"squared": squared},
                ), reduction)

        super().__init__(
            cvi_function=cvi_function,
            maximise=False,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=True,
            k_condition = f_k_condition,
        )

        self.reduction = reduction

    def __str__(self) -> str:
        if hasattr(self, "reduction"):
            return 'Inertia_{}'.format(self.reduction)
        else:
            return 'Inertia'

class Diameter(CVI):
    """
    The Diameter of a clustering.

    This index is monotonous and and smaller values are considered
    better.

    Possible `cvi_type` values: "monotonous".

    Parameters
    ----------
    reduction : str, optional
        Determines how to combine the diameter values of each cluster to
        compute the diameter of the whole clustering, by default "sum".
        Available options: `"sum"`, `"mean"`, `"max"`, `"median"`,
        `"min"`, `""`, `None` or a callable. See
        `pycvi.compute_scores.reduce` for more information.
    cvi_type : str, optional
        Determines how the index should be interpreted, when selecting
        the best clustering, by default "monotonous".
    """

    cvi_types: List[str] = ["monotonous"]
    reductions: List[str] = [
        "sum", "mean", "max", "median", "min", "", None
    ]

    def __init__(
        self,
        reduction: Union[str, callable] = "max",
        cvi_type: str = "monotonous",
    ) -> None:

        f_k_condition = lambda k: k>=0

        def cvi_function(X, clusters, reduction=reduction):
            return reduce(_compute_score(
                "list_diameter", X, clusters, dist_kwargs={}, score_kwargs={}
                ), reduction)

        super().__init__(
            cvi_function=cvi_function,
            maximise=False,
            improve=True,
            cvi_type=cvi_type,
            k_as_main_param=True,
            k_condition = f_k_condition,
        )

        self.reduction = reduction

    def __str__(self) -> str:
        return 'Diameter_{}'.format(self.reduction)

CVIs = [
    Hartigan,
    CalinskiHarabasz,
    GapStatistic,
    Silhouette,
    ScoreFunction,
    MaulikBandyopadhyay,
    SD,
    SDbw,
    Dunn,
    XB,
    XBStar,
    DB,
    Inertia,
    Diameter,
]
"""
List of available CVI in PyCVI, as `pycvi.cvi` classes.

- Hartigan: :class:`pycvi.cvi.Hartigan`
- CalinskiHarabasz: :class:`pycvi.cvi.CalinskiHarabasz`
- GapStatistic: :class:`pycvi.cvi.GapStatistic`
- Silhouette: :class:`pycvi.cvi.Silhouette`
- ScoreFunction: :class:`pycvi.cvi.ScoreFunction`
- MaulikBandyopadhyay: :class:`pycvi.cvi.MaulikBandyopadhyay`
- SD: :class:`pycvi.cvi.SD`
- SDbw: :class:`pycvi.cvi.SDbw`
- Dunn: :class:`pycvi.cvi.Dunn`
- XB: :class:`pycvi.cvi.XB`
- XBStar: :class:`pycvi.cvi.XBStar`
- DB: :class:`pycvi.cvi.DB`
- Inertia: :class:`pycvi.cvi.Inertia`
- Diameter: :class:`pycvi.cvi.Diameter`
"""