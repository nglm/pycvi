"""
PyCVI exceptions.
"""

class EmptyClusterError(ValueError):
    """
    The clustering algorithm didn't converge.

    As a result of not converging, some clusters are empty resulting
    in the absence of clustering.
    """
    pass

class ShapeError(ValueError):
    """
    The given data doesn't have the right shape.

    The acceptable input shapes are: `(N,)` or `(N, d)` or `(N, T, d)`.
    """
    pass

class InvalidScoreError(ValueError):
    """
    The score given is not among the implemented scores.

    Either because its reduction was not implemented or because its main
    function was not implemented.
    """
    pass

class ScoreError(ValueError):
    """
    The score given is invalid, probably because it is `None`.
    """
    pass

class InvalidKError(ValueError):
    """
    The CVI was called with an incompatible number of clusters.
    """
    pass

class SelectionError(ValueError):
    """
    The CVI couldn't select the best clustering.

    This is probably because the CVI values given are all `None` or
    `NaN` or all equal.
    """
    pass

class IncompatibleCVIError(ValueError):
    """
    The CVI is not compatible with the clustering method used or the CVI
    values, probably because the CVI is monotonous and the CVI values
    were computed with on clusterings that did not have increasing and
    contiguous number of clusters, or because the CVI relies on k being
    the main parameter, but was given a clustering method that does not
    have k as the main parameter.
    """
    pass