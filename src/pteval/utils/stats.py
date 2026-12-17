from __future__ import annotations

import math
from typing import Any, Iterable, Iterator, List


def flatten_iter(nested_list: Iterable[Any]) -> Iterator[Any]:
    r"""
    Flattens a nested list into a single flat iterator.

    This function takes a nested list (or tuple, or set) of arbitrary depth and yields
    each item in a flat order.

    Args:
        nested_list (Iterable): A (possibly nested) iterable of items.

    Yields:
        Any: The items contained within the nested iterable, in order.

    Examples:
        >>> list(flatten_iter([[1, 2, [3, 4]], [5, [6, 7]], 8]))
        [1, 2, 3, 4, 5, 6, 7, 8]
    """
    for item in nested_list:
        if isinstance(item, (list, set, tuple)):
            yield from flatten_iter(item)
        else:
            yield item

def remove_outliers(data: list, threshold: float = 3) -> List:
    """Remove outliers from values by z-score.

    Args:
        data (list): Numeric values, such as inference times.
        threshold (float, optional): Absolute z-score limit. Defaults to ``3``.

    Returns:
        List: Finite values with ``abs(z) < threshold``. Non-finite values
        (NaN and inf) are excluded first. Returns a copy of ``data`` if it is
        empty, has no finite values, has zero deviation, or all values are
        outliers.
    """
    if not data:
        return []
    finite_data = [x for x in data if math.isfinite(x)]
    if not finite_data:
        return list(data)

    mean = sum(finite_data)/len(finite_data)
    var = sum((x-mean)**2 for x in finite_data)/len(finite_data)
    std_dev = var**0.5

    if std_dev == 0: # if there is no outliers
        return list(finite_data)

    z_scores = [(x - mean) / std_dev for x in finite_data]
    filtered_data = [x for x, z in zip(finite_data, z_scores) if abs(z) < threshold]
    return filtered_data if filtered_data else list(finite_data)
