"""Apply a locked reassignment after the archived Matched solver and before sampling."""
import numpy as np


def assigned_weights(weights, cache, frame):
    order = cache["order"]
    np.testing.assert_array_equal(cache["img_ids"], frame.img_id)
    np.testing.assert_array_equal(cache["group_id"], frame.group_id)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(weights)))
    strata = cache["group_id"] if cache["arm"] == "B" else cache["y_train"]
    np.testing.assert_array_equal(strata[order], strata)
    np.testing.assert_allclose(weights / weights.sum(), cache["original_p"], rtol=1e-10, atol=1e-15)
    assigned = weights[order]
    np.testing.assert_allclose(assigned / assigned.sum(), cache["p"], rtol=1e-10, atol=1e-15)
    return assigned
