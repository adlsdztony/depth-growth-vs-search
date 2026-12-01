"""Collect the same Tianshou action statistics without quadratic array copies."""
import numpy as np
from tianshou.data.collector import CollectStats, get_stddev_from_dist, to_numpy


class LinearCollectStats(CollectStats):
    """Buffer new rows; materialize the exact native array at refresh."""
    def update_at_step_batch(self, step_batch, refresh_sequence_stats=False):
        self.n_collected_steps += len(step_batch)
        dist = step_batch.dist
        if dist is not None:
            # Detach and preserve each batch's original values, dtype and order.
            chunk = np.atleast_2d(to_numpy(get_stddev_from_dist(dist)))
            chunks = getattr(self, '_std_chunks', None)
            if chunks is None:
                self._std_chunks = chunks = []
            chunks.append(chunk.copy())
        if refresh_sequence_stats:
            self.refresh_std_array_stats()

    def refresh_std_array_stats(self):
        chunks = getattr(self, '_std_chunks', None)
        if chunks:
            if self.pred_dist_std_array is None:
                self.pred_dist_std_array = chunks[0] if len(chunks)==1 else np.concatenate(chunks)
            else:
                self.pred_dist_std_array = np.concatenate([self.pred_dist_std_array, *chunks])
            chunks.clear()
        return super().refresh_std_array_stats()
