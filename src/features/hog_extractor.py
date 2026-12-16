
"""NumPy-based Histogram of Oriented Gradients (HOG) feature extractor."""

import numpy as np


def extract_hog_features(
    images: np.ndarray,
    cell_size: int = 8,
    orientation_bins: int = 9,
    block_cells: int = 2,
) -> np.ndarray:
    """
    Extract HOG features from grayscale images.

    Parameters
    ----------
    images : np.ndarray
        Grayscale images with shape (N, height, width).
        Pixel values can range from 0 to 255 or 0 to 1.
    cell_size : int
        Number of pixels along each cell dimension.
    orientation_bins : int
        Number of unsigned gradient orientation bins.
    block_cells : int
        Number of cells along each block dimension.

    Returns
    -------
    np.ndarray
        HOG feature matrix with shape (N, feature_count).
    """

    images = np.asarray(images, dtype=np.float32)

    if images.ndim == 2:
        images = images[np.newaxis, :, :]

    if images.ndim != 3:
        raise ValueError("Images must have shape (N, height, width).")

    if cell_size <= 0 or orientation_bins <= 0 or block_cells <= 0:
        raise ValueError("HOG parameters must be positive integers.")

    if not np.all(np.isfinite(images)):
        raise ValueError("Images contain invalid numeric values.")

    if images.size == 0:
        raise ValueError("No images were provided.")

    if images.max() > 1.0:
        images = images / 255.0

    sample_count, height, width = images.shape

    if height % cell_size != 0 or width % cell_size != 0:
        raise ValueError("Image dimensions must be divisible by cell_size.")

    cells_y = height // cell_size
    cells_x = width // cell_size

    if cells_y < block_cells or cells_x < block_cells:
        raise ValueError("Image is too small for the selected block size.")

    # Calculate horizontal and vertical image gradients.
    gradient_y, gradient_x = np.gradient(images, axis=(1, 2))

    # Calculate gradient magnitude and unsigned orientation.
    magnitude = np.hypot(gradient_x, gradient_y)
    orientation = np.degrees(
        np.arctan2(gradient_y, gradient_x)
    ) % 180.0

    # Assign every pixel to an orientation bin.
    bin_indices = np.floor(
        orientation * orientation_bins / 180.0
    ).astype(np.int32)

    bin_indices = np.clip(bin_indices, 0, orientation_bins - 1)

    # Build one orientation histogram for every image cell.
    cell_histograms = np.zeros(
        (sample_count, cells_y, cells_x, orientation_bins),
        dtype=np.float32,
    )

    bin_ids = np.arange(orientation_bins)

    for cell_y in range(cells_y):
        y_start = cell_y * cell_size
        y_end = y_start + cell_size

        for cell_x in range(cells_x):
            x_start = cell_x * cell_size
            x_end = x_start + cell_size

            cell_magnitude = magnitude[
                :, y_start:y_end, x_start:x_end
            ]

            cell_bins = bin_indices[
                :, y_start:y_end, x_start:x_end
            ]

            for bin_id in bin_ids:
                cell_histograms[:, cell_y, cell_x, bin_id] = np.sum(
                    cell_magnitude * (cell_bins == bin_id),
                    axis=(1, 2),
                )

    # Normalize overlapping blocks using L2-Hys normalization.
    blocks_y = cells_y - block_cells + 1
    blocks_x = cells_x - block_cells + 1

    features = []

    for block_y in range(blocks_y):
        for block_x in range(blocks_x):
            block = cell_histograms[
                :,
                block_y:block_y + block_cells,
                block_x:block_x + block_cells,
                :,
            ]

            block = block.reshape(sample_count, -1)

            norm = np.sqrt(
                np.sum(block ** 2, axis=1, keepdims=True) + 1e-8
            )

            normalized = block / norm

            # Contrast clipping followed by a second normalization.
            normalized = np.minimum(normalized, 0.2)

            second_norm = np.sqrt(
                np.sum(normalized ** 2, axis=1, keepdims=True) + 1e-8
            )

            normalized = normalized / second_norm

            features.append(normalized)

    return np.concatenate(features, axis=1).astype(np.float32)
