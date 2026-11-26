import numpy as np

def overlapping_max_pool2d(x: np.ndarray, kernel_size: int = 3, stride: int = 2) -> np.ndarray:
    """
    Applies overlapping max pooling to a 4D tensor (N, C, H, W).
    Uses ceil mode for output dimensions (allows partial windows at boundaries).

    Args:
        x: Input array of shape (N, C, H, W)
        kernel_size: Size of pooling window (int)
        stride: Stride between pooling windows (int), must be < kernel_size

    Returns:
        A 4D tensor after overlapping pooling with ceil mode.
    """
    N, C, H, W = x.shape

    window_count_w = int(np.ceil((W - kernel_size) / stride) + 1)
    window_count_h = int(np.ceil((H - kernel_size) / stride) + 1)

    output = np.zeros((N, C, window_count_h, window_count_w))

    for w in range(window_count_w):
        for h in range(window_count_w):
            top_left = [h * stride, w * stride]
            bot_right = [min(H, h * stride + kernel_size), min(W, w * stride + kernel_size)]

            window = x[:, :, top_left[0]:bot_right[0], top_left[1]:bot_right[1]]

            maxima = window.max(axis=(2,3))
            output[:, :, h, w] = maxima
    return output