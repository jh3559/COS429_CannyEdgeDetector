import cv2 
import numpy as np

def filteredGradient(im, sigma):
    # Computes the smoothed horizontal and vertical gradient images for a given
    # input image and standard deviation. The convolution operation should use
    # the default border handling provided by cv2.
    #
    # im: 2D float32 array with shape (height, width). The input image.
    # sigma: double. The standard deviation of the gaussian blur kernel.

    # Returns:
    # Fx: 2D double array with shape (height, width). The horizontal
    #     gradients.
    # Fy: 2D double array with shape (height, width). The vertical
    #     gradients.
    ksize = int(np.ceil(3 * sigma))
    x = np.arange(-ksize, ksize + 1)

    # horizontal Gaussian filter
    gaussian = np.exp(-(x**2) / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)
    gaussian = np.expand_dims(gaussian, 0)

    # horizontal 1st derivative filter
    first_der = -x * np.exp(-(x**2) / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma**3)
    first_der = np.expand_dims(first_der, 0)
   
    # vertical smoothing and horizontal derivative
    Fx = cv2.filter2D(im, ddepth = -1, kernel = gaussian.T)
    Fx = cv2.filter2D(Fx, ddepth = -1, kernel = first_der)

    # horizontal smoothing and vertical derivative
    Fy = cv2.filter2D(im, ddepth = -1, kernel = gaussian)
    Fy = cv2.filter2D(Fy, ddepth = -1, kernel = first_der.T)
    return Fx, Fy


def edgeStrengthAndOrientation(Fx, Fy):
    # Given horizontal and vertical gradients for an image, computes the edge
    # strength and orientation images.
    #
    # Fx: 2D double array with shape (height, width). The horizontal gradients.
    # Fy: 2D double array with shape (height, width). The vertical gradients.

    #  Returns:
    # F: 2D double array with shape (height, width). The edge strength
    #        image.
    # D: 2D double array with shape (height, width). The edge orientation
    #        image.
    F = np.sqrt(Fx * Fx + Fy * Fy)
    D = np.arctan2(Fy, Fx)
    return F, D


def suppression(F, D):
    # Runs nonmaximum suppression to create a thinned edge image.
    #
    # F: 2D double array with shape (height, width). The edge strength values
    #    for the input image.
    # D: 2D double array with shape (height, width). The edge orientation
    #    values for the input image.

    # Returns:
    # I: 2D double array with shape (height, width). The output thinned
    #        edge image.

    height, width = F.shape
    I = np.zeros_like(F)
    # 0-padding around f to handle edge pixels
    Fp = np.pad(F, pad_width=1, mode='constant', constant_values=0)
    angles = np.array([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])

    for i in range(0, height):
        for j in range(0, width):
            # find most aligned angle
            diff = angles - D[i, j]
            angle_index = np.argmin(diff * diff)
    
            # compare with neighboring pixels along the edge direction
            if angle_index == 0 or angle_index == 4:
                if Fp[i + 1, j + 1] >= Fp[i + 1, j + 2] and Fp[i + 1, j + 1] >= Fp[i + 1, j]:
                    I[i, j] = Fp[i + 1, j + 1]
            elif angle_index == 1:
                if Fp[i + 1, j + 1] >= Fp[i + 2, j] and Fp[i + 1, j + 1] >= Fp[i, j + 2]:
                    I[i, j] = Fp[i + 1, j + 1]
            elif angle_index == 2:
                if Fp[i + 1, j + 1] >= Fp[i + 2, j + 1] and Fp[i + 1, j + 1] >= Fp[i , j + 1]:
                    I[i, j] = Fp[i + 1, j + 1]
            elif angle_index == 3:
                if Fp[i + 1, j + 1] >= Fp[i, j] and Fp[i + 1, j + 1] >= Fp[i + 2, j + 2]:
                    I[i, j] = Fp[i + 1, j + 1]
    return I


def hysteresisThresholding(I, D, tL, tH):
    # Runs hysteresis thresholding on the input image.

    # I: 2D double array with shape (height, width). The input's edge image
    #    after thinning with nonmaximum suppression.
    # D: 2D double array with shape (height, width). The edge orientation
    #    image.
    # tL: double. The low threshold for detection.
    # tH: double. The high threshold for detection.

    # Returns:
    # edgeMap: 2D binary array with shape (height, width). Output edge map,
    #          where edges are 1 and other pixels are 0. 

    normalized_I = I / np.max(I)
    strong_edges = (normalized_I > tH)
    strong_coords = np.where(strong_edges)
    edge_map = np.zeros_like(normalized_I)
    visited = np.zeros_like(normalized_I, dtype=bool)

    # helper function facilitating edge completion
    def dfs(i, j):
        if i < 0 or i >= I.shape[0] or j < 0 or j >= I.shape[1]:
            return
        elif visited[i, j]:
            return
        elif normalized_I[i, j] < tL:
            return

        visited[i, j] = True
        edge_map[i, j] = 1

        # find most aligned angle
        angles = np.array([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi])
        diff = angles - D[i, j]
        angle_index = np.argmin(diff * diff)
        
        # recursively search for neighboring along angle
        if angle_index == 0 or angle_index == 4:
            dfs(i, j + 1)
            dfs(i, j - 1)
        elif angle_index == 1:
            dfs(i - 1, j + 1)
            dfs(i + 1, j - 1)
        elif angle_index == 2:
            dfs(i - 1, j)
            dfs(i + 1, j)
        elif angle_index == 3:
            dfs(i - 1, j - 1)
            dfs(i + 1, j + 1)

    # complete edges for every strong edge pt
    for i in range(len(strong_coords[0])):
        x = strong_coords[0][i]
        y = strong_coords[1][i]
        dfs(x, y)

    return edge_map.astype(np.float64)

def cannyEdgeDetection(im, sigma, tL, tH):
    # Runs the canny edge detector on the input image. This function should
    # not duplicate your implementations of the edge detector components. It
    # should just call the provided helper functions, which you fill in.
    #
    # IMPORTANT: We have broken up the code this way so that you can get
    # better partial credit if there is a bug in the implementation. Make sure
    # that all of the work the algorithm does is in the proper helper
    # functions, and do not change any of the provided interfaces. You
    # shouldn't need to create any new .py files, unless they are for testing
    # these provided functions.
    # 
    # im: 2D double array with shape (height, width). The input image.
    # sigma: double. The standard deviation of the gaussian blur kernel.
    # tL: double. The low threshold for detection.
    # tH: double. The high threshold for detection.

    # Returns:
    # edgeMap: 2D binary image of shape (height, width). Output edge map,
    #          where edges are 1 and other pixels are 0.
    Fx, Fy = filteredGradient(im, sigma)
    F, D = edgeStrengthAndOrientation(Fx, Fy)
    I = suppression(F, D)
    edgeMap = hysteresisThresholding(I, D, tL, tH)
    return edgeMap
