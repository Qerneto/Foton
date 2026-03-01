import numpy as np

def compute_glcm(image, distance = 1,symmetric = True):
    L = 256
    glcm = np.zeros((L,L),dtype=np.float64)
    H,W = image.shape

    for i in range(H):
        for j in range(W-distance):
            p1 = image[i,j]
            p2 = image[i,j+distance]
            glcm[p1,p2] += 1

            if symmetric:
                glcm[p2,p1] += 1

    if glcm.sum()>0:
        glcm /= glcm.sum()
    return glcm

def sum_of_squares_feature(image):
    glcm = compute_glcm(image,)

    L = 256
    i_values = np.arange(L)
    mu = np.sum(i_values[:, None] * glcm)  # μ = среднее по i (суммируем по j)

    # sum of squares = sum((i - μ)^2 * P(i,j))
    ss = np.sum(((i_values[:, None] - mu) ** 2) * glcm, axis=0)

    # Чтобы добавить как канал к изображению, создаём карту того же размера
    haralick_map = np.full_like(image, fill_value=ss.mean(), dtype=np.float32)
    return haralick_map