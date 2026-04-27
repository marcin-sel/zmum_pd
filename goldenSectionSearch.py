import numpy as np


def GoldenSectionSearch(g, alpha_min=0, alpha_max=1, n_iter=100):
    """
    Wejscie:
    g -- funkcja jednej zmiennej, ktora chcemy zminimalizowac
    [alpha_min, alpha_max] -- przedzial w ktorym szukamy minimum funkcji g
    n_iter -- max liczba iteracji algorytmu dajaca dokladnosc

    Wyjscie:
    alpha_star takie, ze g(alpha_star) jest w przeblizeniu najmniejsze
    """
    assert n_iter >= 2, "Liczba iteracji musi być co najmniej 2"
    assert alpha_min < alpha_max, "alpha_min musi być mniejsze od alpha_max"

    a, b = alpha_min, alpha_max
    r = (np.sqrt(5) - 1) / 2
    lambda_1 = a + r**2 * (b - a)
    lambda_2 = b - r**2 * (b - a)
    g1, g2 = g(lambda_1), g(lambda_2)

    for k in range(1, n_iter):
        if g1 >= g2:
            a = lambda_1
            lambda_1 = lambda_2
            lambda_2 = b - r**2 * (b - a)
            g1 = g2
            g2 = g(lambda_2)
        else:
            b = lambda_2
            lambda_2 = lambda_1
            lambda_1 = a + r**2 * (b - a)
            g2 = g1
            g1 = g(lambda_1)

    alpha_star = 0.5 * (a + b)
    return alpha_star
