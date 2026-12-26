"""Prolate spheroidal wave function psi_0^c on [-1,1], its Fourier transform, and the ESP split.

chi(x) = psi_0^c(x) / int_{-1}^{1} psi_0^c        (even, unit mass, supported on [-1,1])
g(s)   = int_{-s}^{s} chi                          (0 at s=0, 1 for s>=1)
1/r    = (1-g(r/rc))/r   [short range, zero past rc]  +  g(r/rc)/r   [long range, smooth]
The long-range part is the potential of a radial charge whose 3D Fourier transform is chi's 1D
transform: 4 pi / k^2 * chihat(k rc).  chihat is concentrated on |k rc| <= c.
"""
import numpy as np
from scipy.special import pro_ang1
from numpy.polynomial.legendre import leggauss

def psi0_exact(c, x):
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    m = np.abs(x) < 1
    out[m] = pro_ang1(0, 0, c, x[m])[0]
    out[np.isnan(x)] = np.nan
    return out

_fits = {}
def psi0_poly(c, deg=22):
    """psi_0^c on [-1,1] as a polynomial in u = x^2 (it is even): coefficients, lowest first, fitted on Chebyshev
    nodes in u. The form the CUDA kernels evaluate (Horner in u)."""
    key = (float(c), int(deg))
    if key not in _fits:
        u = 0.5*(1 - np.cos(np.pi*(np.arange(400) + 0.5)/400))
        y = psi0_exact(c, np.sqrt(u)*0.9999999999)
        _fits[key] = np.polynomial.chebyshev.Chebyshev.fit(u, y, deg, domain=[0, 1]).convert(kind=np.polynomial.Polynomial).coef
    return _fits[key]

def psi0(c, x):
    x = np.asarray(x, float)
    u = x*x
    val = np.where(u < 1, np.polynomial.polynomial.polyval(np.minimum(u, 1), psi0_poly(c)), 0.0)
    return np.where(np.isnan(x), np.nan, val)

class Prolate:
    """chi, g, and chihat for shape parameter c, by Gauss-Legendre quadrature on [-1,1]."""
    def __init__(self, c, nq=200):
        self.c = c
        t, w = leggauss(nq)
        self.t, self.w = t, w
        p = psi0(c, t)
        self.mass = (w * p).sum()
        self.pt = p / self.mass           # chi at the nodes
    def chi(self, x):
        return psi0(self.c, x) / self.mass
    def g(self, s):
        """int_{-s}^{s} chi, s >= 0: the fit integrated term by term (2 sum a_k s^(2k+1)/(2k+1) / mass)"""
        s = np.minimum(np.abs(np.asarray(s, float)), 1.0)
        a = psi0_poly(self.c); k = np.arange(len(a))
        return 2*s*np.polynomial.polynomial.polyval(s*s, a/(2*k + 1))/self.mass
    def dpsi(self, x):
        """d psi_0^c / dx = 2x sum k a_k x^(2k-2), zero outside [-1,1]"""
        x = np.asarray(x, float); u = x*x; a = psi0_poly(self.c); k = np.arange(1, len(a))
        val = np.where(u < 1, 2*x*np.polynomial.polynomial.polyval(np.minimum(u, 1), k*a[1:]), 0.0)
        return np.where(np.isnan(x), np.nan, val)
    def chihat(self, k):
        """int chi(x) e^{-ikx} dx (real, even)"""
        k = np.asarray(k, float)
        return (self.w * self.pt * np.cos(np.multiply.outer(k, self.t))).sum(-1)

def shape_for(eps):
    """c with psi0^c(1)/psi0^c(0) = eps (the paper's rule for the local truncation)."""
    from scipy.optimize import brentq
    f = lambda c: np.log(pro_ang1(0, 0, c, 0.999999)[0] / pro_ang1(0, 0, c, 0.0)[0]) - np.log(eps)
    return brentq(f, 1.0, 60.0)
