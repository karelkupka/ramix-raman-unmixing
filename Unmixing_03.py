# -*- coding: utf-8 -*-
"""
Created on Thu Jan 30 09:45:02 2025

@author: kupka
"""
import numpy as np
import matplotlib.pyplot as plt
import time
from numpy.linalg import svd

from sklearn.decomposition import FastICA

###############################################################################
#                 1) Reading and Basic PCA + ICA for Initialization           #
###############################################################################

def read_spectral_data(filename):
    """
    Reads a tab-delimited text file containing spectral data SP with shape (L, p),
    where L is the number of spectral bands and p is the number of pixels.
    """
    return np.loadtxt(filename, delimiter='\t')

def pca_reduction(SP, R):
    """
    Performs PCA on SP (L x p) to reduce to R principal components.
    Returns:
        - U_reduced: (L x R) matrix of principal components
        - scores: (R x p) data coordinates in the reduced subspace
        - mean_vector: (L,1) average for each band
    """
    # 1) Center data along the spectral dimension
    mean_vector = np.mean(SP, axis=1, keepdims=True)
    SP_centered = SP - mean_vector

    # 2) SVD
    U, S, VT = svd(SP_centered, full_matrices=False)
    
    # 3) Keep only first R components
    U_reduced = U[:, :R]     # (L, R)
    S_reduced = S[:R]        # (R,)
    V_reduced = VT[:R, :]    # (R, p)
    
    # 4) Project the data -> (R, p)
    scores = np.diag(S_reduced).dot(V_reduced)
    
    return U_reduced, scores, mean_vector

def ica_rotation(scores, R):
    """
    Uses FastICA to 'rotate' the PCA scores for better separation of components.
    Input: scores is (R, p)
    Output: rotated_scores is (R, p)
    """
    # Transpose for sklearn's FastICA input shape (n_samples, n_features) => (p, R)
    ica = FastICA(n_components=R, max_iter=5000, tol=1e-5, random_state=1)
    scores_T = scores.T  # (p, R)
    
    # Fit ICA
    ica_result = ica.fit_transform(scores_T)  # (p, R)
    
    # Transpose back
    rotated_scores = ica_result.T  # (R, p)
    return rotated_scores

def initialize_endmembers(rotated_scores, SP, R):
    """
    A simple heuristic: pick the most 'extreme' pixels in the rotated (ICA) space.
    Returns M_init of shape (L, R).
    """
    # rotated_scores: (R, p)
    p = rotated_scores.shape[1]
    
    # For each ICA component, pick min and max pixel index
    candidate_indices = set()
    for r in range(R):
        idx_min = np.argmin(rotated_scores[r, :])
        idx_max = np.argmax(rotated_scores[r, :])
        candidate_indices.add(idx_min)
        candidate_indices.add(idx_max)
    
    candidate_indices = list(candidate_indices)
    
    # Compute norms in the rotated space
    candidate_scores = rotated_scores[:, candidate_indices]
    norms = np.linalg.norm(candidate_scores, axis=0)
    
    # Pick top R
    best_indices = np.argsort(norms)[-R:]
    chosen_pixels = [candidate_indices[i] for i in best_indices]
    
    M_init = SP[:, chosen_pixels]  # (L, R)
    M_init = np.maximum(M_init, 0) # ensure nonnegativity
    return M_init

###############################################################################
#       2) Objective Function, Gradients, and Directional Second Derivative    #
###############################################################################

def objective_function(SP, M, A):
    """
    0.5 * || SP - M*A ||_F^2
    """
    diff = SP - M.dot(A)
    return 0.5 * np.sum(diff**2)

def gradient_wrt_M(SP, M, A):
    """
    Gradient of 0.5 * ||SP - M*A||_F^2 w.r.t. M => (L, R)
    Derivation: grad_M = (M*A - SP) * A^T
    """
    return (M @ A - SP) @ A.T

def gradient_wrt_A(SP, M, A):
    """
    Gradient of 0.5 * ||SP - M*A||_F^2 w.r.t. A => (R, p)
    Derivation: grad_A = M^T * (M*A - SP)
    """
    return M.T @ (M @ A - SP)

def directional_second_derivative_M(SP, M, A, dM, eps=1e-5):
    """
    Approximates the second derivative of f(M, A) = objective_function(SP, M, A)
    in the direction dM, using finite differences around M:
        f''(0) ~ [f(M+eps*dM, A) - 2f(M, A) + f(M-eps*dM, A)] / eps^2
    """
    f0 = objective_function(SP, M, A)
    f_plus = objective_function(SP, M + eps*dM, A)
    f_minus = objective_function(SP, M - eps*dM, A)
    return (f_plus - 2*f0 + f_minus) / (eps**2)

def directional_second_derivative_A(SP, M, A, dA, eps=1e-5):
    """
    Same finite difference approximation for A-direction.
    """
    f0 = objective_function(SP, M, A)
    f_plus = objective_function(SP, M, A + eps*dA)
    f_minus = objective_function(SP, M, A - eps*dA)
    return (f_plus - 2*f0 + f_minus) / (eps**2)

###############################################################################
#      3) Newton-Step Updates (with projection to nonnegative & sum-to-one)    #
###############################################################################

def update_M_newton(SP, M, A, eps=1e-7):
    """
    1) Compute gradient wrt M
    2) Define search direction dM = -grad
    3) Approximate second derivative f''(0) in that direction
    4) alpha = - f'(0) / f''(0)
    5) M_new = M + alpha * dM
    6) Project to nonnegative
    """
    G = gradient_wrt_M(SP, M, A)         # shape (L, R)
    dM = -G                              # negative gradient
    fprime = np.sum(G * dM)             # directional derivative = <G, dM>
    # Normally f'(0) would be <grad, dM>. Because dM = -grad, f'(0) = -||grad||^2
    
    # Finite difference for second derivative along dM
    fdd = directional_second_derivative_M(SP, M, A, dM, eps=eps)
    
    # If f''(0) is near zero or negative, we must handle carefully:
    if abs(fdd) < 1e-12 or fdd < 0:
        alpha = 0.0
    else:
        alpha = -fprime / fdd  # Newton step length
    
    M_new = M + alpha * dM * 0.9 # Security dumping
    
    # Enforce nonnegativity
    M_new = np.maximum(M_new, 0)
    return M_new

def update_A_newton(SP, M, A, eps=1e-7):
    """
    Similar Newton step for A, then project A >= 0 and sum(A[:, j])=1 for each pixel j.
    """
    G = gradient_wrt_A(SP, M, A)        # shape (R, p)
    dA = -G
    fprime = np.sum(G * dA)            # <G, dA>
    fdd = directional_second_derivative_A(SP, M, A, dA, eps=eps)
    
    if abs(fdd) < 1e-12 or fdd < 0:
        alpha = 0.0
    else:
        alpha = -fprime / fdd
    
    A_new = A + alpha * dA * 0.9 # Security dumping
    
    # Enforce A >= 0
    A_new = np.maximum(A_new, 0)
    
    # Enforce sum(A[:,j]) = 1 per pixel j
    for j in range(A_new.shape[1]):
        col_sum = np.sum(A_new[:, j])
        if col_sum > 0:
            A_new[:, j] /= col_sum
        else:
            # If the entire column is 0, distribute uniformly
            A_new[:, j] = 1.0 / A_new.shape[0]
    
    return A_new

###############################################################################
#    4) Main Unmixing Function: PCA -> ICA -> Newton Iterations for M & A      #
###############################################################################

def unmix_hyperspectral_data_newton(SP, R, max_iterations=10, eps=1e-5):
    """
    Main routine:
      1) PCA reduction (L->R)
      2) ICA rotation (for initialization)
      3) Initialize M from extreme pixels
      4) Iteratively update M and A via approximate Newton steps
         with finite-difference second derivative in direction of gradient
    """
    # Step 1: PCA
    U_reduced, scores, mean_vec = pca_reduction(SP, R)
    
    # Step 2: ICA for 'rotation'
    rotated_scores = ica_rotation(scores, R)
    
    # Step 3: Initialize M from extremes
    M = initialize_endmembers(rotated_scores, SP, R)
    
    # Initialize A to uniform (R x p)
    p = SP.shape[1]
    A = np.ones((R, p)) / R
    
    # Iterate
    overall_start = time.time()
    for i in range(max_iterations):
        iter_start = time.time()
        
        # Fix A, update M
        M = update_M_newton(SP, M, A, eps=eps)
        
        # Fix M, update A
        A = update_A_newton(SP, M, A, eps=eps)
        
        # Compute objective
        obj_val = objective_function(SP, M, A)
        
        iter_time = time.time() - iter_start
        total_time = time.time() - overall_start
        
        print(f"Iteration {i+1}/{max_iterations}: "
              f"iteration time = {iter_time:.4f}s, "
              f"total elapsed = {total_time:.4f}s, "
              f"objective = {obj_val:.6e}")
    
    return M, A

###############################################################################
#                               5) Example Main                                #
###############################################################################

def main():
    filename = "C:/DATA/Unmixing/SP.txt"  # file with shape (L x p) data (tab-delimited)
    R = 5             # number of endmembers
    max_iter = 5000        # number of Newton iterations
    
    # 1) Read data
    SP = read_spectral_data(filename)  # (L, p)
    
    # 2) Run unmixing with approximate Newton steps
    M, A = unmix_hyperspectral_data_newton(SP, R, max_iterations=max_iter, eps=1e-5)
    
    # 3) Plot final endmember spectra
    plt.figure(figsize=(14, 4),dpi=300)
    for r in range(R):
        plt.plot(M[:, r], label=f"Individual {r+1}")
    plt.xlabel("Spectral Band")
    plt.ylabel("Intensity (arbitrary units)")
    plt.title("Individual Spectra (M) - Newton Step Approach")
    plt.legend()
    plt.show()
    
    # 4) Save results if desired
    np.savetxt("C:/DATA/Unmixing/Abundances.txt", np.round(A,6), delimiter="\t")
    np.savetxt("C:/DATA/Unmixing/Endmembers.txt", np.round(M,6), delimiter="\t")

if __name__ == "__main__":
    main()
