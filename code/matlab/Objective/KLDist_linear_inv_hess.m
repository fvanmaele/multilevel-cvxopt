% TODO: do not hardcode thresholded value
%  File:     KLDist_linear_inv_hess.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg

% Operator for applying inverse Hessian at [x] to vector [y]
function [ihess_p] = KLDist_linear_inv_hess(A, x, rhs)
  % TODO: use structure to pass additional options
  tol = 1e-6;
  maxit = 200;
  Ax = A * x;
  if( any(Ax == 0) ), Ax = max(1e-9,Ax); end

  % Use GMRES for sparse symmetric indefinite matrix
  if issparse(A)
    afun = @(v) KLDist_linear_hess_sparse(A, x, v);
    ihess_p = gmres(afun, rhs, 6, [], 6, [], [], x);
  % Use direct solver for dense matrix
  else
    ihess_p = (A' * diag(1./Ax) * A) \ rhs;
  end
end
