%  File:     KLDist_linear_hess_sparse.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
% TODO: do not hardcode thresholded value

% As above but for sparse matrices A
function [hess_p] = KLDist_linear_hess_sparse(A, x, rhs)
  Ax = A * x;
  if( any(Ax == 0) ), Ax = max(1e-9,Ax); end

  S = spdiags(1./Ax, 0, length(Ax), length(Ax));
  hess_p = A' * (S * (A * rhs));
end
