%  File:     KLDist_linear_hess.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
% TODO: do not hardcode thresholded value


% Operator for applying Hessian at [x] to vector [y]
function [hess_p] = KLDist_linear_hess(A, x, rhs)
  Ax = A * x;
  if( any(Ax == 0) ), Ax = max(1e-9,Ax); end

  hess_p = A' * diag(1./Ax) * (A * rhs);
end
