% File: pseudo_huber.m
% Author: Ferdinand Vanmaele
function [f,g] = pseudo_huber(x,r)
% TODO: only matrix-vector products with hessian h are required
% (when using gradient-descent on the coarse model)
  assert(isscalar(r));
  f = 0;
  n = length(x);
  for i = 1:n
    f = f + sqrt(r^2 + x(i).^2) - r;
  end
  g = x ./ sqrt(r^2 + x.^2);
end