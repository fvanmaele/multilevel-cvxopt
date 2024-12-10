% Hessian at point x, evaluated at point v
function [hv] = pseudo_huber_hess(x,r)
  % sparse diagonal matrix
  %h = r^2 .* spdiags(1 ./ sqrt((r^2 + x.^2).^3),0,n,n);
  hv = @(v) r^2 ./ sqrt((r^2 + x.^2).^3) .* v;
end