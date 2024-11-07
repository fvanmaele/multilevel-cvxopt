%  File:     LineSearch_Armijo_arc.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
function [alpha,xk_new,fk_new] = LineSearch_Armijo_arc(varargin)

ip = inputParser;

addRequired(ip,'f');    % func_main_class
addRequired(ip,'xk');   % current point
addRequired(ip,'proj');   % projection
addOptional(ip,'f0',[]);
addOptional(ip,'g0',[]);
addParameter(ip,'d',[]);    % search direction
addParameter(ip,'beta',0.3,@(x) x > 0 && x < 1);
addParameter(ip,'c1',1e-4, @(x) x > 0 && x < 1);
addParameter(ip,'amin',1e-8, @(x) x > 0);
parse(ip,varargin{:});
par = ip.Results;

fct = par.f; amin = par.amin; proj = par.proj;
xk = par.xk; c1 = par.c1;
beta = par.beta;

k = 0;
if isempty(par.f0) | isempty(par.g0)
  [fk, gk] = fct(xk);
else
  fk = par.f0; gk = par.g0;
end

if isempty(par.d)
  par.d = -gk;  % Projected gradient descent
end
d = par.d;

while true
  bk = beta^k;
  if norm(bk*d, Inf) < amin
    alpha = bk;
    break
  end
  xk_new = proj(xk + bk*d);
  [fk_new, ~] = fct(xk_new);
  if (fk - fk_new >= c1 * dot(gk, xk - xk_new))
    alpha = bk;
    break
  end
  k = k+1;
end

end