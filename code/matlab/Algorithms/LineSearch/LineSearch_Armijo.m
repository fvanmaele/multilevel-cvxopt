%  File:     LineSearch_Armijo.m
%  Authors:  Jan Plier, University of Heidelberg
%            Ferdinand Vanmaele, University of Heidelberg
function [alpha,xk_new,fk_new] = LineSearch_Armijo(varargin)

ip = inputParser;

addRequired(ip,'f');    % func_main_class
addRequired(ip,'xk');   % current point
addOptional(ip,'f0',[]);
addOptional(ip,'g0',[]);
addParameter(ip,'d',[]);    % search direction
addParameter(ip,'beta',0.3,@(x) x > 0 && x < 1);
addParameter(ip,'c1',1e-4, @(x) x > 0 && x < 1);
addParameter(ip,'c2',inf, @(x) x > 0);
addParameter(ip,'amin',1e-8, @(x) x > 0);
parse(ip,varargin{:});
par = ip.Results;

fct = par.f; amin = par.amin;
xk = par.xk; c1 = par.c1; c2 = par.c2;
beta = par.beta;

k = 0;
if isempty(par.f0) | isempty(par.g0)
  [fk, gk] = fct(xk);
else
  fk = par.f0; gk = par.g0;
end

if isempty(par.d)
  par.d = -gk;  % steepest descent
end
d = par.d;

while true
  bk = beta^k;

  if norm(bk*d, Inf) < amin
    alpha = bk;
    break
  end
  
  xk_new = xk + bk*d;
  [fk_new, ~] = fct(xk_new);

  % Goldfarb, p.1483-1484
  if c2 < Inf
    fvl = fk + c2*dot(gk,xk_new - xk);
  else
    fvl = -Inf;
  end
  % if c2 < inf && fk_new > fk + c2*dot(gk,xk_new - xk)
  %   break
  % end

  if fk_new - fk <= c1 * bk * dot(gk, d) && fk_new > fvl
    alpha = bk;
    break
  end
  k = k+1;
end

end