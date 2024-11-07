function [x,f,g,stp,info,nfev] = cvsrch_wrapper(varargin)

  ip = inputParser;

  addRequired(ip, 'fcn');  % function and gradient evaluation
  addRequired(ip, 'x0');   % starting point
  addRequired(ip, 'p');    % search direction
  addOptional(ip, 'f0', []);
  addOptional(ip, 'g0', []);
  addOptional(ip, 'stp', 1);
  addParameter(ip, 'ftol', 1e-4, @(x) x > 0 && x < 1);
  addParameter(ip, 'gtol', 0.9, @(x) x > 0 && x < 1);
  addParameter(ip, 'xtol', 1e-10, @(x) x > 0);
  addParameter(ip, 'stpmin', 1e-8, @(x) x > 0);
  addParameter(ip, 'stpmax', 2.5, @(x) x > 0);
  addParameter(ip, 'maxfev', 20, @(n) (rem(n,1) == 0) & (n > 0));
  
  parse(ip, varargin{:});
  par = ip.Results;
  x0 = par.x0; fcn = par.fcn;

  if isempty(par.f0) | isempty(par.g0)
    [f0, g0] = fcn(x0);
  else
    f0 = par.f0; g0 = par.g0;
  end
  
  fcn_cv = @(~, x) fcn(x);
  n = length(x0);
  assert(length(g0) == n);

  [x,f,g,stp,info,nfev] = cvsrch(fcn_cv,n,par.x0,f0,g0, ...
    par.p,par.stp,par.ftol,par.gtol,par.xtol, ...
    par.stpmin,par.stpmax,par.maxfev);
end