%  File:     GradientDescent.m
%  Authors:  Jan Plier, University of Heidelberg
%            Ferdinand Vanmaele, University of Heidelberg
function [x,f,out,cb] = GradientDescent(fun,x0,maxit,param)
  if isfield(param, 'L')
    L = param.L;
  end

  if isfield(param, 'printEvery')
    disp = param.printEvery;
  else
    disp = nan;
  end
  if disp == -1
    disp = maxit;
  end

  if isfield(param, 'lineSearch')
    line_search = param.lineSearch;
  else
    line_search = false;
  end
  
  if isfield(param, 'callback')
    cb = param.callback;
  else
    cb = [];
  end

  % XXX: additional termination criteria
  if isfield(param, 'tol')
    tol = param.tol;
  else
    tol = 1e-4;
  end
  iter = 0;
  out = zeros(maxit,3);
  t = tic;
  [f0,g0] = fun(x0);
  if line_search
    [x1,f1,g1,alpha] = cvsrch_wrapper(fun,x0,-g0,f0,g0);
  else
    alpha = 1/L;
    x1 = x0 - alpha*g0;
    [f1,g1] = fun(x1);
  end
  x0 = x1;
  
  out(1,1) = toc(t);
  out(1,2) = f1;
  out(1,3) = alpha;

  if ~isempty(cb)
    cb = cb.callback(x1, f1, g1);
  end

  if( mod(iter,disp) == 0 )
    fprintf('%04d: %.5e (%.5e) (%.5e) \n',iter+1,f1,abs(f1-f0),norm(g0,inf));
  end

  iter = 1;
  while( abs(f0-f1) > tol && iter < maxit  )
    t = tic;
    % XXX: redundant evaluation
    [f0,g0] = fun(x0);
    if line_search
      [x1,f1,g1,alpha] = cvsrch_wrapper(fun,x0,-g0,f0,g0);
    else
      alpha = (1/L);
      x1 = x0 - alpha*g0;
      [f1,g1] = fun(x1);
    end
    
    % Measure time for current step before running callback
    out(iter+1,1) = out(iter,1) + toc(t);
    out(iter+1,2) = fun(x1);
    out(iter+1,3) = alpha;
    
    if ~isempty(cb)
      cb = cb.callback(x1, f1, g1);
    end

    if( mod(iter,disp) == 0 )
      fprintf('%04d: %.5e (%.5e) (%.5e) \n',iter+1,f1,abs(f1-f0),norm(g0,inf));
    end
    assert(f1 <= f0,'diff: %.5e ... %.5e',f1,f0);
    iter = iter + 1;
    x0 = x1;
  end
  x = x0;
  f = f1;
end

