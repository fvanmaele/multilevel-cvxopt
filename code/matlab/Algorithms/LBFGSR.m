% LBFGS with ability to resume from a set of point/gradient differences
%  File:     LBGSR.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
function [xk,fk,state,out,cb] = LBFGSR(fun,x0,state,options)
  resume = false;
  if ~isempty(state)
    resume = true;
  end
  
  maxiter = options.MaxIter;
  corrections = 10;
  if isfield(options,'Corr')
    corrections = options.Corr;
  end

  disp = nan;
  if isfield(options,'printEvery')
    disp = options.printEvery;
  end

  useMex = true;
  if isfield(options,'useMex')
    useMex = options.useMex;
  end

  gtol = 1e-5;
  if isfield(options,'gtol')
    gtol = options.gtol;
  end

  ftol = 1e-9;
  if isfield(options,'ftol')
    ftol = options.ftol;
  end

  if isfield(options, 'callback')
    cb = options.callback;
  else
    cb = [];
  end
  out = zeros(maxiter,3);

  if ~resume
    alpha = 1;
    xk = x0(:);
    [fk, gk] = fun(xk);
  else
    % Information from current iterate
    gk = state.gk; 
    fk = state.fk; 
    xk = state.xk;
    alpha = state.alpha; 
    d = state.d;

    % Information from previous iterates
    gk_old = state.gk_old;
    fk_old = state.fk_old;
    S = state.S; 
    Y = state.Y; 
    YS = state.YS;
    Hdiag = state.Hdiag;
    lbfgs_start = state.lbfgs_start;
    lbfgs_end = state.lbfgs_end;

    fprintf('Resuming with Hdiag: %e, lbfgs_end: %d\n', Hdiag, lbfgs_end);
  end
  n = length(x0);

  for k = 1:maxiter
    t = tic;
    %[fk,gk] = fun(xk);
    
    if k == 1 && ~resume
      d = -gk;  % Initially use steepest descent direction
      S = zeros(n,corrections);
      Y = zeros(n,corrections);
      YS = zeros(corrections,1);
      lbfgs_start = 1;
      lbfgs_end = 0;
      Hdiag = 1;

    else
      [S,Y,YS,lbfgs_start,lbfgs_end,Hdiag,skipped] = ...
          lbfgsAdd(gk-gk_old,alpha*d,S,Y,YS,lbfgs_start,lbfgs_end,Hdiag,useMex);

      if skipped
				fprintf('Skipped L-BFGS updated\n');
      end
      %fprintf('lbfgs_end: %d\n', lbfgs_end)
      
      if useMex
		    d = lbfgsProdC(gk,S,Y,YS,int32(lbfgs_start),int32(lbfgs_end),Hdiag);
      else
        d = lbfgsProd(gk,S,Y,YS,lbfgs_start,lbfgs_end,Hdiag);
      end
    end
    gk_old = gk(:);
    fk_old = fk;

    % Compute next iterate
    [xk,fk,gk,alpha] = cvsrch_wrapper(fun,xk,d,fk,gk);

    % Measure time for current step before running callback
    if k == 1
      out(k,1) = toc(t);
    else
      out(k,1) = out(k-1,1) + toc(t);
    end
    out(k,2) = fk;
    out(k,3) = alpha;
  
    if ~isempty(cb)
      cb = cb.callback(xk, fk, gk);
    end

    if( mod(k,disp) == 0 )
      fprintf('k: %d, f: %e, |g|: %e, alpha: %e\n', k, fk, norm(gk,1), alpha);
    end

    if norm(gk,1) < gtol || (k > 1 && abs(fk-fk_old) < ftol)
      break
    end
  end
  out = out(1:k,:);

  state = struct;
  state.S = S; state.Y = Y; state.YS = YS;
  state.lbfgs_start = lbfgs_start;
  state.lbfgs_end = lbfgs_end;
  state.Hdiag = Hdiag;
  state.gk = gk; state.gk_old = gk_old;
  state.fk = fk; state.fk_old = fk_old;
  state.alpha = alpha; state.d = d;
  state.xk = xk; state.fk = fk;
end