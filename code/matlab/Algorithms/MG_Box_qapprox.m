% XXX: pre-smoothing steps as suggested by Goldfarb
%  File:     MG.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
function [xhk,out,cb] = MG_Box_qapprox(level,xhk,hess_h,hess_hk,fh,lh,uh,Rc,Pc,param)
  % XXX: set limit on number of iterations/function evaluations
  max_level   = param.maxLevel;
  maxit_level = param.maxInner;
  maxit_outer = param.maxOuter;
  kappa       = param.kappa;
  %epsilon     = param.epsilon;
  beta        = param.beta;
  c1          = param.c1;
  secondOrder = false;

  % XXX: replace with separate function 
  if level > 1 && maxit_outer{level} > 1
    error("only one iteration supported for coarse model")
  
  elseif level > 1
    assert(isempty(hess_h));
  end

  if isfield(param, 'secondOrder') && param.secondOrder
    secondOrder = true;
  end

  if isfield(param, 'callback')
    cb = param.callback;
  else
    cb = [];
  end

  out = cell(maxit_outer{level},3);
  %xt = [];  % last recursive step
  q = 0;
  
  % Restriction operator level -> level+1
  % XXX: pre-multiply operators for improved performance?
  tic;
  if level < max_level
    R = Rc{level}; 
    P = Pc{level};
    BR = BoundRestrictor(P);
  end
  t_setup = toc;

  % XXX: Add termination criteria instead of maximum number of iterations (cf.
  % (cf. Goldfarb, Numerical experiments)
  for k = 1:maxit_outer{level}

    t = tic;  % time for current step
    if level == 1
      [fhk, dfhk] = fh(xhk);  % values for plots
      
      % matrix-vector callable, evaluated at xhk at finest level
      % multiplied with R .. R H P .. P on coarser levels
      hess_hk = hess_h(xhk);
    end
    
    % step sizes on this level; scalar for a coarse correction step, 
    % array for fine correction
    ssz = [];
    coarse_step = false;

    if level == max_level
      coarse_step = false;

      % TODO: replace with Newton's method
      if secondOrder
        error("function not implemented")

        % fprintf('fine correction: %d (Newton), steps: %d, obj: %e\n', ...
        %   level,length(lbfgsr(:,1)),obj);
        % ssz = nan;
      else
        opts = struct('lineSearch', true);%, 'printEvery', -1);
        [xhk,gdb,~] = GradientDescentBox(fh,xhk,lh,uh,maxit_level{level},opts);
        ssz = gdb(:,3);

        fprintf('fine correction: %d, steps: %d, obj: %e\n', level, ...
            maxit_level{level},gdb(end, 2));
      end
    
    else
      % Criticality measure
      [phk, ghk] = fh(xhk);
      Rghk = R*ghk;
      xH0  = R*xhk;

      % Box for fine level
      proj_h     = @(x) min(uh, max(lh, x));

      % Restricted box for coarse level
      % XXX: does this change the bounds for the active set (on the coarse level)?
      [lHk, uHk] = BR.call(xH0,lh-xhk,uh-xhk);
      proj_Hk    = @(x) min(uHk, max(lHk, x));

      if norm(proj_Hk(xH0 - Rghk) - xH0) >= kappa*(norm(proj_h(xhk - ghk) - xhk))
        coarse_step = true;

        gH0 = R*ghk;

        % Update coarse model for next level
        hess_H0 = @(vH) R*hess_hk(P*vH);
        fH = @(xH) QuadraticModel(xH,xH0,gH0,hess_H0);

        % Solve coarse model recursively
        % XXX: separate function for coarse/fine update + criticality measure?
        xHp = MG_Box_qapprox(level+1,xH0,[],hess_H0,fH,lHk,uHk,Rc,Pc,param);
 
        % Project direction to current level
        d = P * (xHp - xH0);
        desc = dot(d, ghk);
   
        if desc >= 0
          error('level: %d, desc: %e', level, desc)
        end

        % Line search on level objective
        % TODO: Goldfarb line search for levels >=2 to ensure descent?
        % XXX: the line search starts at [phk,dphk], change notation and verify
        [alpha,xhk,fhk_new] = LineSearch_Armijo_arc(fh, ...
            xhk,proj_h,phk,ghk,'d',d,'beta',beta,'c1',c1);
        fprintf('coarse correction: %d, alpha: %e, obj: %e\n', ...
            level, alpha, fhk_new);
        ssz = alpha;
        
      else
        coarse_step = false;
        % XXX: reset xt = []?
        % Perform fine correction steps on current level

        % TODO: replace with Newton's method (for level > 1)
        if secondOrder
          error("function not implemented")

          % fprintf('fine correction: %d (LBFGS), steps: %d, obj: %e\n', ...
          %     level,length(lbfgsr(:,1)),obj);
          % ssz = nan;
        else
          opts = struct('lineSearch', true);%, 'printEvery', -1);
  
          [xhk,gdb,~] = GradientDescentBox(fh,xhk,lh,uh,maxit_level{level},opts);
          ssz = gdb(:,3);

          fprintf('fine correction: %d, steps: %d, obj: %e\n', level, ...
              maxit_level{level},gdb(end, 2));
        end
        q = q+1;
      end
    end

    % Measure time for current step before running callback
    if k == 1
      out{k,1} = toc(t);
    else
      out{k,1} = out{k-1,1} + toc(t);
    end
    if level == 1
      out{k,2} = fhk;
    end
    % XXX: cell array only for this part (multiple inner steps for one outer step)
    out{k,3} = ssz;
    out{k,4} = coarse_step;

    if level == 1
      if ~isempty(cb)
        cb = cb.callback(xhk, fhk, dfhk);
      end
      fprintf('outer step: %d, obj: %e\n', k, fhk)
    end 
  end
end

%%
function [f_phi,g_phi] = QuadraticModel(xH,xH0,gH0,hess_H0)
  f_phi = 0.5 * dot(xH - xH0, hess_H0(xH - xH0)) + dot(gH0,xH - xH0);
  g_phi = hess_H0(xH - xH0) + gH0;
end
