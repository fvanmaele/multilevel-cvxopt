% XXX: pre-smoothing steps as suggested by Goldfarb
% (could be used to determine active set?)
%  File:     MG_Box.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
function [xhk,out,cb] = MG_Box(level,xhk,vh,lh,uh,model,param)
  if level == 1
    % Start with empty term v == 0 on finest level
    assert(all(vh == 0) && length(vh) == length(xhk))
  end
  % XXX: set limit on number of iterations/function evaluations
  max_level   = param.maxLevel;
  maxit_level = param.maxInner;
  maxit_outer = param.maxOuter;
  kappa       = param.kappa;
  beta        = param.beta;
  c1          = param.c1;
  secondOrder = false;
  if isfield(param,'epsilon')
    Reps = param.epsilon;
  else
    Reps = 1e-3;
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

  % XXX: include setup time in measured time
  tic;
  if level < max_level
    R = model.Rh{level};
    P = model.Ph{level};
    BR = BoundRestrictor(P);
  end
  t_setup = toc;

  for k = 1:maxit_outer{level}
    t = tic;
    [fhk, dfhk] = model.fh{level}(xhk);
    level_obj = @(xh) LinearModel(model.fh{level},xh,vh);

    if level == 1 && k == 1
      fprintf('outer step: %d, obj: %e\n', 0, fhk)
    end
    % step sizes on this level; scalar for a coarse correction step, 
    % array for fine correction
    ssz = [];
    coarse_step = false;

    if level == max_level
      if max_level > 1
        assert(all(vh ~= 0))
      end
      opts = struct('lineSearch', true);%, 'printEvery', -1);
      coarse_step = false;

      if secondOrder
        % XXX: transparent integration of L-BFGS with multilevel method
        opts = struct('m', 10, 'maxIts', maxit_level{level}, 'x0', xhk);
        [xhk, obj, ~] = lbfgsb(level_obj,lh,uh,opts);
        ssz = nan;

        fprintf('fine correction: %d (LBFGS), steps: %d, obj: %e\n', ...
            level,maxit_level{level},obj);
      else
        [xhk,gdb] = GradientDescentBox(level_obj, ...
            xhk,lh,uh,maxit_level{level},opts);
        ssz = gdb(:,3);

        fprintf('fine correction: %d, steps: %d, obj: %e\n', level, ...
            maxit_level{level},gdb(end, 2));
      end

    else
      % Restriction operator level -> level+1
      [phk,ghk] = level_obj(xhk);
      xH0  = R*xhk;
      Rghk = R*ghk;
      
      % Box for fine level
      proj_h     = @(x) min(uh, max(lh, x));

      % Restricted box for coarse level
      % XXX: does this change the bounds for the active set (on the coarse level)?
      [lHk, uHk] = BR.call(xH0,lh-xhk,uh-xhk);
      proj_Hk    = @(x) min(uHk, max(lHk, x));

      % Criticality measure
      Ghk = ScaledGradient(xhk,dfhk,lh,uh);
      %RGhk_norm = norm(R*Ghk);

      %if RGhk_norm >= kappa*norm(Ghk) && RGhk_norm >= Reps
      %fprintf('Rghkn: %e, Rdfhkn: %e\n', norm(Rghk), norm(R*dfhk));

      if norm(proj_Hk(xH0 - Rghk) - xH0) >= kappa*(norm(proj_h(xhk - ghk) - xhk))
        coarse_step = true;
        %xH0  = R*xhk;
        [~, gH0] = model.fh{level+1}(xH0);
        %[phk,ghk] = level_obj(xhk);
        
        % Update coarse model for next level
        %vH = gH0 - R*ghk;
        vH = gH0 - Rghk;
        
        % Compute new bounds so that P(xH* - xH0) is a feasible step
        %[lHk,uHk] = BR.call(xH0,lh-xhk,uh-xhk);

        % Solve coarse model recursively
        xHp = MG_Box(level+1,xH0,vH,lHk,uHk,model,param);
 
        % Project direction to current level
        d = P * (xHp - xH0);
        %desc = dot(d, phk);
        %if desc >= 0
        %  error('level: %d, desc: %e', level, desc)
        %end

        % Line search on level objective
        % TODO: Goldfarb line search for levels >=2 to ensure descent?
        % XXX: the line search starts at [phk,dphk], change notation and verify
        [alpha,xhk,fhk_new] = LineSearch_Armijo_arc(level_obj, ...
            xhk,proj_h,phk,ghk,'d',d,'beta',beta,'c1',c1);
        fprintf('coarse correction: %d, alpha: %e, obj: %e\n', ...
            level, alpha, fhk_new);
        ssz = alpha;
      
      else
        coarse_step = false;
        % Perform fine correction steps on current level
        % TODO: pre-smoothing in every step?
        if secondOrder
          opts = struct('m', 10, 'maxIts', maxit_level{level}, 'x0', xhk);
          
          [xhk, obj, ~] = lbfgsb(level_obj,lh,uh,opts);
          ssz = nan;

          fprintf('fine correction: %d (LBFGS), steps: %d, obj: %e\n', ...
              level,maxit_level{level},obj);
        else
          opts = struct('lineSearch', true);%, 'printEvery', -1);
  
          [xhk,gdb] = GradientDescentBox(level_obj, ...
              xhk,lh,uh,maxit_level{level},opts);
          ssz = gdb(:,3);

          fprintf('fine correction: %d, steps: %d, obj: %e\n', level, ...
              maxit_level{level},gdb(end, 2));
        end
      end
    end

    if k == 1
      out{k,1} = toc(t);
    else
      out{k,1} = out{k-1,1} + toc(t);
    end
    out{k,2} = fhk;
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

function [f_phi, g_phi] = LinearModel(fun, xH, vH)
  [fH,gH] = fun(xH);
  f_phi = fH - dot(vH, xH);
  g_phi = gH - vH;
end

function [G] = ScaledGradient(x,g,l,u)
  n = length(x);
  assert(n == length(g))
  assert(n == length(l))
  assert(n == length(u))

  gp = (g > 0);
  gn = (g < 0);
  gz = (g == 0);

  s = zeros(n,1);
  s(gp) = min(1,x(gp)-l(gp));
  s(gn) = min(1,u(gn)-x(gn));
  s(gz) = min(1,min(x(gz)-l(gz),u(gz)-x(gz)));

  G = s.*g;
end