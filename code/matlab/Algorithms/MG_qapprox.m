% If the Hessian for the fine objective is _constant_ on the level set
% L_f = {x|f(x)<=f(x0)}, it is simple write matrix-vector products as
%   Ql*xl = R_{n-1}...R_{1} * H * P_{1}...P{n-1} * xl
%
% where H is the Hessian on the fine level at the point x_{h,k}.
%
% If the Hessian is variable on the fine level, every recursive call needs
% to keep track of the incumbent solution x_{h,k} at the fine level, so
% that we have the matrix-vector product
%   Ql*xl = R_{n-1}...R_{1} * H(x_{h,k}) * P_{1}...P{n-1} * xl
%
% where xl = R_{n-1}...R{1} * x_{h,k}.
%
% This function assumes that the former is the case, e.g. for unconstrained
% optimization of a tomography problem (H = A' A).
%
% Parameters:
%   - xH0:  starting point at level H for iteration k
%   - Rghk: restricted gradient at level H-1 for iteration k
%   - Qhk:  Hessian for quadratic model
%
%  File:     MG_qapprox.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
function [xhk,out] = MG_qapprox(level,xhk,Rghk,model,param)
  % XXX: set limit on number of iterations/function evaluations
  max_level   = param.maxLevel;
  maxit_level = param.maxInner;
  maxit_outer = param.maxOuter;
  kappa       = param.kappa;
  epsilon     = param.eps;
  beta        = param.beta;
  c1          = param.c1;
  secondOrder = false;
  if isfield(param, 'secondOrder') && param.secondOrder
    secondOrder = true;
  end
  if isfield(param, 'callback')
    cb = param.callback;
  else
    cb = [];
  end
  out = cell(maxit_outer{level},3);
  t = tic;

  for k = 1:maxit_outer{level}
    % Restriction operator level -> level+1
    R = model.Rh{level};
    P = model.Ph{level};

    if level == 1
      level_obj = model.fh{1};
    else
      level_obj = @(x) QuadraticModel(Rghk,x,xhk,model.Qh{level});
    end
    [phk, ghk] = level_obj(xhk);
    ssz = [];

    if level == max_level

      if secondOrder
        % XXX: transparent integration of L-BFGS with multilevel method
        opts = struct('m', 10, 'maxIts', maxit_level{level}, 'x0', xhk);
        lh = -Inf(length(xhk),1);
        uh =  Inf(length(xhk),1);
        [xhk, obj, ~] = lbfgsb(level_obj,lh,uh,opts);

        fprintf('fine correction: %d (LBFGS), steps: %d, obj: %e\n', ...
            level,maxit_level{level},obj);
        ssz = nan;
      
      else
        opts = struct('lineSearch', true);%, 'printEvery', -1);
        [xhk,gdb] = GradientDescent(level_obj, xhk,maxit_level{level},opts);
        
        fprintf('fine correction: %d, steps: %d, obj: %e\n', level, ...
            maxit_level{level},gdb(end, 2));
        ssz = gdb(:,3);
      end
    else
      % Criticality measure on level objective
      Rghk = R*ghk;
      Rghk_norm = norm(Rghk);
      Rxhk = R*xhk;

      if Rghk_norm >= kappa*(norm(ghk)) && Rghk_norm >= epsilon
        % Solve coarse model recursively
        xHp = MG(level+1,Rxhk,Rghk,model,param);
 
        % Project direction to current level
        d = P * (xHp - Rxhk);
        desc = dot(d, ghk);
        if desc >= 0
          error('level: %d, desc: %e', level, desc)
        end

        % Line search on level objective
        % TODO: Goldfarb line search for levels >=2 to ensure descent
        [alpha,xhk,fhk_new] = LineSearch_Armijo(level_obj, ...
            xhk,phk,ghk,'d',d,'beta',beta,'c1',c1);
        
        fprintf('coarse correction: %d, alpha: %e, obj: %e\n', ...
            level, alpha, fhk_new);        
        ssz = alpha;
      else
        % Perform fine correction steps on current level
        if secondOrder
          opts = struct('m', 10, 'maxIts', maxit_level{level}, 'x0', xhk);
          lh = -Inf(length(xhk),1);
          uh =  Inf(length(xhk),1);
          [xhk, obj, ~] = lbfgsb(level_obj,lh,uh,opts);
  
          fprintf('fine correction: %d (LBFGS), steps: %d, obj: %e\n', ...
              level,maxit_level{level},obj);
          ssz = nan;
        
        else
          opts = struct('lineSearch', true);%, 'printEvery', -1);
          [xhk,gdb] = GradientDescent(level_obj,xhk,maxit_level{level},opts);
          
          fprintf('fine correction: %d, steps: %d, obj: %e\n', level, ...
              maxit_level{level},gdb(end, 2));
          ssz = gdb(:,3);
        end
      end
    end

    if level == 1
      fprintf('outer step: %d, obj: %e\n', k, phk)
      if ~isempty(cb)
        cb = cb.callback(xhk,phk,ghk);
      end
      % XXX: alpha (out(k,3)) only makes sense with only 1 gradient step in
      % the fine correction step -> use Linesearch_Armijo_arc instead of
      % GradientDescentBox in level1?
    end
    out{k,1} = toc(t);
    out{k,2} = phk;
    out{k,3} = ssz;
  end
end

function [f,g] = QuadraticModel(Rghk,xH,xH0,QH)
  xH1 = xH - xH0;
  QH1 = QH(xH1);  % function handle for matrix-free product

  f = 0.5*dot(xH1,QH1) + dot(Rghk,xH1);
  g = QH1 + Rghk;   % QH is assumed to be symmetric
end
