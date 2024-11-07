% XXX: pre-smoothing steps as suggested by Goldfarb
%  File:     MG.m
%  Author:   Ferdinand Vanmaele, University of Heidelberg
function [xhk,out,cb] = MG(level,xhk,vh,model,param)
  if level == 1
    % Start with empty term v == 0 on finest level
    assert(all(vh == 0))
    assert(length(vh) == length(xhk))
  end
  % XXX: set limit on number of iterations/function evaluations
  max_level   = param.maxLevel;
  maxit_level = param.maxInner;
  maxit_outer = param.maxOuter;
  kappa       = param.kappa;
  epsilon     = param.epsilon;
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
  LBS = []; % state for L-BFGS
  %xt = [];  % last recursive step
  q = 0;
  level_obj = @(xh) LinearModel(model.fh{level},xh,vh);
  %level_obj = @(xh) LinearModel2(model.Qf{level},xh,xhk,vh);

  % XXX: Add termination criteria instead of maximum number of iterations (cf.
  % (cf. Goldfarb, Numerical experiments)
  for k = 1:maxit_outer{level}
    t = tic;  % time for current step
    [fhk, dfhk] = model.fh{level}(xhk);
    
    % step sizes on this level; scalar for a coarse correction step, 
    % array for fine correction
    ssz = [];
    coarse_step = false;

    if level == max_level
      coarse_step = false;
      if max_level > 1
        assert(all(vh ~= 0))
      end
 
      if secondOrder
        % XXX: make number of corrections configurable
        opts = struct('Corr',10,'MaxIter',maxit_level{level});
        [xhk,obj,LBS,lbfgsr] = LBFGSR(level_obj,xhk,LBS,opts);

        fprintf('fine correction: %d (LBFGS), steps: %d, obj: %e\n', ...
          level,length(lbfgsr(:,1)),obj);
        ssz = nan;
      else
        opts = struct('lineSearch', true);%, 'printEvery', -1);
        [xhk,obj,gdb] = GradientDescent(level_obj,xhk,maxit_level{level},opts);
        
        fprintf('fine correction: %d, steps: %d, obj: %e\n', ...
          level, maxit_level{level},obj);
        ssz = gdb(:,3);
      end
    
    else
      % Restriction operator level -> level+1
      R = model.Rh{level}; 
      P = model.Ph{level};

      % Criticality measure
      % TODO: maximum number of direct steps (Goldfarb p.5)
      [phk, ghk] = level_obj(xhk);
      Rghk = R*ghk;
      Rghk_norm = norm(Rghk);

      %if q >= 2 || level > 1
      if (Rghk_norm >= kappa*(norm(ghk)) && Rghk_norm >= epsilon)% || q >= 5
         %(~isempty(xt) && norm(xhk-xt) >= 0.05*norm(xt) && q >= 5)
        coarse_step = true;
        xH0 = R*xhk;
        [~, gH0] = model.fh{level+1}(xH0);
 
        % Update coarse model for next level
        vH = gH0 - Rghk;

        % Solve coarse model recursively

        % Pre-smoothing step (k = 1)
        % if secondOrder
        %   % XXX: make number of corrections configurable
        %   opts = struct('Corr',10,'MaxIter',1);
        %   [xhk,obj,LBS,steps] = LBFGSR(level_obj,xhk,LBS,opts);
        % 
        %   fprintf('smoothing step: %d (LBFGS), obj: %e\n',level,obj);
        % else
        %   opts = struct('lineSearch', true);%, 'printEvery', -1);
        %   [xhk,gdb] = GradientDescent(level_obj,xhk,1,opts);
        % 
        %   fprintf('smoothing step: %d, obj: %e\n', level,gdb(end, 2));
        % end

        xHp = MG(level+1,xH0,vH,model,param);
 
        % Project direction to current level
        d = P * (xHp - xH0);
        desc = dot(d, ghk);
   
        if desc >= 0
          error('level: %d, desc: %e', level, desc)
        end

        % Line search on level objective
        % Goldfarb line search for levels >=2 to ensure descent
        % if level == 1
        %   [alpha,xhk,phk_new] = LineSearch_Armijo(level_obj,xhk,phk,ghk, ...
        %      'd',d,'beta',beta,'c1',c1);
        % else
        %   % XXX: make c2 configurable
        %   [alpha,xhk,phk_new] = LineSearch_Armijo(level_obj,xhk,phk,ghk, ...
        %      'd',d,'beta',beta,'c1',c1,'c2',1-0.01+1e-6);
        % end
        [~,ghk_new] = level_obj(xhk);
        [xhk,phk_new,ghk_new,alpha] = cvsrch_wrapper(level_obj,xhk,d,phk,ghk);
        %xt = xhk(:); 
        q = 0;
        
        fprintf('coarse correction: %d, alpha: %e, obj: %e\n', ...
            level, alpha, phk_new);        
        ssz = alpha;
      
        if secondOrder
          % Update L-BFGS vectors
          % XXX: make number of corrections configurable
          if k == 1
            % not needed when pre-smoothing step is used
            LBS = struct;
            LBS.S  = zeros(length(xhk),10);
            LBS.Y  = zeros(length(xhk),10);
            LBS.YS = zeros(10,1);
            LBS.lbfgs_start = 1;
            LBS.lbfgs_end = 0;
            LBS.Hdiag = 1;
          end

          LBS.xk = xhk;
          LBS.fk = phk_new;
          LBS.fk_old = phk;
          LBS.gk = ghk_new;
          LBS.gk_old = ghk;
          LBS.alpha = alpha;
          LBS.d = d;

          [LBS.S,LBS.Y,LBS.YS,LBS.lbfgs_start,LBS.lbfgs_end,LBS.Hdiag,skipped] = ...
              lbfgsAdd(ghk_new-ghk,alpha*d,LBS.S,LBS.Y,LBS.YS, ...
                       LBS.lbfgs_start,LBS.lbfgs_end,LBS.Hdiag,1);
          if skipped
			      fprintf('Skipped L-BFGS updated\n');
          end
        end
      
      else
        coarse_step = false;
        % XXX: reset xt = []?
        % Perform fine correction steps on current level
        % XXX: multiple (successive) coarse correction steps should each
        % result in an update of the L-BFGS space, even when no L-BFGS
        % iterations were run priorly
        if secondOrder
          %opts = struct('m', 10, 'maxIts', maxit_level{level}, 'x0', xhk);
          %lh = -Inf(length(xhk),1);
          %uh =  Inf(length(xhk),1);
          %[xhk, obj, ~] = lbfgsb(level_obj,lh,uh,opts);
  
          % XXX: make number of corrections configurable
          opts = struct('Corr',10,'MaxIter',maxit_level{level});
          [xhk,obj,LBS,lbfgsr] = LBFGSR(level_obj,xhk,LBS,opts);

          fprintf('fine correction: %d (LBFGS), steps: %d, obj: %e\n', ...
              level,length(lbfgsr(:,1)),obj);
          ssz = nan;
        
        else
          opts = struct('lineSearch', true);%, 'printEvery', -1);
          [xhk,obj,gdb] = GradientDescent(level_obj,xhk,maxit_level{level},opts);
          
          fprintf('fine correction: %d, steps: %d, obj: %e\n', level, ...
              maxit_level{level},obj);
          ssz = gdb(:,3);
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
    out{k,2} = fhk;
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

function [f_phi, g_phi] = LinearModel(fun,xH,vH)
  [fH, gH] = fun(xH);
  f_phi = fH - dot(vH, xH);
  g_phi = gH - vH;
end
