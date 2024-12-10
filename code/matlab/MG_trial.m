% File: MG_trial.m
% Author: Ferdinand Vanmaele, Augsburg University
function [x_mg,out_mg,cb_mg,elapsed] = MG_trial(x0,lh,uh,model,param)
  options = struct;
  options.maxLevel = param.max_levels;
  options.kappa    = param.kappa;

  % Set different number of iterations for level smoothers
  factor = 1;
  maxit_level = cell(param.max_levels,1);
  
  for k = 1:param.max_levels
    maxit_level{k} = factor;
    factor = ceil(factor*2);
  end
  options.maxInner = maxit_level;

  % Set different number of outer iterations for fine and coarse levels
  maxit_outer = cell(param.max_levels,1);
  maxit_outer{1} = param.max_iter;
  
  for k = 2:param.max_levels
    maxit_outer{k} = 1;
  end
  options.maxOuter = maxit_outer;
  
  %options.secondOrder = true;
  options.beta     = 0.8;
  options.c1       = 1e-4;
  options.epsilon  = 1e-3;

  cb_mg = Plotter(model.xh{1});
  options.callback = cb_mg;
  
  tic
  if isequal(param.handle, @MG)
    [x_mg,out_mg,cb_mg] = param.handle(1,x0,zeros(model.nh{1},1),model,options);

  elseif isequal(param.handle, @MG_qapprox)
    [x_mg,out_mg,cb_mg] = param.handle(1,x0,model.hessh{1},[],model.fh{1}, ...
      model.Rh,model.Ph,options);
  
  elseif isequal(param.handle, @MG_Box)
    [x_mg,out_mg,cb_mg] = param.handle(1,x0,zeros(model.nh{1},1), ...
      lh,uh,model,options);
  
  elseif isequal(param.handle, @MG_Box_qapprox)
    [x_mg,out_mg,cb_mg] = param.handle(1,x0,model.hessh{1},[],model.fh{1}, ...
      lh,uh,model.Rh,model.Ph,options);
  else
    error("unsupported function handle");
  end
  elapsed = toc
end

