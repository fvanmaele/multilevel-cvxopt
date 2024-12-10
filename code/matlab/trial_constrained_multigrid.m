% XXX: separate models for constrained and unconstrained objectives
% (adjust interface for multilevel methods?)

%% Constrained objective
model.lh = cell(max_levels,1);
model.uh = cell(max_levels,1);
model.fh = cell(max_levels,1);

for k = 1:max_levels
  model.lh{k} = threshold.*ones(model.nh{k},1);
  model.uh{k} = ones(model.nh{k},1);  % maximum value of model.xh{1}
  assert(max(model.xh{k}) <= 1)
  
  % XXX: remove measurements instead of thresholding?
  model.fh{k} = @(y) KLDist_linear(model.Ah{k},y,max(model.bh{k},threshold));
end

% Hesse at point x, evaluated at v
function [hv] = KL_hess(x,A)
  hv = @(v) A'*((A*v) ./ (A*x));
end

%% Initial data
nh = length(model.lh{1});
lh = threshold.*ones(nh,1);
uh = ones(nh,1);
x0 = 0.5.*ones(nh, 1);
[fh0, gh0] = model.fh{1}(x0);

%% L-BFGS-B
global x;
x = model.xh{1};
global times;
times = [];
global t;
global xk_lbfgsb;
xk_lbfgsb = {};
% TODO: projected gradient instead of gradient from info.err
function [y] = errFcn(xk)
  global x;
  global times;
  global t;
  global xk_lbfgsb;
  times = [times toc(t)];
  y = norm(x-xk,1) / norm(x,1);
  xk_lbfgsb{end+1} = xk;
end

options1 = struct('m', 3, 'maxIts', max_iter, 'errFcn', @errFcn, ...
  'factr', 1e2, 'pgtol', 1e-8, 'x0', x0);
t = tic;
[x_lbfgsb,f_lbfgsb,cb_lbfgsb] = lbfgsb(model.fh{1},model.lh{1},model.uh{1},options1);

%%
imshow(reshape(x_lbfgsb, d_fine, d_fine))

%%
plotter = struct;
plotter.FuncValue = cb_lbfgsb.err(:,1);
plotter.GradNorm  = cb_lbfgsb.err(:,2);
plotter.RecError  = cb_lbfgsb.err(:,3);

csv_name = sprintf('../../plots/multilevel/constrained_LBFGSB_N%d_%s.csv',d_fine,label);
Summarize(csv_name,plotter, ...
  times(end-max_iter+1:end),nan(max_iter,1),false(max_iter,1),'L_BFGS_B')

%% L-BFGS-B with restart
% outer_its = 50;
% x_opt_2 = x0;
% for k = 1:outer_its
%   opts = struct('m', 3, 'maxIts', 3, 'x0', x_opt_2);
%   x_opt_2 = lbfgsb(model.fh{1},model.lh{1},model.uh{1},opts);
% end

%% Projected gradient descent with backtracking line search
%cb_gdbox = PlotterBox(model.xh{1},model.lh{1},model.uh{1});
cb_gdbox = Plotter(model.xh{1});
options2 = struct('lineSearch',true,'printEvery',1,'tol',1e-6);
options2.callback = cb_gdbox;

[x_gdbox,out_gdbox,cb_gdbox] = GradientDescentBox(model.fh{1},x0, ...
    model.lh{1},model.uh{1},max_iter,options2);

%%
csv_name = sprintf('../../plots/multilevel/constrained_GD_Armijo_N%d_%s.csv',d_fine,label);
Summarize(csv_name,cb_gdbox,out_gdbox(:,1), ...
  out_gdbox(:,3),false(max_iter,1),'PGD')

%% Image comparison
% function [d] = rec_error(x,x_opt)
%   d = norm(x-x_opt,1) / norm(x,1);
% end
% 
% rec_error(x_gdbox,model.xh{1})
% 
% function [pgrad] = KL_ProjGradNorm(fcn, x, threshold)
%   [~, gx] = fcn(x);
%   Px = (x - gx);
%   Px(Px < threshold) = threshold;
%   pgrad = norm(Px - x, Inf);
% end
% 
% KL_ProjGradNorm(model.fh{1}, x_gdbox, threshold)
% 
% imshow(reshape(x_gdbox, d_fine, d_fine))

%% Mesh refinement with LBFGS
% function [xhk,info] = MR_LBFGS(x0,max_level,model)
%   levels = size(model.fh,1);
%   tic
%   for i = flip(1:min(max_level,levels)-1)
%     fprintf('x0: length %d, norm %e\n',length(x0),norm(x0))
% 
%     opts = struct('x0',x0,'printEvery',50,'maxIts',50);
%     [x_opt_i, ~, info] = lbfgsb(model.fh{i+1},model.lh{i+1},model.uh{i+1},opts);
%     toc
% 
%     fprintf("total iterations in level %d: %d\n", i+1, info.totalIterations);
%     x0 = model.Ph{i} * x_opt_i;
%   end
%   opts = struct('x0',x0,'printEvery',10);
%   [xhk, ~, info] = lbfgsb(model.fh{1},model.lh{1},model.uh{1},opts);
% end

%%
%x0H = 0.5.*ones(length(model.lh{max_levels}), 1);
%[xk_mr] = MR_LBFGS(x0H,max_levels,model);

%% MG parameters
%levels = size(model.fh,1);
maxit_level = cell(max_levels,1);
maxit_outer = cell(max_levels,1);

% Set different number of iterations for level smoothers
% XXX: pre-smoother iterations
factor = 1;
for k = 1:max_levels
  maxit_level{k} = factor;
  factor = ceil(factor*2);
  %maxit_level{k} = 1;
end

% Set different number of outer iterations for fine and coarse levels
maxit_outer{1} = max_iter;
%factor = 1;
for k = 2:max_levels
  %maxit_outer{k} = factor;
  maxit_outer{k} = 1;
  %factor = ceil(factor*1.3);
end

options3 = struct;
options3.maxLevel = 2;
%param.maxInner = maxit_level_lbfgs;
options3.maxInner = maxit_level;
%param.secondOrder = true;
options3.maxOuter = maxit_outer;
%options3.kappa    = 0.45;
options3.kappa    = 0.47;
%options3.kappa    = 0.49;
options3.beta     = 0.8;
options3.c1       = 1e-4;
options3.epsilon  = 1e-3;


%% MG (geometric coarse model)
%cb_mgbox = PlotterBox(model.xh{1},model.lh{1},model.uh{1});
cb_mgbox = Plotter(model.xh{1});
options3.callback = cb_mgbox;

tic
[x_mgbox,out_mgbox,cb_mgbox] = MG_Box(1,x0,zeros(nh,1),lh,uh,model,options3);
toc

%%
csv_name = sprintf('../../plots/multilevel/constrained_MG_Geom_lvl%d_N%d_%s.csv', ...
  2,d_fine,label);
out_mgbox_c = cellfun(@(x) double(x),out_mgbox);

Summarize(csv_name,cb_mgbox,out_mgbox_c(:,1), ...
  out_mgbox_c(:,3),out_mgbox_c(:,4),sprintf('MG_Geom%d',2))

%% MG (geometric coarse model + n levels)
options3n = options3;
options3n.maxLevel = max_levels;
cb_mgbox_n = Plotter(model.xh{1});
options3n.callback = cb_mgbox_n;

tic
[x_mgbox_n,out_mgbox_n,cb_mgbox_n] = MG_Box(1,x0,zeros(nh,1),lh,uh,model,options3n);
toc

%%
csv_name = sprintf('../../plots/multilevel/constrained_MG_Geom_lvl%d_N%d_%s.csv', ...
  max_levels,d_fine,label);
out_mgbox_n_c = cellfun(@(x) double(x),out_mgbox_n);

Summarize(csv_name,cb_mgbox_n,out_mgbox_n_c(:,1), ...
  out_mgbox_n_c(:,3),out_mgbox_n_c(:,4),sprintf('MG_Geom%d',max_levels))

%%
imshow(reshape(x_mgbox, d_fine, d_fine))

%% MG (algebraic coarse model)
options7 = struct;
options7.maxLevel = 2;
%param.maxInner = maxit_level_lbfgs;
options7.maxInner = maxit_level;
%param.secondOrder = true;
options7.maxOuter = maxit_outer;
%options7.kappa    = 0.45;
options7.kappa    = 0.47;
%options7.kappa    = 0.49;
options7.beta     = 0.8;
options7.c1       = 1e-4;
options7.epsilon  = 1e-3;

cb_amgbox = Plotter(model.xh{1});
options7.callback = cb_amgbox;

hess_h = @(x) KL_hess(x,model.Ah{1});
hess_h0 = hess_h(x0);

%%
tic
[x_amgbox,out_amgbox,cb_amgbox] = MG_Box_qapprox(1,x0,hess_h,[], ...
  model.fh{1},lh,uh,model.Rh,model.Ph,options7);
toc

%% XXX: rework to function to avoid future mistakes
csv_name = sprintf('../../plots/multilevel/constrained_MG_Alg_lvl%d_N%d_%s.csv', ...
  2,d_fine,label);
out_amgbox_c = cellfun(@(x) double(x),out_amgbox);

Summarize(csv_name,cb_amgbox,out_amgbox_c(:,1), ...
  out_amgbox_c(:,3),out_amgbox_c(:,4),sprintf('MG_Alg%d',2))

%% MG (algebraic coarse model + n levels)
options7n = options7;
options7n.maxLevel = max_levels;

cb_amgbox_n = Plotter(model.xh{1});
options7n.callback = cb_amgbox_n;

tic
[x_amgbox_n,out_amgbox_n,cb_amgbox_n] = MG_Box_qapprox(1,x0,hess_h,[], ...
  model.fh{1},lh,uh,model.Rh,model.Ph,options7n);
toc

%%
csv_name = sprintf('../../plots/multilevel/constrained_MG_Alg_lvl%d_N%d_%s.csv', ...
  max_levels,d_fine,label);
out_amgbox_n_c = cellfun(@(x) double(x),out_amgbox_n);

Summarize(csv_name,cb_amgbox_n,out_amgbox_n_c(:,1), ...
  out_amgbox_n_c(:,3),out_amgbox_n_c(:,4),sprintf('MG_Alg%d',max_levels))


%% MG + L-BFGS
% maxit_level_lbfgs = cell(levels,1);
% for k = 1:levels
%   maxit_level_lbfgs{k} = min(6,2*k);
%   %maxit_level_lbfgs{k} = 3;
% end

%%
for k = [1,5,10,20,50]
  imwrite(reshape(cb_gdbox.CurrIterate{k},d_fine,d_fine), ...
    sprintf("gd_kl_k%d_N%d_%s.jpg",k,d_fine,label))
  
  imwrite(reshape(cb_mgbox.CurrIterate{k},d_fine,d_fine), ...
    sprintf("mg_kl_k%d_N%d_%s.jpg",k,d_fine,label))

  imwrite(reshape(xk_lbfgsb{k},d_fine,d_fine), ...
    sprintf("lb_kl_k%d_N%d_%s.jpg",k,d_fine,label))
end
