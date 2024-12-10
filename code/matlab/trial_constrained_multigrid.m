% TODO: separate models for constrained and unconstrained objectives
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
  % Hessian for quadratic coarse model
  model.hessh{k} = @(x) KL_hess(x,model.Ah{k});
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
plotter = struct;
plotter.FuncValue = cb_lbfgsb.err(:,1);
plotter.GradNorm  = cb_lbfgsb.err(:,2);
plotter.RecError  = cb_lbfgsb.err(:,3);

csv_name = sprintf('../../plots/multilevel/constrained_LBFGSB_N%d_%s.csv',d_fine,label);
Summarize(csv_name,plotter, ...
  times(end-max_iter+1:end),nan(max_iter,1),false(max_iter,1),'L-BFGS-B')


%% Projected gradient descent with backtracking line search
%cb_gdbox = PlotterBox(model.xh{1},model.lh{1},model.uh{1});
cb_gdbox = Plotter(model.xh{1});
options2 = struct('lineSearch',true,'printEvery',1,'tol',1e-6);
options2.callback = cb_gdbox;

[x_gdbox,out_gdbox,cb_gdbox] = GradientDescentBox(model.fh{1},x0,model.lh{1},model.uh{1},max_iter,options2);

%%
csv_name = sprintf('../../plots/multilevel/constrained_GD_Armijo_N%d_%s.csv',d_fine,label);
Summarize(csv_name,cb_gdbox,out_gdbox(:,1), ...
  out_gdbox(:,3),false(max_iter,1),'PGD')


%% MG (geometric coarse model)
param_box_geom2 = struct;
param_box_geom2.kappa = 0.45;
param_box_geom2.max_levels = 2;
param_box_geom2.max_iter = max_iter;
param_box_geom2.handle = @MG_Box;

[x_mgbox,out_mgbox,cb_mgbox] = MG_trial(x0,lh,uh,model,param_box_geom2);

%%
csv_name = sprintf('../../plots/multilevel/constrained_MG_Geom_lvl%d_N%d_%s.csv',2,d_fine,label);

MG_write_trial(csv_name,out_mgbox,cb_mgbox,sprintf('geom. MG-B (%d lev)',2));


%% MG (geometric coarse model + n levels)
param_box_geom_n = struct;
param_box_geom_n.kappa = 0.45;
param_box_geom_n.max_levels = max_levels;
param_box_geom_n.max_iter = max_iter;
param_box_geom_n.handle = @MG_Box;

[x_mgbox_n,out_mgbox_n,cb_mgbox_n] = MG_Box_trial(x0,lh,uh,model,param_box_geom_n);

%%
csv_name = sprintf('../../plots/multilevel/constrained_MG_Geom_lvl%d_N%d_%s.csv',max_levels,d_fine,label);

MG_write_trial(csv_name,out_mgbox_n,cb_mgbox_n,sprintf('geom. MG-B (%d lev)',max_levels));


%% MG (algebraic coarse model)
param_box_alg2 = struct;
param_box_alg2.kappa = 0.47;
param_box_alg2.max_levels = 2;
param_box_alg2.max_iter = max_iter;
param_box_alg2.handle = @MG_Box_qapprox;

[x_amgbox,out_amgbox,cb_amgbox] = MG_Box_trial(x0,lh,uh,model,param_box_alg2);

%%
csv_name = sprintf('../../plots/multilevel/constrained_MG_Alg_lvl%d_N%d_%s.csv',2,d_fine,label);

MG_write_trial(csv_name,out_amgbox,cb_amgbox,'alg. MG-B (2 lev)');


%% MG (algebraic coarse model + n levels)
param_box_alg_n = struct;
param_box_alg_n.kappa = 0.45;
param_box_alg_n.max_levels = max_levels;
param_box_alg_n.max_iter = max_iter;
param_box_alg_n.handle = @MG_Box_qapprox;

[x_amgbox_n,out_amgbox_n,cb_amgbox_n] = MG_Box_trial(x0,lh,uh,model,param_box_alg_n);

%%
csv_name = sprintf('../../plots/multilevel/constrained_MG_Alg_lvl%d_N%d_%s.csv',max_levels,d_fine,label);

MG_write_trial(csv_name,out_amgbox_n,cb_amgbox_n,sprintf('alg. MG-B (%d lev)',max_levels));


%% Image results
for k = [1,5,10,20,50]
  imwrite(reshape(cb_gdbox.CurrIterate{k},d_fine,d_fine), ...
    sprintf("gd_kl_k%d_N%d_%s.jpg",k,d_fine,label))
  
  imwrite(reshape(cb_mgbox.CurrIterate{k},d_fine,d_fine), ...
    sprintf("mg_kl_k%d_N%d_%s.jpg",k,d_fine,label))

  imwrite(reshape(xk_lbfgsb{k},d_fine,d_fine), ...
    sprintf("lb_kl_k%d_N%d_%s.jpg",k,d_fine,label))
end
