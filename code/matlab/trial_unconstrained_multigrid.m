% XXX: separate models for constrained and unconstrained objectives
% (adjust interface for multilevel methods?)

%% Unconstrained objective

% TODO: Hessian required for quadratic approximation / NEMO
function [f,g] = tv_huber(x,A,b,G,rho,lambda)
  %[f,g] = huber_function(G*x,rho);
  [f,g] = pseudo_huber(G*x,rho);
  f = 0.5*norm(A*x-b,2)^2 + lambda*sum(f);
  g = A'*(A*x-b) + lambda*G'*g;
end

% Hesse matrix at point G*x, evaluated at point v
function [hv] = tv_huber_hess(x,A,G,rho,lambda)
  hv = pseudo_huber_hess(G*x,rho);
  hv = @(v) A'*(A*v) + lambda*G'*hv(G*v);  % sparse matrix-matrix product in every evaluation
end

Gh = cell(max_levels,1);
for k = 1:max_levels
  dh = sqrt(size(model.Ah{k}, 2));
  Gh{k} = gradient_discrete_4('d',dh);
end

model.fh = cell(max_levels,1);  % unconstrained objective
rho    = 0.01;
lambda = 0.2;

for k = 1:max_levels
  model.lh{k} = -Inf(model.nh{k},1);
  model.uh{k} =  Inf(model.nh{k},1);
  model.fh{k} = @(x) tv_huber(x,model.Ah{k},model.bh{k},Gh{k},rho,lambda);
end

%% Initial data
rng('default');
n = model.nh{1};
x0 = 0.5.*ones(n,1);
th0 = tv_huber_hess(x0,model.Ah{1},Gh{1},rho,lambda);


%% L-BFGS
% options = struct;
% options.Method = 'lfbgs';
% options.Display = 'iter';
% options.MaxIter = max_iter;
% options.Corr = 10;

% nh = length(x0);
% x_lbfgs = minFunc(model.fh{1},x0,options);

options2 = struct;
options2.MaxIter = max_iter;
%options2.Corr = 10;
options2.Corr = 3;
options2.printEvery = 1;

cb_lbfgsr = Plotter(model.xh{1});
options2.callback = cb_lbfgsr;

[x_lbfgsr,fk,state,out_lbfgsr,cb_lbfgsr] = LBFGSR(model.fh{1},x0,[],options2);

%%
Summarize(sprintf('../../plots/multilevel/unconstrained_LBFGS_m%d_N%d_%s.csv', ...
  options2.Corr,d_fine,label), ...
  cb_lbfgsr,out_lbfgsr(:,1),out_lbfgsr(:,3),false(max_iter,1),'LBFGS')

%% L-BFGS with resuming
% options3 = struct;
% options3.MaxIter = 1;
% options3.Corr = 10;
% options3.printEvery = 1;
% x_lbfgsr = x0(:);
% state = [];
% 
% for k = 1:max_iter
%   %opts = struct('m',3,'maxIts',3,'x0',x_lbfgs_rst);
%   %x_lbfgs_rst = lbfgsb(model.fh{1},lh,uh,opts);
%   display(k)
%   [x_lbfgsr,fk,state] = LBFGSR(model.fh{1},x_lbfgsr,state,options3);
% end

%% Gradient descent with Wolfe line search
options4 = struct('lineSearch',true,'printEvery',1);
cb_gdw = Plotter(model.xh{1});
options4.callback = cb_gdw;

[x_gdw,f_gdw,out_gdw,cb_gdw] = GradientDescent(model.fh{1},x0,max_iter,options4);

%%
Summarize(sprintf('../../plots/multilevel/unconstrained_GD_Wolfe_N%d_%s.csv',d_fine,label), ...
  cb_gdw,out_gdw(:,1),out_gdw(:,3),false(max_iter,1),'GD')

%%
function [d] = rec_error(x,x_opt)
  d = norm(x-x_opt,1) / norm(x,1);
end

nh = length(x0);
rec_error(model.xh{1},clip(x_lbfgsr,0,1))
rec_error(model.xh{1},clip(x_gdw,0,1))
imshow(reshape(clip(x_lbfgsr,0,1), sqrt(nh), sqrt(nh)))
imshow(reshape(clip(x_gdw,0,1),sqrt(nh),sqrt(nh)))

%%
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

options5 = struct;
options5.maxLevel = 2;
options5.maxInner = maxit_level;
options5.maxOuter = maxit_outer;
options5.kappa    = 0.47;
%param.kappa = @(k) 0.42 * (0.995^k);
options5.epsilon  = 1e-3;
options5.beta     = 0.8;
options5.c1       = 1e-4;

cb_mg = Plotter(model.xh{1});
options5.callback = cb_mg;

%% MG - 2 level
vh = zeros(length(x0),1);
[x_mg,out_mg,cb_mg] = MG(1,x0,vh,model,options5);

rec_error(model.xh{1},clip(x_mg,0,1))
imshow(reshape(clip(x_mg,0,1), sqrt(length(x0)), sqrt(length(x0))))

%%
out_mg_c = cellfun(@(x) double(x), out_mg);
Summarize(sprintf('../../plots/multilevel/unconstrained_MG_Geom_lvl%d_N%d_%s.csv', ...
  2,d_fine,label),cb_mg,out_mg_c(:,1),out_mg_c(:,3),out_mg_c(:,4),'MG_Geom2')

%% MG - n level
vh = zeros(length(x0),1);
options5n = options5;
options5n.maxLevel = max_levels;

cb_mgn = Plotter(model.xh{1});
options5n.callback = cb_mgn;

[x_mgn,out_mgn,cb_mgn] = MG(1,x0,vh,model,options5n);

%%
out_mgn_c = cellfun(@(x) double(x), out_mgn);
Summarize(sprintf('../../plots/multilevel/unconstrained_MG_Geom_lvl%d_N%d_%s.csv', ...
  max_levels,d_fine,label),cb_mgn,out_mgn_c(:,1),out_mgn_c(:,3),out_mgn_c(:,4), ...
  sprintf('MG_Geom%d',max_levels))


%% MG + algebraic coarse model
% Hesse matrix at point x, evaluated at point (callable)
hess_h = @(x) tv_huber_hess(x,model.Ah{1},Gh{1},rho,lambda);
hess_h0 = hess_h(x0);

options6 = struct;
options6.maxLevel = 2;
options6.maxInner = maxit_level;
options6.maxOuter = maxit_outer;
%options6.kappa    = 0.49;
options6.kappa    = 0.47;
options6.epsilon  = 1e-3;
options6.beta     = 0.8;
options6.c1       = 1e-4;

cb_amg = Plotter(model.xh{1});
options6.callback = cb_amg;

%%
%profile on
[x_amg,out_amg,cb_amg] = MG_qapprox(1,x0,hess_h,[],model.fh{1},model.Rh,model.Ph,options6);
%profile viewer
%profile off

%%
out_amg_c = cellfun(@(x) double(x), out_amg);
Summarize(sprintf('../../plots/multilevel/unconstrained_MG_Alg_lvl%d_N%d_%s.csv', ...
  2,d_fine,label), cb_amg,out_amg_c(:,1),out_amg_c(:,3),out_amg_c(:,4),'MG_Alg2')

%% MG + algebraic coarse model (n levels)
options6n = options6;
options6n.maxLevel = max_levels;

cb_amgn = Plotter(model.xh{1});
options6n.callback = cb_amgn;

[x_amgn,out_amgn,cb_amgn] = MG_qapprox(1,x0,hess_h,[],model.fh{1}, ...
  model.Rh,model.Ph,options6n);

%%
out_amgn_c = cellfun(@(x) double(x), out_amg);
Summarize(sprintf('../../plots/multilevel/unconstrained_MG_Alg_lvl%d_N%d_%s.csv', ...
  max_levels,d_fine,label), cb_amgn,out_amgn_c(:,1),out_amgn_c(:,3),out_amgn_c(:,4), ...
  sprintf('MG_Alg%d',max_levels))

%%
rec_error(model.xh{1},clip(x_mg_lbfgs,0,1))

%%
out_mg_lbfgs_c = cellfun(@(x) double(x), out_mg_lbfgs);
Summarize(sprintf('../../plots/multilevel/unconstrained_MG_LBFGS_N%d_%s.csv',d_fine,label), ...
  cb_mg_lbfgs,out_mg_lbfgs_c(:,1),out_mg_lbfgs_c(:,3),out_mg_lbfgs_c(:,4),'MG_LBFGS')

%%
for k = [1,5,10,20,50]
  imwrite(reshape(cb_gdw.CurrIterate{k},d_fine,d_fine), ...
    sprintf("gd_tv_k%d_N%d_%s.jpg",k,d_fine,label))

  imwrite(reshape(cb_mg.CurrIterate{k},d_fine,d_fine), ...
    sprintf("mg_tv_k%d_N%d_%s.jpg",k,d_fine,label))

  imwrite(reshape(cb_lbfgsr.CurrIterate{k},d_fine,d_fine), ...
    sprintf("lb_tv_k%d_N%d_%s.jpg",k,d_fine,label))
  
  imwrite(reshape(cb_amg.CurrIterate{k},d_fine,d_fine), ...
    sprintf("nemo_tv_k%d_N%d_%s.jpg",k,d_fine,label))

end
