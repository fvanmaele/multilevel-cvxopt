% TODO: separate models for constrained and unconstrained objectives
% (adjust interface for multilevel methods?)

%% Unconstrained objective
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
  model.hessh{k} = @(x) tv_huber_hess(x,model.Ah{k},Gh{k},rho,lambda);
end


%% Initial data
rng('default');
n = model.nh{1};
x0 = 0.5.*ones(n,1);
th0 = tv_huber_hess(x0,model.Ah{1},Gh{1},rho,lambda);


%% L-BFGS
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


%% Gradient descent with Wolfe line search
options4 = struct('lineSearch',true,'printEvery',1);
cb_gdw = Plotter(model.xh{1});
options4.callback = cb_gdw;

[x_gdw,f_gdw,out_gdw,cb_gdw] = GradientDescent(model.fh{1},x0,max_iter,options4);

%%
Summarize(sprintf('../../plots/multilevel/unconstrained_GD_Wolfe_N%d_%s.csv',d_fine,label), ...
  cb_gdw,out_gdw(:,1),out_gdw(:,3),false(max_iter,1),'GD')


%% MG (geometric coarse model)
param_geom2 = struct;
param_geom2.kappa = 0.47;
param_geom2.max_levels = 2;
param_geom2.max_iter = max_iter;
param_geom2.handle = @MG;

[x_mg,out_mg,cb_mg] = MG_trial(x0,[],[],model,param_geom2);

%%
csv_name = sprintf('../../plots/multilevel/unconstrained_MG_Geom_lvl%d_N%d_%s.csv',2,d_fine,label);

MG_write_trial(csv_name,out_mg,cb_mg,'geom. MG (2 lev)');


%% MG (geometric coarse model + n levels)
param_geom_n = struct;
param_geom_n.kappa = 0.47;
param_geom_n.max_levels = max_levels;
param_geom_n.max_iter = max_iter;
param_geom_n.handle = @MG;

[x_mg_n,out_mg_n,cb_mg_n] = MG_trial(x0,[],[],model,param_geom_n);

%%
csv_name = sprintf('../../plots/multilevel/unconstrained_MG_Geom_lvl%d_N%d_%s.csv',max_levels,d_fine,label);

MG_write_trial(csv_name,out_mg_n,cb_mg_n,sprintf('geom. MG (%d lev)',max_levels));


%% MG (algebraic coarse model)
param_alg2 = struct;
param_alg2.kappa = 0.47;
param_alg2.max_levels = 2;
param_alg2.max_iter = max_iter;
param_alg2.handle = @MG_qapprox;

[x_amg,out_amg,cb_amg] = MG_trial(x0,[],[],model,param_alg2);

%%
csv_name = sprintf('../../plots/multilevel/unconstrained_MG_Alg_lvl%d_N%d_%s.csv',2,d_fine,label);

MG_write_trial(csv_name,out_amg,cb_amg,'alg. MG (2 lev)');


%% MG (algebraic coarse model + n levels)
param_alg_n = struct;
param_alg_n.kappa = 0.45;
param_alg_n.max_levels = max_levels;
param_alg_n.max_iter = max_iter;
param_alg_n.handle = @MG_qapprox;

[x_amg_n,out_amg_n,cb_amg_n] = MG_trial(x0,[],[],model,param_alg_n);

%%
csv_name = sprintf('../../plots/multilevel/unconstrained_MG_Alg_lvl%d_N%d_%s.csv',max_levels,d_fine,label);

MG_write_trial(csv_name,out_amg_n,cb_amg_n,sprintf('alg. MG (%d lev)',max_levels));


%% Image results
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
