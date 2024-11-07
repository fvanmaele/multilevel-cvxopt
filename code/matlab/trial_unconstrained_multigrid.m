%% Discretization on fine and coarse levels
threshold = 1e-9;
d_fine = 2048;
max_levels = 9;
max_iter = 200;

%% Tomography model
model = struct;
model.xh = cell(max_levels,1);
model.Ah = cell(max_levels,1);
model.bh = cell(max_levels,1);
model.Rh = cell(max_levels-1,1);
model.Ph = cell(max_levels-1,1);

for k = 1:max_levels
  fprintf('level: %d\n',k)
  e = 1/2^(k-1);
  
  [model.xh{k}, model.Ah{k}, model.bh{k}] = GetTomoModel('d',d_fine*e,'NumProj',50);
  [model.mh{k}, model.nh{k}] = size(model.Ah{k});
  [model.Rh{k}, model.Ph{k}] = FullWeightRestrictor(d_fine*e, 'dim', 2);
end

%% Write out operators for external use
% for k = 1:max_levels-1
%   d = sqrt(size(Rh{k}));
%   Rname = sprintf('/Users/fvanmaele/source/mtx/R_%d_%d.mtx', d(1), d(2));
%   Pname = sprintf('/Users/fvanmaele/source/mtx/P_%d_%d.mtx', d(2), d(1));
%   mmwrite(Rname, Rh{k});
%   mmwrite(Pname, Ph{k});
% end

%% Export model
% for k = 1:max_levels
%   d = sqrt(length(model.lh{k}));
% 
%   mmwrite(sprintf('/Users/fvanmaele/source/mtx/tomo_x_%d_nproj_100.mtx',d), model.xh{k});
%   mmwrite(sprintf('/Users/fvanmaele/source/mtx/tomo_A_%d_nproj_100.mtx',d), model.Ah{k});
%   mmwrite(sprintf('/Users/fvanmaele/source/mtx/tomo_b_%d_nproj_100.mtx',d), model.bh{k});
% end

%% Unconstrained objective

% XXX: use pseudo-huber for second-order methods?
function [f,g] = tv_huber(x,A,b,G,rho,lambda)
  [f,g] = huber_function(G*x,rho);
  
  f = 0.5*norm(A*x-b,2)^2 + lambda*sum(f);
  g = A'*(A*x-b) + lambda*G'*g;
end

Gh = cell(max_levels,1);
for k = 1:max_levels
  dh = sqrt(size(model.Ah{k}, 2));
  Gh{k} = gradient_discrete_4('d',dh);
end

model.fh = cell(max_levels,1);  % unconstrained objective
rho    = 0.01;
lambda = 0.5;

for k = 1:max_levels
  model.lh{k} = -Inf(model.nh{k},1);
  model.uh{k} =  Inf(model.nh{k},1);
  model.fh{k} = @(x) tv_huber(x,model.Ah{k},model.bh{k},Gh{k},rho,lambda);
end

%% Initial data
rng('default');
n = model.nh{1};
x0 = 0.5.*ones(n,1);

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
options2.Corr = 10;
options2.printEvery = 1;

cb_lbfgsr = Plotter(model.xh{1});
options2.callback = cb_lbfgsr;

[x_lbfgsr,fk,state,out_lbfgsr,cb_lbfgsr] = LBFGSR(model.fh{1},x0,[],options2);

%%
Summarize('unconstrained_LBFGS_m10_N2048.csv', ...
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
cb_gdls = Plotter(model.xh{1});
options4.callback = cb_gdls;

[x_gdls,f_gdls,out_gdls,cb_gdls] = GradientDescent(model.fh{1},x0,max_iter,options4);

%%
Summarize('unconstrained_GD_Wolfe_N2048.csv', ...
  cb_gdls,out_gdls(:,1),out_gdls(:,3),false(max_iter,1),'GD_Wolfe')

%%
function [d] = rec_error(x,x_opt)
  d = norm(x-x_opt,1) / norm(x,1);
end

nh = length(x0);
rec_error(model.xh{1},clip(x_lbfgs,0,1))
rec_error(model.xh{1},clip(x_gd,0,1))
imshow(reshape(clip(x_lbfgsr,0,1), sqrt(nh), sqrt(nh)))
imshow(reshape(clip(x_gd,0,1),sqrt(nh),sqrt(nh)))

%%
levels = size(model.fh,1);
maxit_level = cell(levels,1);
maxit_outer = cell(levels,1);

% Set different number of iterations for level smoothers
% XXX: pre-smoother iterations
factor = 1;
maxit_level{1} = 1;
for k = 2:levels
  factor = ceil(factor*2);
  maxit_level{k} = min(8,factor);
  %maxit_level{k} = factor;
  %maxit_level{k} = 1;
end

% Set different number of outer iterations for fine and coarse levels
maxit_outer{1} = max_iter;
factor = 1;
for k = 2:levels
  %maxit_outer{k} = factor;
  maxit_outer{k} = 1;
  %factor = ceil(factor*1.3);
end

options5 = struct;
options5.maxLevel = 9;
options5.maxInner = maxit_level;
options5.maxOuter = maxit_outer;
options5.kappa    = 0.47;
%param.kappa = @(k) 0.42 * (0.995^k);
options5.epsilon  = 0.001;
options5.beta     = 0.8;
options5.c1       = 1e-4;

cb_mg = Plotter(model.xh{1});
options5.callback = cb_mg;

%% MG
vh = zeros(length(x0),1);
[x_mg,out_mg,cb_mg] = MG(1,x0,vh,model,options5);

rec_error(model.xh{1},clip(x_mg,0,1))
imshow(reshape(clip(x_mg,0,1), sqrt(length(x0)), sqrt(length(x0))))

%%
out_mg_c = cellfun(@(x) double(x), out_mg);
Summarize('unconstrained_MG_Wolfe_N2048.csv', ...
  cb_mg,out_mg_c(:,1),out_mg_c(:,3),out_mg_c(:,4),'MG_Wolfe')

%% MG with resumed L-BFGS
maxit_level_lbfgs = cell(levels,1);
maxit_level_lbfgs{1} = 1;
for k = 2:levels
  %maxit_level_lbfgs{k} = min(6,2*k);
  maxit_level_lbfgs{k} = 3;
end

maxit_outer_lbfgs = cell(levels,1);
maxit_outer_lbfgs{1} = max_iter;
for k = 2:levels
  maxit_outer_lbfgs{k} = 1;
  %maxit_outer_lbfgs{k} = k;
end
options6 = struct;
options6.secondOrder = true;
options6.maxLevel = 8;
options6.maxInner = maxit_level_lbfgs;
options6.maxOuter = maxit_outer_lbfgs;
options6.kappa = 0.49;
options6.epsilon = 0.001;
options6.beta = 0.8;
options6.c1 = 1e-4;

%%
vh = zeros(length(x0),1);
cb_mg_lbfgs = Plotter(model.xh{1});
options6.callback = cb_mg_lbfgs;

[x_mg_lbfgs,out_mg_lbfgs,cb_mg_lbfgs] = MG(1,x0,vh,model,options6);

%%
rec_error(model.xh{1},clip(x_mg_lbfgs,0,1))

%%
out_mg_lbfgs_c = cellfun(@(x) double(x), out_mg_lbfgs);
Summarize('unconstrained_MG_LBFGS_N2048.csv', ...
  cb_mg_lbfgs,out_mg_lbfgs_c(:,1),out_mg_lbfgs_c(:,3),out_mg_lbfgs_c(:,4),'MG_LBFGS')

%% XXX: MG + Quadratic coarse model
% model.Qh = cell(max_levels-1,1);
% model.Qh{1} = @(x) model.Ah{1}' * (model.Ah{1} * x);
% 
% for k = 2:max_levels
%   model.Qh{k} = @(x) QuadHess(model,k,x);
% end
% 
% function [y] = QuadHess(model,n,x)
%   y = x(:);
%   for k = n-1:-1:1
%     y = model.Ph{k} * y;
%   end
%   y = model.Ah{1}' * (model.Ah{1} * y);
%   for k = 1:n-1
%     y = model.Rh{k} * y;
%   end
% end
% 
% function [f,g] = QuadObj(xH,xH0,QH)
%   xHD = xH - xH0;
%   QHD = QH(xHD);
%   f = 0.5*dot(xHD,QHD);
%   g = QHD;
% end
% 
% model.Qf = cell(max_levels,1);
% model.Qf{1} = @(xh,xhk) model.fh{1}(xh);
% 
% for k = 2:max_levels
%   model.Qf{k} = @(xh,xhk) QuadObj(xh,xhk,model.Qh{k});
% end

%%
% vh = zeros(length(x0),1);
% [x_mg_quad] = MG_qapprox(1,x0,[],model,param);
