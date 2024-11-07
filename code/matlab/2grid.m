%% 2-grid method
% TODO: implement multiple levels
kappa = 0.49;
eps = 0.1;
beta = 0.8;
xhk = x0(:);
proj_h = @(x) min(uh, max(lh, x));

tic
for k = 1:50
  [fhk, ghk] = model.fh{1}(xhk);
  R = model.Rh{1}; P = model.Ph{1};
  Rghk = R * ghk;
  fprintf('%d,func,%e\n', k, fhk);

  % Criticality measure
  Mhk = norm(proj_h(xhk - ghk) - xhk);
  xH0 = R * xhk;
  % XXX: only check on active set for performance?
  [lHk, uHk] = BoundRestrictor(xH0,lh-xhk,uh-xhk,P);

  toc
  proj_Hk = @(x) min(uHk, max(lHk, x));

  MH0 = norm(proj_Hk(xH0 - Rghk) - xH0);
  %fprintf('Mhk,%e,MH0,%e\n', Mhk, MH0);

  % TODO: incorporate active constraints?
  %if norm(Rghk, 'fro') > kappa*norm(ghk,'fro') && norm(Rghk,'fro') > eps
  if MH0 >= kappa*Mhk
    % Define coarse problem (geometric)
    %xH0 = R * xhk;
    [~, gH0] = model.fh{2}(xH0);
    %vH = -gH0 + Rghk;
    vH = gH0 - Rghk;
    %phi = @(xH) LinearModel(xH, xH0, vH, model.fh{2});
    phi = @(xH) LinearModel(model.fh{2},xH,vH);
    % Set optimization parameters
    %opts_lbfgs = struct('m', 10, 'maxIts', 25, 'x0', xH0, 'printEvery', 25);
  
    %[lHk, uHk] = BoundRestrictor(xH0,lh-xhk,uh-xhk,P);
    %[xHp, ~, info] = lbfgsb(phi, lHk, uHk, opts_lbfgs);
    opts_gd = struct('lineSearch', true, 'printEvery', -1);
    xHp = GradientDescentBox(phi,xH0,lHk,uHk,1,opts_gd);
    toc
    d = P * (xHp - xH0);
  
    assert( dot(d, ghk) < 0 )
  
    % Line search on fine level
    [alpha,xhk,fhk_new] = LineSearch_Armijo_arc(model.fh{1},xhk,proj_h,'d',d);

    assert( fhk_new < fhk );
    %fprintf('%d,coarse,%e,%e\n', k, alpha, fhk_new);
    fprintf('coarse,alpha,%e\n', alpha);

  else
  % Fine correction step
  % XXX: do multiple gradient descent steps?
    %opts_lbfgs = struct('m', 10, 'maxIts', 10, 'printEvery', 10);
    phi = @(xH) LinearModel(model.fh{1},xH,vH);

    opts_gd = struct('lineSearch', true, 'printEvery', -1);
    [xhk,out] = GradientDescentBox(model.fh{1},xhk,lh,uh,1,opts_gd);
    toc
    %[xhk, fhk, info] = lbfgsb(model.fh_fine, lh, uh, opts_lbfgs);
    %fprintf('%d,fine,%e\n', k, fhk);
    fprintf('fine\n');
    %end

  end
      fprintf('\n')
end
