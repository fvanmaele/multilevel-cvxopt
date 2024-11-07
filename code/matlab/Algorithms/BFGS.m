%  File:     LineSearch_Armijo.m
%  Author:   Jan Plier, University of Heidelberg
function [x,fval] = BFGS(fun,x0,opt)

[f1,g1] = feval(fun,x0);
n = size(g1,1);

if(opt.disp > 0)
  fprintf('%3s %8s %15s %11s\n','iter','fval','||g||_inf','alpha');
  fprintf('--------------------------------------------------\n');
  fprintf('0000: %.5e (%.5e)\n',f1,norm(g1,inf));
end

m = opt.store_gradient;
data = struct;
data.deltaG = zeros(n,m);
data.deltaX = zeros(n,m);

iter = 1; update_iter = 0;
x1 = x0; 
f0 = -inf;
p = -g1;
while( abs(f1-f0) > opt.ftol && ...
       norm(g1,inf) > opt.gtol && ...
       iter <= opt.maxIt )
  g0 = g1; x0 = x1; f0 = f1; 
  
  alpha = Strong_Wolfe_Conditions(fun,x0,p);
  x1 = x0 + alpha*p;
  
  [f1,g1] = feval(fun,x1);  
  
  if( mod(iter,opt.disp) == 0 )
    fprintf('%04d: %.5e (%.5e) (%.5e) \n',iter,f1,norm(g1,inf),alpha);
  end
  
  if( alpha < 1e-6 ), break; end
  
  deltaX = x1 - x0;
  deltaY = g1 - g0;
    
  [p,data,update_iter] = LBFGS_update(data,g1,deltaX,deltaY,update_iter,1,1);
 
  iter = iter + 1;
end

if(opt.disp > 0)
  fprintf('%04d: %.5e (%.5e) (%.5e) FINAL\n',iter-1,f1,norm(g1,inf),alpha);
end
x = x1;
fval = f1;

end

function [p,data,update_iter] = LBFGS_update(data,gradient,deltaX,deltaG,update_iter,R,P)
  
  m = size(data.deltaX,2);
  if( dot(deltaX,deltaG) > 0 )
    data.deltaX(:,2:m) = data.deltaX(:,1:m-1); data.deltaX(:,1)= deltaX;
    data.deltaG(:,2:m) = data.deltaG(:,1:m-1); data.deltaG(:,1)= deltaG;
    update_iter = update_iter + 1;
  end
  
  if( m > update_iter ), m = update_iter; end
  if( m == 0 ), p = gradient; return; end
  
  % Initialize variables
  a=zeros(1,m);
  p=zeros(1,m);

  q = R*gradient;
  for i=1:m
    p(i)= 1 / dot(R*data.deltaG(:,i),R*data.deltaX(:,i));
    a(i) = p(i)* dot(R*data.deltaX(:,i),q);
    q = q - a(i) * (R * data.deltaG(:,i));
  end
  % Scaling of initial Hessian (identity matrix)
  % p_k = data.deltaG(:,1)'*data.deltaX(:,1) / sum(data.deltaG(:,1).^2);
  p_k = dot(R*data.deltaG(:,1),R*data.deltaX(:,1)) / sum((R*data.deltaG(:,1)).^2);
  
  % Make r = - Hessian * gradient
  r = p_k * q;
  for i=m:-1:1
    b = p(i) * dot(R*data.deltaG(:,i),r);
    r = r + R*data.deltaX(:,i)*(a(i)-b);
  end

  % Set new direction
  p = -P*r;
end

function plotlinesearch(fun,x,d)

  figure(1);
  xa = 0:0.05:1;
  ya = zeros(numel(xa),1);
  
  for i=1:numel(xa)
    ya = feval(fun,x+xa(i)*d);
  end
  
  plot(xa,ya,'bo--');

end
