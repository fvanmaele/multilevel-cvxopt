%  File:     cvx_lsq.m
%  Author:   Jan Plier, University of Heidelberg
function [x] = cvx_lsq(A,b,l,u)

n = size(A,2);

if( numel(l) == 1 )
  l = ones(n,1)*l;
end
if( numel(u) == 1)
  u = ones(n,1)*u;
end

cvx_begin
  variable x(n);
  minimize( norm(A*x-b,2) );
  subject to
    l <= x <= u;
cvx_end
fprintf('cvx: %.5e \n',norm(A*x-b,2));

end

