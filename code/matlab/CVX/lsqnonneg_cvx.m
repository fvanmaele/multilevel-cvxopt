%  File:     lsqnonneg_cvx.m
%  Author:   Jan Plier, University of Heidelberg
function [x] = lsqnonneg_cvx(A,b)

n = size(A,2);

cvx_begin
  variable x(n);
  minimize( 0.5*sum((A*x-b).^2) );
  subject to
    x >= 0;
cvx_end

end

