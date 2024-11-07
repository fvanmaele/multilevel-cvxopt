%  File:     lsq_box_cvx.m
%  Author:   Jan Plier, University of Heidelberg
function [x] = lsq_box_cvx(A,b,varargin)

ip = inputParser;
addParameter(ip,'l',-inf);
addParameter(ip,'u',inf);
addParameter(ip,'d',0);
parse(ip, varargin{:});
par = ip.Results;

n = size(A,2);
l = par.l;
u = par.u;
d = par.d;

if( numel(l) == 1), l = l*ones(n,1); end
if( numel(u) == 1), u = u*ones(n,1); end

cvx_begin
  variable x(n);
  minimize( 0.5*sum((A*x-b).^2) );
  subject to
    l <= x <= u;
cvx_end
%fprintf('obj: %.5e  rec: %.5e \n',cvx_optval,0.5*sum((A*x-b).^2));

end

