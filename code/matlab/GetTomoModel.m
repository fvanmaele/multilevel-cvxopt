%  File:     GetTomoModel.m
%  Author:   Jan Plier, University of Heidelberg
function [x,A,b] = GetTomoModel(varargin)

ip = inputParser;
addParameter(ip,'d',128);
addParameter(ip,'NumProj',50);
addParameter(ip,'ProjAngles',[]);
addParameter(ip,'x',[]);
parse(ip, varargin{:});
par = ip.Results;

x = par.x; d = par.d; 
angles = par.ProjAngles;
NumProj = par.NumProj;

if( isempty(x) )
  n = d*d;
  I = phantom('Modified Shepp-Logan',d);
  x = max(0,min(1,I(:)));
else
  n = length(x);
  d = round(sqrt(n));
  assert( d^2 == n );
end

if( isempty(angles) )
  angles = linspace(0,179,NumProj);
end

assert( d > 2 );
assert( d^2 == n );

A = paralleltomo(d,angles,d,d);
b = A*x;

end

