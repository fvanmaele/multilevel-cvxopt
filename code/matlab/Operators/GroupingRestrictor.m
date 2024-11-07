%  File:     GroupingRestrictor.m
%  Author:   Jan Plier, University of Heidelberg
function [ R,P ] = GroupingRestrictor( varargin )

ip = inputParser;

addRequired(ip,'n',@(x) x >= 2 && round(log2(x)) == log2(x) );   
addParameter(ip,'dim',2,@(x) x == 1 || x == 2);
addParameter(ip,'lvl',1,@(x) x >= 1 && round(x) == x );
addParameter(ip,'avg',1,@(x) x == 0 || x == 1 ); 
parse(ip,varargin{:});
par = ip.Results;

assert( 2^(par.lvl) < par.n );

k = 2^(par.lvl);
n = par.n;

rws = 2^(log2(n)-par.lvl);

if( par.dim == 2 )
    stencil = [1 1;1 1];
    stencil = kron(ones(k/2,k/2),stencil);
    
    [i,j] = ndgrid(1:k:k*rws,1:k:k*rws);
    R = MOPfilter2(n,n,stencil,'zero',i(:),j(:));
    
    if( par.avg == 1 )
      P = R';
      R = (1/k^2)*R;
    else
      P = (1/k^2)*R';
    end
    
else
    stencil = [1 1];
    stencil = kron(ones(1,k/2),stencil);
    
    [i,j] = ndgrid(1,1:k:k*rws);
    R = MOPfilter2(1,n,stencil,'zero',i(:),j(:));
    
    if( par.avg == 1 )
      P = R';
      R = (1/k)*R;
    else
      P = (1/k)*R';
    end
end

end

